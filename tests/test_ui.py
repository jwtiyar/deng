import csv
import os
import tempfile
import time
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6 import QtCore
from PySide6.QtCore import Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QScrollArea

from deng.core import DengCore
from deng.model_store import ModelEntry
from deng.provision import DownloadCancelled, download_tzf_model
from deng.samples import SampleExporter
from deng.ui.controller import DengController
from deng.ui.dialogs import ClearConfirmDialog, CommandEntry, CommandPaletteDialog
from deng.ui.models_dialog import ModelsDialog
from deng.ui.settings_dialog import SettingsDialog
from deng.ui.theme import build_stylesheet, load_fonts
from deng.ui.window import DengWindow

RAW_SORANI = "دەم ئەسر بڕۆ برا"
EDITED_SORANI = "دەباشە بڕۆ برا"


class FakeModel:
    def transcribe(self, audio, **kwargs):
        del audio, kwargs
        return [SimpleNamespace(text=RAW_SORANI)], None


class FakeRecorder:
    def start(self, *, on_level):
        on_level(0.45)

    def stop(self):
        return np.zeros(16_000 * 2, dtype=np.float32)


def _get_app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _pump_until(app: QApplication, predicate, timeout: float = 3.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        app.processEvents()
        if predicate():
            return True
        time.sleep(0.01)
    app.processEvents()
    return predicate()


class NativeUITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = _get_app()
        cls.fonts = load_fonts()
        cls.app.setStyleSheet(build_stylesheet(cls.fonts))

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.export_dir = Path(self.temp.name) / "my_data"
        self.export_dir.mkdir()
        self.exporter = SampleExporter(self.export_dir)
        self.played = []
        self.core = DengCore(
            model=FakeModel(),
            model_name="ct2-ckb-test",
            recorder=FakeRecorder(),
            player=lambda audio, rate: self.played.append((audio, rate)),
            copier=lambda text: True,
        )
        self.controller = DengController(core=self.core, exporter=self.exporter)
        self.window = DengWindow(self.controller, self.fonts)
        self.addCleanup(self._cleanup_ui)

    def _cleanup_ui(self):
        self.window.close()
        self.controller.shutdown()
        self.app.processEvents()

    def test_loading_transitions_to_studio_page(self):
        self.core.model = None
        self.core._state = "loading"
        self.controller.poll()
        self.app.processEvents()
        self.assertEqual(self.window.stack.currentIndex(), 0)

        self.core.start(lambda: FakeModel())
        self.controller.poll()
        self.assertTrue(_pump_until(self.app, lambda: self.window.stack.currentIndex() == 1))
        self.assertIn("IDLE", self.window.slug_take.text())

    def test_record_review_edit_diff_copy_save_and_clear(self):
        self.assertEqual(self.window.stack.currentIndex(), 1)
        self.assertEqual(self.window.review_stack.currentIndex(), 0)

        # Record
        self.controller.toggle_record()
        self.assertTrue(_pump_until(self.app, lambda: self.window._status["state"] == "recording"))
        self.assertEqual(self.window.record_button.accessibleName(), "Stop")

        # Stop -> transcribe -> review
        self.controller.toggle_record()
        self.assertTrue(
            _pump_until(
                self.app,
                lambda: (
                    self.window._status["state"] == "review"
                    and self.window.raw_edit.toPlainText() == RAW_SORANI
                ),
            )
        )
        self.assertEqual(self.window.review_stack.currentIndex(), 1)
        self.assertEqual(self.window.corrected_edit.toPlainText(), RAW_SORANI)
        self.assertEqual(self.window.corrected_tag.text(), "matches raw")
        self.assertFalse(bool(self.window.corrected_pane.property("edited")))

        # Edit Sorani text -> live diff
        self.window.corrected_edit.setPlainText(EDITED_SORANI)
        self.app.processEvents()
        self.assertTrue(bool(self.window.corrected_pane.property("edited")))
        self.assertEqual(self.window.corrected_tag.text(), "edited")
        self.assertIn("2 changes", self.window.diff_count.text())
        self.assertIn("دەباشە", self.window.diff_words.text())

        # Replay
        self.controller.replay()
        self.assertTrue(_pump_until(self.app, lambda: len(self.played) == 1 and not self.window._pending))

        # Copy
        self.window._on_copy()
        self.app.processEvents()
        clipboard = QGuiApplication.clipboard()
        if clipboard is not None:
            self.assertEqual(clipboard.text(), EDITED_SORANI)
        self.assertEqual(self.window.slug_notice.text(), "Corrected text copied")

        # Save Sample -> WAV + 4-column metadata.tsv
        self.window._on_save()
        self.assertTrue(_pump_until(self.app, lambda: bool(self.window._status.get("saved"))))
        wav_path = self.export_dir / "clips" / "0001.wav"
        tsv_path = self.export_dir / "metadata.tsv"
        self.assertTrue(wav_path.is_file())
        self.assertTrue(tsv_path.is_file())
        with wave.open(str(wav_path), "rb") as wav:
            self.assertEqual(wav.getframerate(), 16_000)
            self.assertEqual(wav.getnchannels(), 1)
            self.assertEqual(wav.getnframes(), 32_000)
        with tsv_path.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle, delimiter="\t"))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["sentence"], EDITED_SORANI)
        self.assertEqual(rows[0]["raw_prediction"], RAW_SORANI)
        self.assertIn("clips/0001.wav", self.window.diff_saved.text())
        self.assertFalse(self.window.save_button.isEnabled())
        self.assertFalse(self.window.replay_button.isEnabled())

        # Clear dialog: Cancel keeps review
        with mock.patch.object(ClearConfirmDialog, "exec", return_value=ClearConfirmDialog.DialogCode.Rejected):
            self.window.request_clear()
        self.app.processEvents()
        self.assertEqual(self.window._status["state"], "review")

        # Clear dialog: Accept clears and returns to idle
        with mock.patch.object(ClearConfirmDialog, "exec", return_value=ClearConfirmDialog.DialogCode.Accepted):
            self.window.request_clear()
        self.assertTrue(_pump_until(self.app, lambda: self.window._status["state"] == "idle"))
        self.assertEqual(self.window.review_stack.currentIndex(), 0)
        self.assertEqual(self.window.raw_edit.toPlainText(), "")
        self.assertEqual(self.window.corrected_edit.toPlainText(), "")

    def test_save_again_overrides_the_saved_sample(self):
        self.controller.toggle_record()
        self.assertTrue(_pump_until(self.app, lambda: self.window._status["state"] == "recording"))
        self.controller.toggle_record()
        self.assertTrue(_pump_until(self.app, lambda: self.window._status["state"] == "review"))
        self.window.corrected_edit.setPlainText(EDITED_SORANI)
        self.app.processEvents()
        self.window._on_save()
        self.assertTrue(_pump_until(self.app, lambda: bool(self.window._status.get("saved"))))
        self.assertFalse(self.window.save_button.isEnabled())

        # Fix the correction after saving -> Save becomes available again
        self.window.corrected_edit.setPlainText(RAW_SORANI)
        self.app.processEvents()
        self.assertTrue(self.window.save_button.isEnabled())
        self.assertIn("edited", self.window.diff_saved.text())

        # Saving again overrides the saved sample in place
        self.window._on_save()
        self.assertTrue(_pump_until(self.app, lambda: "Updated" in self.window.slug_notice.text()))
        tsv_path = self.export_dir / "metadata.tsv"
        with tsv_path.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle, delimiter="\t"))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["sentence"], RAW_SORANI)
        self.assertEqual(rows[0]["path"], "clips/0001.wav")
        self.assertEqual(list((self.export_dir / "clips").glob("*.wav")), [self.export_dir / "clips" / "0001.wav"])
        self.assertFalse(self.window.save_button.isEnabled())
        self.assertNotIn("edited", self.window.diff_saved.text())

    def test_hotwords_toggle(self):
        self.assertFalse(self.window.hotwords_switch.isChecked())
        self.window.hotwords_switch.click()
        self.assertTrue(_pump_until(self.app, lambda: bool(self.window._status.get("hotwords"))))
        self.assertTrue(self.window.hotwords_switch.isChecked())

    def test_command_palette_filters_and_selects(self):
        commands = [
            CommandEntry("record", "Transport", "Record", "Ctrl+Shift+Space", True),
            CommandEntry("replay", "Transport", "Replay", "Ctrl+Shift+P", False),
            CommandEntry("hotwords", "Review", "Toggle English dev hotwords", "Ctrl+Shift+H", True),
        ]
        dialog = CommandPaletteDialog(commands, self.fonts, self.window)
        dialog.search.setText("hotwords")
        self.app.processEvents()
        current = dialog.list_widget.currentItem()
        self.assertIsNotNone(current)
        self.assertEqual(current.data(Qt.ItemDataRole.UserRole), "hotwords")
        dialog._activate_item(current)
        self.assertEqual(dialog.selected_action, "hotwords")
        dialog.close()

    def test_window_control_buttons(self):
        bar = self.window.title_bar
        self.assertEqual(bar.min_button.accessibleName(), "Minimize")
        self.assertEqual(bar.max_button.accessibleName(), "Maximize")
        self.assertEqual(bar.close_button.accessibleName(), "Close")
        self.assertTrue(bool(self.window.windowFlags() & Qt.WindowType.FramelessWindowHint))

        emitted = []
        bar.minimize_requested.connect(lambda: emitted.append("min"))
        bar.toggle_maximize_requested.connect(lambda: emitted.append("max"))
        bar.close_requested.connect(lambda: emitted.append("close"))

        bar.min_button.click()
        self.app.processEvents()
        self.assertEqual(emitted, ["min"])

        maximized = [False]

        def fake_is_max():
            return maximized[0]

        def fake_show_max():
            maximized[0] = True

        def fake_show_normal():
            maximized[0] = False

        with (
            mock.patch.object(self.window, "isMaximized", side_effect=fake_is_max),
            mock.patch.object(self.window, "showMaximized", side_effect=fake_show_max) as do_max,
            mock.patch.object(self.window, "showNormal", side_effect=fake_show_normal) as do_norm,
        ):
            bar.max_button.click()
            self.app.processEvents()
            self.assertEqual(emitted, ["min", "max"])
            do_max.assert_called_once()
            self.assertEqual(bar.max_button.accessibleName(), "Restore")

            bar.max_button.click()
            self.app.processEvents()
            do_norm.assert_called_once()
            self.assertEqual(bar.max_button.accessibleName(), "Maximize")

        with mock.patch.object(self.controller, "shutdown") as shutdown:
            self.window.show()
            bar.close_button.click()
            self.app.processEvents()
            self.assertIn("close", emitted)
            shutdown.assert_called_once()

    def test_transport_rail_never_overlaps_on_short_window_with_error(self) -> None:
        self.window.stack.setCurrentIndex(1)
        self.window.error_text.setText("Sample error message line one\nline two")
        self.window.error_banner.show()
        self.window.resize(1040, 620)
        self.window.show()
        self.app.processEvents()

        grid_wrap = self.window.clear_button.parentWidget()
        rail = grid_wrap.parentWidget()
        grid_bottom = grid_wrap.geometry().bottom() + 1
        hw_top = self.window.hotwords_switch.mapTo(rail, self.window.hotwords_switch.rect().topLeft()).y()
        self.assertGreaterEqual(hw_top, grid_bottom)


class ModelsDialogLayoutTests(unittest.TestCase):
    """Regression tests for the models-dialog overflow and native list painting."""

    @classmethod
    def setUpClass(cls):
        cls.app = _get_app()
        cls.fonts = load_fonts()
        cls.app.setStyleSheet(build_stylesheet(cls.fonts))

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "models"
        self.root.mkdir()
        self.entries = []
        for name in ("ku", "ckb-short", "ku-blend-0.85"):
            path = self.root / f"{name}.tzf"
            path.write_bytes(b"x")
            self.entries.append(
                ModelEntry(
                    name=name,
                    format="tinyasr",
                    path=path,
                    size_bytes=39_000_000,
                    managed=False,
                )
            )
        self.active = self.entries[0].path

    def _dialog(self) -> ModelsDialog:
        dialog = ModelsDialog(
            entries=self.entries,
            active_path=self.active,
            fonts=self.fonts,
            models_dir=self.root,
            on_import_ct2_dir=lambda p: self.entries[0],
            on_import_ct2_zip=lambda p: self.entries[0],
            on_import_gguf=lambda p: self.entries[0],
            on_use=lambda e: None,
            on_delete=lambda e: None,
            on_refresh=lambda: (self.entries, self.active),
        )
        self.addCleanup(dialog.close)
        return dialog

    def test_scroll_wraps_rows_and_keeps_actions_fixed(self):
        dialog = self._dialog()
        scroll = dialog.findChild(QScrollArea)
        self.assertIsNotNone(scroll)
        self.assertTrue(scroll.widgetResizable())
        self.assertTrue(scroll.widget().isAncestorOf(dialog.model_list))
        self.assertFalse(scroll.widget().isAncestorOf(dialog.btn_close))
        self.assertFalse(scroll.widget().isAncestorOf(dialog.btn_gguf))
        self.assertFalse(scroll.widget().isAncestorOf(dialog.status_label))

    def test_delete_enabled_for_models_inside_store_only(self):
        dialog = self._dialog()
        # Active model row: delete stays disabled even though it is in store.
        dialog.model_list.setCurrentRow(0)
        self.assertFalse(dialog.btn_delete.isEnabled())
        # Downloaded preset inside the models dir: deletable.
        dialog.model_list.setCurrentRow(1)
        self.assertTrue(dialog.btn_delete.isEnabled())
        # Workspace model outside the models dir: never deletable.
        outside = Path(self.temp.name) / "kurdish-asr" / "ct2-ckb"
        outside.mkdir(parents=True)
        self.entries.append(
            ModelEntry(
                name="ct2-ckb",
                format="ct2",
                path=outside,
                size_bytes=215_000_000,
                managed=False,
            )
        )
        dialog._refresh_list()
        dialog.model_list.setCurrentRow(dialog.model_list.count() - 1)
        self.assertFalse(dialog.btn_delete.isEnabled())

    def test_list_height_fits_content(self):
        dialog = self._dialog()
        dialog.show()
        self.app.processEvents()
        total = sum(
            dialog.model_list.visualItemRect(dialog.model_list.item(i)).height()
            for i in range(dialog.model_list.count())
        )
        self.assertGreaterEqual(dialog.model_list.height(), total)
        self.assertEqual(dialog.model_list.horizontalScrollBarPolicy(), Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.assertEqual(dialog.model_list.verticalScrollBar().maximum(), 0)
        last = dialog.model_list.visualItemRect(dialog.model_list.item(dialog.model_list.count() - 1))
        self.assertLessEqual(last.bottom(), dialog.model_list.height())

    def test_dialog_never_exceeds_screen(self):
        dialog = self._dialog()
        dialog.show()
        self.app.processEvents()
        screen = dialog.screen() or QApplication.primaryScreen()
        avail = screen.availableGeometry()
        self.assertLessEqual(dialog.maximumHeight(), avail.height() - 24)
        self.assertLessEqual(dialog.height(), avail.height())
        self.assertLessEqual(dialog.maximumWidth(), 680)

    def test_dialog_fits_tiny_work_area(self):
        dialog = self._dialog()
        tiny = SimpleNamespace(availableGeometry=lambda: QtCore.QRect(0, 0, 600, 400))
        with mock.patch.object(dialog, "screen", return_value=tiny):
            dialog.show()
            self.app.processEvents()
        self.assertLessEqual(dialog.maximumWidth(), 576)
        self.assertLessEqual(dialog.maximumHeight(), 376)
        self.assertLessEqual(dialog.minimumWidth(), dialog.maximumWidth())
        self.assertLessEqual(dialog.minimumHeight(), dialog.maximumHeight())
        self.assertLessEqual(dialog.height(), 376)
        self.assertLessEqual(dialog.width(), 576)

    def test_dialog_fits_work_area_below_minimum(self):
        dialog = self._dialog()
        tiny = SimpleNamespace(availableGeometry=lambda: QtCore.QRect(0, 0, 300, 220))
        with mock.patch.object(dialog, "screen", return_value=tiny):
            dialog.show()
            self.app.processEvents()
        self.assertLessEqual(dialog.width(), 276)
        self.assertLessEqual(dialog.height(), 196)
        self.assertLessEqual(dialog.maximumWidth(), 276)
        self.assertLessEqual(dialog.maximumHeight(), 196)
        # Fixed controls stay reachable even at this size: at degenerate work
        # areas the content minimum can exceed the clamp, so the last row may
        # lose a few pixels - but the buttons must stay substantially visible.
        close_top = dialog.btn_close.geometry().top()
        close_geo = dialog.btn_close.geometry()
        self.assertGreater(dialog.height() - close_top, 16)
        self.assertLess(close_geo.top(), dialog.height())
        self.assertGreaterEqual(close_geo.left(), 0)
        self.assertLessEqual(close_geo.right(), dialog.width())

    def _current_row_visible(self, dialog) -> bool:
        scroll = dialog.findChild(QScrollArea)
        item = dialog.model_list.currentItem()
        if item is None:
            return False
        rect = dialog.model_list.visualItemRect(item)
        top = dialog.model_list.viewport().mapTo(scroll.widget(), rect.topLeft()).y()
        bottom = top + rect.height()
        bar = scroll.verticalScrollBar()
        return bottom <= bar.value() + scroll.viewport().height() + 1 and top >= bar.value() - 1

    def test_active_model_revealed_on_open_and_refresh(self):
        for i in range(17):
            path = self.root / f"extra-{i}.tzf"
            path.write_bytes(b"x")
            self.entries.append(
                ModelEntry(
                    name=f"extra-{i}",
                    format="tinyasr",
                    path=path,
                    size_bytes=39_000_000,
                    managed=False,
                )
            )
        self.active = self.entries[-1].path  # the ACTIVE model sits at the very bottom
        dialog = self._dialog()
        dialog.resize(QtCore.QSize(620, 620))
        dialog.show()
        self.assertTrue(
            _pump_until(self.app, lambda: self._current_row_visible(dialog)),
            "active model at the bottom must be visible after opening",
        )
        current = dialog.model_list.currentItem()
        self.assertIsNotNone(current)
        self.assertIn("ACTIVE", current.text())
        self.assertIn(self.entries[-1].name, current.text())
        # Height calculation converges: pumping more events must not move it.
        height = dialog.model_list.height()
        _pump_until(self.app, lambda: False, timeout=0.2)
        self.assertEqual(dialog.model_list.height(), height)
        self.assertEqual(dialog.model_list.verticalScrollBar().maximum(), 0)
        # Scroll away, then refresh: the selection must come back into view.
        scroll = dialog.findChild(QScrollArea)
        scroll.verticalScrollBar().setValue(0)
        self.assertFalse(self._current_row_visible(dialog))
        dialog._refresh_list()
        self.assertTrue(
            _pump_until(self.app, lambda: self._current_row_visible(dialog)),
            "active model at the bottom must stay visible after refresh",
        )
        # Shrinking the dialog from taller than minimum must keep the selected row visible.
        before_vp = scroll.viewport().height()
        dialog.resize(QtCore.QSize(620, 440))
        self.assertTrue(
            _pump_until(self.app, lambda: scroll.viewport().height() < before_vp),
            "viewport should actually shrink when resizing from 620 to 440",
        )
        self.assertTrue(
            _pump_until(self.app, lambda: self._current_row_visible(dialog)),
            "selected model must stay visible after shrinking the dialog",
        )
        # Resizing while the selection is scrolled offscreen must preserve scroll position.
        bar = scroll.verticalScrollBar()
        bar.setValue(0)
        self.app.processEvents()
        self.assertFalse(self._current_row_visible(dialog))
        dialog.resize(QtCore.QSize(650, 440))
        _pump_until(self.app, lambda: False, timeout=0.1)
        self.assertEqual(bar.value(), 0, "width-only resize must not jump back to offscreen selection")
        # Shrinking the list resets height boost and removes excess whitespace.
        big_height = dialog.model_list.height()
        self.entries[:] = self.entries[:2]
        self.active = self.entries[0].path
        dialog._refresh_list()
        self.assertTrue(
            _pump_until(self.app, lambda: dialog.model_list.height() < big_height // 2),
            "list height should shrink substantially when most models are removed",
        )

    def test_settings_input_renders_dark(self):
        sheet = build_stylesheet(self.fonts)
        self.assertIn("QLineEdit#commandInput", sheet)
        dialog = SettingsDialog(
            current_sample_dir=self.root,
            default_sample_dir=self.root,
            fonts=self.fonts,
            on_save_sample_dir=lambda p: None,
            on_reset_sample_dir=lambda: None,
        )
        self.addCleanup(dialog.close)
        dialog.show()
        self.app.processEvents()
        image = dialog.sample_dir_input.grab().toImage()
        # Sample the horizontal padding (inside the border, clear of text and
        # caret) on both sides; the center pixel can land on a glyph.
        for x in (5, image.width() - 6):
            px = image.pixelColor(x, image.height() // 2)
            self.assertLess(
                px.red(), 80, f"settings path input should render dark at x={x}, not native white"
            )

    def test_keyboard_selection_scrolls_into_view(self):
        for i in range(17):
            path = self.root / f"extra-{i}.tzf"
            path.write_bytes(b"x")
            self.entries.append(
                ModelEntry(
                    name=f"extra-{i}",
                    format="tinyasr",
                    path=path,
                    size_bytes=39_000_000,
                    managed=False,
                )
            )
        dialog = self._dialog()
        dialog.resize(QtCore.QSize(620, 440))
        dialog.show()
        self.app.processEvents()
        scroll = dialog.findChild(QScrollArea)
        bar = scroll.verticalScrollBar()
        self.assertGreater(bar.maximum(), 0)
        dialog.model_list.setFocus()
        self.app.processEvents()
        QTest.keyClick(dialog.model_list, Qt.Key.Key_End)
        self.app.processEvents()
        item = dialog.model_list.currentItem()
        self.assertIsNotNone(item)
        rect = dialog.model_list.visualItemRect(item)
        top = dialog.model_list.viewport().mapTo(scroll.widget(), rect.topLeft()).y()
        bottom = top + rect.height()
        self.assertGreater(bar.value(), 0)
        self.assertLessEqual(bottom, bar.value() + scroll.viewport().height() + 1)

    def test_short_to_long_refresh_has_no_excess_whitespace(self):
        def _extra_entries(total: int) -> list[ModelEntry]:
            entries = list(self.entries[:2])
            for i in range(total - len(entries)):
                path = self.root / f"grow-{i}.tzf"
                path.write_bytes(b"x")
                entries.append(
                    ModelEntry(
                        name=f"grow-{i}",
                        format="tinyasr",
                        path=path,
                        size_bytes=39_000_000,
                        managed=False,
                    )
                )
            return entries

        self.entries[:] = self.entries[:2]
        self.active = self.entries[0].path
        dialog = self._dialog()
        dialog.resize(QtCore.QSize(620, 440))
        dialog.show()
        _pump_until(self.app, lambda: False, timeout=0.05)

        self.entries[:] = _extra_entries(20)
        dialog._refresh_list()
        _pump_until(self.app, lambda: False, timeout=0.1)
        last = dialog.model_list.visualItemRect(dialog.model_list.item(dialog.model_list.count() - 1))
        self.assertEqual(dialog.model_list.verticalScrollBar().maximum(), 0)
        self.assertLessEqual(dialog.model_list.height() - last.bottom(), 64)

        fresh = self._dialog()
        fresh.resize(QtCore.QSize(620, 440))
        fresh.show()
        _pump_until(self.app, lambda: False, timeout=0.1)
        fresh_last = fresh.model_list.visualItemRect(fresh.model_list.item(fresh.model_list.count() - 1))
        self.assertEqual(fresh.model_list.verticalScrollBar().maximum(), 0)
        self.assertLessEqual(fresh.model_list.height() - fresh_last.bottom(), 64)

    def test_page_down_and_page_up_step_by_outer_viewport(self):
        for i in range(17):
            path = self.root / f"page-{i}.tzf"
            path.write_bytes(b"x")
            self.entries.append(
                ModelEntry(
                    name=f"page-{i}",
                    format="tinyasr",
                    path=path,
                    size_bytes=39_000_000,
                    managed=False,
                )
            )
        dialog = self._dialog()
        dialog.resize(QtCore.QSize(620, 440))
        dialog.show()
        _pump_until(self.app, lambda: False, timeout=0.05)
        dialog.model_list.setFocus()
        dialog.model_list.setCurrentRow(0)
        self.app.processEvents()

        QTest.keyClick(dialog.model_list, Qt.Key.Key_PageDown)
        self.app.processEvents()
        row1 = dialog.model_list.currentRow()
        self.assertTrue(self._current_row_visible(dialog))

        QTest.keyClick(dialog.model_list, Qt.Key.Key_PageDown)
        self.app.processEvents()
        row2 = dialog.model_list.currentRow()
        self.assertTrue(self._current_row_visible(dialog))

        QTest.keyClick(dialog.model_list, Qt.Key.Key_PageUp)
        self.app.processEvents()
        row3 = dialog.model_list.currentRow()
        self.assertTrue(self._current_row_visible(dialog))

        self.assertGreater(row1, 0)
        self.assertGreater(row2, row1)
        self.assertLess(row2, 19)
        self.assertLess(row3, row2)

    def test_grow_then_shrink_at_scroll_zero_keeps_newly_visible_selection(self):
        for i in range(17):
            path = self.root / f"gs-{i}.tzf"
            path.write_bytes(b"x")
            self.entries.append(
                ModelEntry(
                    name=f"gs-{i}",
                    format="tinyasr",
                    path=path,
                    size_bytes=39_000_000,
                    managed=False,
                )
            )
        dialog = self._dialog()
        dialog.resize(QtCore.QSize(620, 440))
        dialog.show()
        _pump_until(self.app, lambda: False, timeout=0.05)
        scroll = dialog.findChild(QScrollArea)
        bar = scroll.verticalScrollBar()
        bar.setValue(0)
        self.app.processEvents()

        hidden_row = None
        for i in range(dialog.model_list.count()):
            dialog.model_list.setCurrentRow(i)
            bar.setValue(0)
            self.app.processEvents()
            if not self._current_row_visible(dialog):
                hidden_row = i
                break
        self.assertIsNotNone(hidden_row)
        dialog.model_list.setCurrentRow(hidden_row)
        bar.setValue(0)
        self.app.processEvents()
        self.assertFalse(self._current_row_visible(dialog))

        dialog.resize(QtCore.QSize(620, 700))
        self.assertTrue(
            _pump_until(self.app, lambda: self._current_row_visible(dialog)),
            "row should become visible when dialog grows taller at scroll 0",
        )

        dialog.resize(QtCore.QSize(620, 440))
        _pump_until(self.app, lambda: False, timeout=0.1)
        self.assertTrue(
            self._current_row_visible(dialog),
            "selection revealed by growing at scroll 0 must stay visible after shrinking",
        )

    def test_delete_disabled_for_ancestor_and_descendant_of_active(self):
        bundle = self.root / "ct2-bundle"
        active_inner = bundle / "ct2-ckb"
        nested_child = active_inner / "sub-ckpt"
        nested_child.mkdir(parents=True)
        self.entries = [
            ModelEntry(
                name="ct2-bundle",
                format="ct2",
                path=bundle,
                size_bytes=128,
                managed=True,
            ),
            ModelEntry(
                name="sub-ckpt",
                format="ct2",
                path=nested_child,
                size_bytes=64,
                managed=True,
            ),
        ]
        self.active = active_inner
        dialog = self._dialog()
        dialog.show()
        self.app.processEvents()

        dialog.model_list.setCurrentRow(0)
        self.app.processEvents()
        self.assertFalse(dialog.btn_delete.isEnabled())

        dialog.model_list.setCurrentRow(1)
        self.app.processEvents()
        self.assertFalse(dialog.btn_delete.isEnabled())

    def test_theme_styles_inputs_and_list_items(self):
        sheet = build_stylesheet(self.fonts)
        self.assertIn("QLineEdit#commandInput", sheet)
        self.assertIn("QPushButton#dialogConfirm", sheet)
        self.assertIn("QListWidget#commandList::item:selected", sheet)
        self.assertIn("QScrollBar:horizontal", sheet)


class ModelsDialogDownloadTests(unittest.TestCase):
    """Progress and cancel behaviour for preset downloads."""

    @classmethod
    def setUpClass(cls):
        cls.app = _get_app()
        cls.fonts = load_fonts()
        cls.app.setStyleSheet(build_stylesheet(cls.fonts))

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "models"
        self.root.mkdir()

    def _dialog(self, run) -> ModelsDialog:
        dialog = ModelsDialog(
            entries=[],
            active_path=None,
            fonts=self.fonts,
            models_dir=self.root,
            on_import_ct2_dir=lambda p: None,
            on_import_ct2_zip=lambda p: None,
            on_import_gguf=lambda p: None,
            on_use=lambda e: None,
            on_delete=lambda e: None,
            on_refresh=lambda: ([], None),
            on_download=run,
        )
        # Unconditional teardown, in reverse-registration order: first stop
        # any in-flight download and wait for its worker thread, then close
        # (the dialog refuses to close while a download is active).
        self.addCleanup(dialog.close)
        self.addCleanup(self._stop_downloads, dialog)
        return dialog

    def _stop_downloads(self, dialog) -> None:
        for event in dialog._cancel_events.values():
            event.set()
        _pump_until(self.app, lambda: not dialog._downloads)

    def _download_button(self, dialog, text):
        return next(b for b in dialog._download_buttons.values() if b.text() == text)

    def test_cancel_button_cancels_active_download(self):
        import threading

        from deng.provision import DownloadCancelled

        started = threading.Event()

        def fake_run(preset, progress, should_cancel=None):
            started.set()
            while True:
                if should_cancel():
                    # One last report after cancellation was requested: the
                    # dialog must not let it overwrite the cancel notice.
                    progress(0.4, "Downloading test model")
                    raise DownloadCancelled()
                progress(0.4, "Downloading test model")
                time.sleep(0.01)

        dialog = self._dialog(fake_run)
        dialog.show()
        self._download_button(dialog, "Download").click()
        self.app.processEvents()
        self.assertTrue(started.wait(2))
        self.assertTrue(
            _pump_until(self.app, lambda: dialog.progress_bar.isVisible()),
            "progress bar must be visible during a download",
        )
        self.assertEqual(self._download_button(dialog, "Cancel").isEnabled(), True)
        self._download_button(dialog, "Cancel").click()
        self.app.processEvents()
        self.assertTrue(
            _pump_until(self.app, lambda: not dialog._downloads),
            "download bookkeeping must clear after cancel",
        )
        # Wind-down progress must never have overwritten the cancel state.
        self.assertNotIn("%", dialog.status_label.text())
        self.assertIn("cancel", dialog.status_label.text().lower())
        self.assertFalse(dialog.progress_bar.isVisible())
        self.assertEqual(self._download_button(dialog, "Download").isEnabled(), True)

    def test_cancel_pending_allows_closing_dialog(self):
        import threading

        started = threading.Event()
        release = threading.Event()
        self.addCleanup(release.set)

        def fake_run(preset, progress, should_cancel=None):
            started.set()
            release.wait(5)

        dialog = self._dialog(fake_run)
        dialog.show()
        self._download_button(dialog, "Download").click()
        self.app.processEvents()
        self.assertTrue(started.wait(2))
        # While transferring and not cancelled, close is refused.
        self.assertFalse(dialog.close())
        self.assertTrue(dialog.isVisible())
        # After pressing Cancel, close is allowed even while the worker
        # winds down (a stalled server can hold the transfer open).
        self._download_button(dialog, "Cancel").click()
        self.app.processEvents()
        self.assertTrue(dialog.close())
        self.assertFalse(dialog.isVisible())
        # The worker still finishes cleanly in the background.
        release.set()
        self.assertTrue(
            _pump_until(self.app, lambda: not dialog._downloads),
            "wound-down download must clear its bookkeeping",
        )

    def test_shutdown_downloads_stops_workers_before_destroy(self):
        import threading

        started = threading.Event()

        def fake_run(preset, progress, should_cancel=None):
            started.set()
            while should_cancel is not None and not should_cancel():
                time.sleep(0.01)

        dialog = self._dialog(fake_run)
        dialog.show()
        self._download_button(dialog, "Download").click()
        self.app.processEvents()
        self.assertTrue(started.wait(2))
        thread = next(iter(dialog._downloads.values()))
        self.assertTrue(thread.isRunning())
        # Application exit path: workers must terminate before destruction.
        dialog.shutdown_downloads()
        self.assertFalse(thread.isRunning())

    def test_shutdown_parks_worker_that_ignores_cancel_without_terminate(self):
        import threading

        from deng.ui.models_dialog import _PARKED_THREADS

        started = threading.Event()
        release = threading.Event()
        self.addCleanup(release.set)

        def stubborn_run(preset, progress, should_cancel=None):
            started.set()
            release.wait(5)

        dialog = self._dialog(stubborn_run)
        dialog.show()
        self._download_button(dialog, "Download").click()
        self.app.processEvents()
        self.assertTrue(started.wait(2))
        thread = next(iter(dialog._downloads.values()))
        self.assertTrue(thread.isRunning())
        with mock.patch.object(thread, "terminate") as terminate_spy:
            dialog.shutdown_downloads(wait_ms=100)
            terminate_spy.assert_not_called()
        self.assertIsNone(thread.parent())
        parked = [item for item in _PARKED_THREADS if item[0] is thread]
        self.assertEqual(len(parked), 1)
        release.set()
        self.assertTrue(
            _pump_until(self.app, lambda: not thread.isRunning() and all(item[0] is not thread for item in _PARKED_THREADS)),
            "parked thread must finish and unpark once released",
        )

    def test_progress_events_throttled_per_percent(self):
        import threading

        from deng.ui.models_dialog import _DownloadWorker

        worker = _DownloadWorker(None, lambda *a: None, threading.Event())
        for _ in range(50):
            worker._progress(0.42, "Downloading test model")
        events = worker.take_events()
        self.assertEqual(len([e for e in events if e[0] == "progress"]), 1)
        # A different percent still gets through.
        worker._progress(0.43, "Downloading test model")
        self.assertEqual(len(worker.take_events()), 1)

    def test_drain_coalesces_progress_events(self):
        import threading

        from deng.ui.models_dialog import _DownloadWorker

        dialog = self._dialog(lambda *a: None)
        worker = _DownloadWorker(None, lambda *a: None, threading.Event())
        for frac in (0.1, 0.2, 0.3):
            worker._emit(("progress", frac, "Downloading test model"))
        dialog._workers["p"] = worker
        dialog._downloads["p"] = object()
        dialog._drain_download_events()
        # Only the newest fraction is applied; the queue is fully drained.
        self.assertEqual(dialog.progress_bar.value(), 30)
        self.assertIn("30%", dialog.status_label.text())
        self.assertEqual(worker.take_events(), [])

    def test_progress_bar_tracks_download(self):
        import threading

        started = threading.Event()
        release = threading.Event()
        self.addCleanup(release.set)

        def fake_run(preset, progress, should_cancel=None):
            started.set()
            progress(0.55, "Downloading test model")
            release.wait(5)

        dialog = self._dialog(fake_run)
        dialog.show()
        self._download_button(dialog, "Download").click()
        self.app.processEvents()
        self.assertTrue(started.wait(2))
        self.assertTrue(
            _pump_until(self.app, lambda: dialog.progress_bar.isVisible() and dialog.progress_bar.value() == 55),
            "progress bar must reflect the reported fraction",
        )
        self.assertIn("55%", dialog.status_label.text())
        release.set()
        self.assertTrue(
            _pump_until(self.app, lambda: not dialog._downloads),
            "download must finish after the runner returns",
        )
        self.assertFalse(dialog.progress_bar.isVisible())
        self.assertIn("complete", dialog.status_label.text().lower())


class ProvisionCancelTests(unittest.TestCase):
    """Cancellation checkpoints in the real download routines (mocked network)."""

    def _fake_response(self, chunks):
        class _Resp:
            def __init__(self, chunk_data):
                self.headers = {"Content-Length": str(sum(len(c) for c in chunk_data))}
                self._chunks = list(chunk_data)

            def read(self, size=-1):  # noqa: ARG002 - urllib API shape
                return self._chunks.pop(0) if self._chunks else b""

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        return _Resp(chunks)

    @mock.patch("deng.provision.validate_tzf_file")
    @mock.patch("deng.provision.urllib.request.urlopen")
    def test_tzf_cancel_before_install_commits_nothing(self, urlopen, validate):
        chunks = [b"TZ" + b"a" * 4096, b"b" * 4096]
        urlopen.return_value = self._fake_response(chunks)
        checks = iter([False, False, False, False, True])  # connect, loop x3, install
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "models" / "tinyasr-ku" / "ku.tzf"
            dest.parent.mkdir(parents=True)
            with self.assertRaises(DownloadCancelled):
                download_tzf_model(
                    "https://example/ku.tzf",
                    dest,
                    progress=lambda frac, msg: None,
                    should_cancel=lambda: next(checks),
                )
            self.assertFalse(dest.exists())
            self.assertEqual(list(dest.parent.iterdir()), [])
            # Validation is read-only and runs before the final checkpoint.
            validate.assert_called_once()

    @mock.patch("deng.provision.urllib.request.urlopen")
    def test_tzf_cancel_during_transfer_aborts_cleanly(self, urlopen):
        cancel_flag = [False]

        class _Chunked:
            headers = {"Content-Length": str(len(b"TZ" + b"a" * 4096) + 4096)}

            def __init__(self):
                self._chunks = [b"TZ" + b"a" * 4096, b"b" * 4096]
                self.read_calls = 0

            def read(self, size=-1):  # noqa: ARG002 - urllib API shape
                self.read_calls += 1
                chunk = self._chunks.pop(0) if self._chunks else b""
                if self.read_calls == 1:
                    cancel_flag[0] = True
                return chunk

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        resp = _Chunked()
        urlopen.return_value = resp
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "models" / "tinyasr-ku" / "ku.tzf"
            dest.parent.mkdir(parents=True)
            with self.assertRaises(DownloadCancelled):
                download_tzf_model(
                    "https://example/ku.tzf",
                    dest,
                    progress=lambda frac, msg: None,
                    should_cancel=lambda: cancel_flag[0],
                )
            urlopen.assert_called_once()
            self.assertEqual(resp.read_calls, 1)
            self.assertFalse(dest.exists())
            self.assertEqual(list(dest.parent.iterdir()), [])

    @mock.patch("deng.provision.urllib.request.urlopen")
    def test_tzf_stall_with_pending_cancel_reports_cancelled(self, urlopen):
        cancel_flag = [False]

        class _Stalled:
            headers = {"Content-Length": "100"}

            def __init__(self):
                self.read_calls = 0

            def read(self, size=-1):  # noqa: ARG002 - urllib API shape
                self.read_calls += 1
                cancel_flag[0] = True
                raise TimeoutError("socket read timed out")

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        stalled = _Stalled()
        urlopen.return_value = stalled

        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "models" / "tinyasr-ku" / "ku.tzf"
            dest.parent.mkdir(parents=True)
            # A stalled server plus a pending cancel must surface as a
            # cancellation, not a generic timeout error.
            with self.assertRaises(DownloadCancelled):
                download_tzf_model(
                    "https://example/ku.tzf",
                    dest,
                    progress=lambda frac, msg: None,
                    should_cancel=lambda: cancel_flag[0],
                )
            self.assertEqual(stalled.read_calls, 1)
            self.assertFalse(dest.exists())
            self.assertEqual(list(dest.parent.iterdir()), [])

    @mock.patch("deng.provision.urllib.request.urlopen")
    def test_tzf_cancel_before_connect_never_opens_connection(self, urlopen):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "models" / "tinyasr-ku" / "ku.tzf"
            dest.parent.mkdir(parents=True)
            with self.assertRaises(DownloadCancelled):
                download_tzf_model(
                    "https://example/ku.tzf",
                    dest,
                    progress=lambda frac, msg: None,
                    should_cancel=lambda: True,
                )
            urlopen.assert_not_called()
            self.assertEqual(list(dest.parent.iterdir()), [])

    @mock.patch("deng.provision.urllib.request.urlopen")
    def test_tzf_cancel_during_connect_timeout_reports_cancelled(self, urlopen):
        urlopen.side_effect = TimeoutError("connect timed out")
        # False at the pre-connect check, True once the connect times out.
        seen = []

        def should_cancel():
            if seen:
                return True
            seen.append(1)
            return False

        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "models" / "tinyasr-ku" / "ku.tzf"
            dest.parent.mkdir(parents=True)
            with self.assertRaises(DownloadCancelled):
                download_tzf_model(
                    "https://example/ku.tzf",
                    dest,
                    progress=lambda frac, msg: None,
                    should_cancel=should_cancel,
                )
            self.assertEqual(list(dest.parent.iterdir()), [])

    @mock.patch("deng.provision.urllib.request.urlopen")
    def test_tzf_trickle_transfer_honors_cancel_between_pieces(self, urlopen):
        cancel_flag = [False]

        class _Trickle:
            headers = {"Content-Length": "100"}

            def __init__(self):
                self.read1_calls = 0

            def read1(self, size):  # noqa: ARG002 - http.client API shape
                self.read1_calls += 1
                cancel_flag[0] = True
                return b"TZ"  # one tiny piece per call, never a full chunk

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        trickle = _Trickle()
        urlopen.return_value = trickle

        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "models" / "tinyasr-ku" / "ku.tzf"
            dest.parent.mkdir(parents=True)
            with self.assertRaises(DownloadCancelled):
                download_tzf_model(
                    "https://example/ku.tzf",
                    dest,
                    progress=lambda frac, msg: None,
                    should_cancel=lambda: cancel_flag[0],
                )
            self.assertEqual(trickle.read1_calls, 1)
    @mock.patch("deng.provision.urllib.request.urlopen")
    def test_tzf_cancel_during_wrapped_connect_timeout_reports_cancelled(self, urlopen):
        import urllib.error

        urlopen.side_effect = urllib.error.URLError(TimeoutError("connect timed out"))
        # False at the pre-connect check, True once the connect times out.
        seen = []

        def should_cancel():
            if seen:
                return True
            seen.append(1)
            return False

        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "models" / "tinyasr-ku" / "ku.tzf"
            dest.parent.mkdir(parents=True)
            with self.assertRaises(DownloadCancelled):
                download_tzf_model(
                    "https://example/ku.tzf",
                    dest,
                    progress=lambda frac, msg: None,
                    should_cancel=should_cancel,
                )
            self.assertEqual(list(dest.parent.iterdir()), [])

    @mock.patch("deng.provision.validate_tzf_file")
    @mock.patch("deng.provision.urllib.request.urlopen")
    def test_tzf_split_gzip_signature_still_unpacked(self, urlopen, validate):
        import gzip as gzip_mod

        payload = gzip_mod.compress(b"TZF1" + b"\x00" * 32)
        # read1() can return single bytes: feed the gzip payload one byte
        # per call so the signature is split across many reads.
        pieces = [bytes([b]) for b in payload]

        class _Piecewise:
            headers = {"Content-Length": str(len(payload))}

            def read1(self, size):  # noqa: ARG002 - http.client API shape
                return pieces.pop(0) if pieces else b""

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        urlopen.return_value = _Piecewise()
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "models" / "tinyasr-ku" / "ku.tzf"
            dest.parent.mkdir(parents=True)
            result = download_tzf_model(
                "https://example/ku.tzf",
                dest,
                progress=lambda frac, msg: None,
            )
            self.assertEqual(result, dest)
            self.assertTrue(dest.exists())
            self.assertEqual(dest.read_bytes(), b"TZF1" + b"\x00" * 32)
            validate.assert_called_once()


if __name__ == "__main__":
    unittest.main()
