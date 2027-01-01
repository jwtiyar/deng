"""Native Qt 6 Model Manager dialog for importing, downloading, and switching models."""

from __future__ import annotations

import threading
from pathlib import Path

from PySide6.QtCore import QEvent, QObject, Qt, QThread, QTimer, Slot
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from ..model_store import ModelEntry, format_size
from ..provision import (
    MODEL_CATALOG,
    DownloadCancelled,
    ModelPreset,
    describe_model_entry,
    preset_installed,
)
from .theme import FontFamilies

_ROLE_ENTRY = Qt.ItemDataRole.UserRole
_CANCELLED_MARK = "__cancelled__"

_NO_DONE = object()

# Threads parked at process exit after refusing both cooperative and forced
# shutdown; holding them prevents QThread destruction aborts.
_PARKED_THREADS: set = set()




class _DownloadWorker(QObject):
    """Runs a preset download off the GUI thread.

    Results are appended to a lock-guarded queue that the dialog drains from
    the GUI thread, instead of relying on cross-thread signal delivery.
    """

    def __init__(self, preset: ModelPreset, run, cancel_event: threading.Event) -> None:
        super().__init__()
        self._preset = preset
        self._run = run
        self._cancel_event = cancel_event
        self._lock = threading.Lock()
        self._events: list[tuple] = []
        self._last_percent = -1

    def _emit(self, event: tuple) -> None:
        with self._lock:
            self._events.append(event)

    def take_events(self) -> list[tuple]:
        """Return and clear pending events (drained on the GUI thread)."""
        with self._lock:
            events = self._events
            self._events = []
            return events

    def _progress(self, frac: float, msg: str) -> None:
        # Throttle at the source: incremental reads can be tiny, and the
        # GUI only repaints per-percent anyway.
        percent = int(frac * 100)
        if percent == self._last_percent:
            return
        self._last_percent = percent
        self._emit(("progress", frac, msg))

    @Slot()
    def run(self) -> None:
        try:
            self._run(self._preset, self._progress, self._cancel_event.is_set)
        except DownloadCancelled:
            self._emit(("done", _CANCELLED_MARK))
        except Exception as exc:  # noqa: BLE001 - surfaced verbatim to the UI
            self._emit(("done", f"{type(exc).__name__}: {exc}"))
        else:
            self._emit(("done", None))


class ModelsDialog(QDialog):
    """Manage local CTranslate2 folders/ZIPs and transcribe.cpp GGUF models."""

    def __init__(
        self,
        *,
        entries: list[ModelEntry],
        active_path: Path | None,
        fonts: FontFamilies,
        models_dir: Path,
        asr_root: Path | None = None,
        on_import_ct2_dir,
        on_import_ct2_zip,
        on_import_gguf,
        on_use,
        on_delete,
        on_refresh,
        on_download=None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("modalDialog")
        self.setWindowTitle("Models")
        self.setMinimumSize(620, 440)
        self.setMaximumWidth(680)
        self._fonts = fonts
        self._active_path = active_path.resolve() if active_path is not None else None
        self._models_dir = Path(models_dir)
        self._asr_root = asr_root
        self._on_import_ct2_dir = on_import_ct2_dir
        self._on_import_ct2_zip = on_import_ct2_zip
        self._on_import_gguf = on_import_gguf
        self._on_use = on_use
        self._on_delete = on_delete
        self._on_refresh = on_refresh
        self._on_download = on_download
        self._downloads: dict[str, QThread] = {}
        self._cancel_events: dict[str, threading.Event] = {}
        self._workers: dict[str, _DownloadWorker] = {}
        self._download_buttons: dict[str, QPushButton] = {}
        self._list_height_boost = 0
        self._keep_selection_visible = True
        self._cancel_pending = False
        self._download_timer: QTimer | None = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(12)

        title = QLabel("Models")
        title.setObjectName("dialogTitle")
        layout.addWidget(title)

        hint = QLabel(
            "Import CTranslate2 folders/ZIPs (config.json, model.bin, vocabulary.json) "
            "or transcribe.cpp GGUF (.gguf) files, or download a model below. "
            "Legacy whisper.cpp .bin files are not supported."
        )
        hint.setObjectName("dialogBody")
        hint.setWordWrap(True)
        layout.addWidget(hint)

        scroll = QScrollArea()
        scroll.setObjectName("dialogScroll")
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._scroll = scroll
        self._scroll.verticalScrollBar().valueChanged.connect(self._track_selection_visibility)
        content = QWidget()
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(0, 0, 0, 0)
        content_layout.setSpacing(12)

        self.model_list = QListWidget()
        self.model_list.setObjectName("commandList")
        self.model_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.model_list.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.model_list.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        self.model_list.setSpacing(2)
        self.model_list.currentItemChanged.connect(self._sync_buttons)
        self.model_list.currentItemChanged.connect(self._scroll_selection_into_view)
        self.model_list.itemDoubleClicked.connect(lambda _item: self._use_selected())
        self.model_list.installEventFilter(self)
        content_layout.addWidget(self.model_list)

        download_header = QLabel("Available to Download")
        download_header.setObjectName("dialogBody")
        content_layout.addWidget(download_header)

        for preset in MODEL_CATALOG:
            preset_box = QWidget()
            preset_layout = QVBoxLayout(preset_box)
            preset_layout.setContentsMargins(0, 0, 0, 0)
            preset_layout.setSpacing(2)

            name_row = QHBoxLayout()
            name_row.setSpacing(8)
            name_label = QLabel(f"{preset.name}   [{preset.format.upper()} · {preset.size_label}]")
            name_label.setObjectName("dialogBody")
            name_row.addWidget(name_label, 1)
            download_btn = QPushButton("Download")
            download_btn.setObjectName("retryButton")
            download_btn.clicked.connect(
                lambda checked=False, p=preset: self._download_clicked(p)
            )
            self._download_buttons[preset.id] = download_btn
            name_row.addWidget(download_btn)
            preset_layout.addLayout(name_row)

            desc_label = QLabel(preset.description)
            desc_label.setObjectName("dialogBody")
            desc_label.setWordWrap(True)
            preset_layout.addWidget(desc_label)

            content_layout.addWidget(preset_box)

        scroll.setWidget(content)
        layout.addWidget(scroll, 1)

        self.progress_bar = QProgressBar()
        self.progress_bar.setObjectName("loadingProgress")
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.hide()
        layout.addWidget(self.progress_bar)

        self.status_label = QLabel("")
        self.status_label.setObjectName("dialogBody")
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)

        import_row = QHBoxLayout()
        import_row.setSpacing(8)
        self.btn_ct2_dir = QPushButton("Import CT2 Folder")
        self.btn_ct2_dir.setObjectName("dialogCancel")
        self.btn_ct2_dir.clicked.connect(self._pick_ct2_dir)
        self.btn_ct2_zip = QPushButton("Import CT2 ZIP")
        self.btn_ct2_zip.setObjectName("dialogCancel")
        self.btn_ct2_zip.clicked.connect(self._pick_ct2_zip)
        self.btn_gguf = QPushButton("Import GGUF")
        self.btn_gguf.setObjectName("dialogCancel")
        self.btn_gguf.clicked.connect(self._pick_gguf)
        import_row.addWidget(self.btn_ct2_dir)
        import_row.addWidget(self.btn_ct2_zip)
        import_row.addWidget(self.btn_gguf)
        import_row.addStretch(1)
        layout.addLayout(import_row)

        action_row = QHBoxLayout()
        action_row.setSpacing(8)
        self.btn_delete = QPushButton("Delete")
        self.btn_delete.setObjectName("dialogDanger")
        self.btn_delete.clicked.connect(self._delete_selected)
        self.btn_use = QPushButton("Use Selected")
        self.btn_use.setObjectName("retryButton")
        self.btn_use.clicked.connect(self._use_selected)
        self.btn_close = QPushButton("Close")
        self.btn_close.setObjectName("dialogCancel")
        self.btn_close.clicked.connect(self.accept)
        action_row.addWidget(self.btn_delete)
        action_row.addStretch(1)
        action_row.addWidget(self.btn_use)
        action_row.addWidget(self.btn_close)
        layout.addLayout(action_row)

        self.set_entries(entries, active_path)
        self._refresh_download_buttons()

    def set_entries(self, entries: list[ModelEntry], active_path: Path | None) -> None:
        self._active_path = active_path.resolve() if active_path is not None else None
        self._list_height_boost = 0
        self._keep_selection_visible = True
        self.model_list.clear()
        selected_row = 0
        for idx, entry in enumerate(entries):
            is_active = self._active_path is not None and entry.path.resolve() == self._active_path
            badge = {"gguf": "GGUF", "tinyasr": "TINYASR"}.get(entry.format, "CT2")
            source = "imported" if entry.managed else "workspace"
            active_tag = "  ·  ACTIVE" if is_active else ""
            text = f"{entry.name}   [{badge} · {format_size(entry.size_bytes)} · {source}]{active_tag}"
            description = describe_model_entry(entry.name, entry.path)
            if description:
                text += f"\n{description}"
            item = QListWidgetItem(text)
            item.setData(_ROLE_ENTRY, entry)
            self.model_list.addItem(item)
            if is_active:
                selected_row = idx
        self._sync_list_height()
        if entries:
            self.model_list.setCurrentRow(selected_row)
        self._sync_buttons()
        # The setCurrentRow above may have requested a scroll while the list
        # still had its pre-layout height; revisit after the layout settles.
        QTimer.singleShot(0, self._reveal_selection)
        self._refresh_download_buttons()

    def _reveal_selection(self, _pass: int = 0, *, reveal: bool = True) -> None:
        """After the layout settles: refit the list height, optionally revealing selection."""
        before = self.model_list.height()
        self._sync_list_height()
        if reveal:
            self._scroll_selection_into_view(self.model_list.currentItem())
        else:
            self._keep_selection_visible = self._is_selection_visible()
        if self.model_list.height() != before and _pass < 3:
            # The height moved again; give the layout another pass, bounded.
            QTimer.singleShot(0, lambda: self._reveal_selection(_pass + 1, reveal=reveal))

    def _sync_list_height(self) -> None:
        """Fit the list to its content so only the dialog's outer scroll bar scrolls."""
        model = self.model_list.model()
        rows = model.rowCount() if model is not None else 0
        if rows == 0:
            self._list_height_boost = 0
            self.model_list.setFixedHeight(64)
            return
        total = 0
        for row in range(rows):
            total += self.model_list.sizeHintForIndex(model.index(row, 0)).height()
        total += self.model_list.spacing() * (rows - 1)
        total += 2 * self.model_list.frameWidth()
        # Qt's laid-out content runs a little taller than the per-item size hints
        # (spacing and margin rounding scale with row count), so pad per row and
        # absorb any pixel overflow the list's scroll bar reports (ScrollPerPixel).
        total += 2 * rows + 4
        # Monotonic within a single list population to avoid height oscillation;
        # reset in set_entries() whenever the list contents change.
        target = total + self._list_height_boost
        self.model_list.setFixedHeight(target)
        if not self.model_list.isVisible():
            return
        self.model_list.updateGeometries()
        if self.model_list.viewport().height() < self.model_list.contentsRect().height():
            return
        overflow = self.model_list.verticalScrollBar().maximum()
        if overflow > 0:
            self._list_height_boost += overflow
            self.model_list.setFixedHeight(total + self._list_height_boost)
            self.model_list.updateGeometries()

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if (
            watched is self.model_list
            and event.type() == QEvent.Type.KeyPress
            and event.key() in (Qt.Key.Key_PageDown, Qt.Key.Key_PageUp)
            and (event.modifiers() & ~Qt.KeyboardModifier.KeypadModifier)
            == Qt.KeyboardModifier.NoModifier
        ):
            self._page_step(1 if event.key() == Qt.Key.Key_PageDown else -1)
            return True
        return super().eventFilter(watched, event)

    def _page_step(self, direction: int) -> None:
        count = self.model_list.count()
        if count == 0:
            return
        page_h = max(1, self._scroll.viewport().height())
        row = self.model_list.currentRow()
        if row < 0:
            row = 0
        cur_rect = self.model_list.visualItemRect(self.model_list.item(row))
        target = row
        if direction > 0:
            for i in range(row + 1, count):
                if self.model_list.visualItemRect(self.model_list.item(i)).bottom() <= cur_rect.top() + page_h:
                    target = i
                else:
                    break
            if target == row:
                target = min(count - 1, row + 1)
        else:
            for i in range(row - 1, -1, -1):
                if self.model_list.visualItemRect(self.model_list.item(i)).top() >= cur_rect.bottom() - page_h:
                    target = i
                else:
                    break
            if target == row:
                target = max(0, row - 1)
        self.model_list.setCurrentRow(target)
        self._scroll_selection_into_view(self.model_list.currentItem())

    def _is_selection_visible(self) -> bool:
        current = self.model_list.currentItem()
        if current is None or getattr(self, "_scroll", None) is None:
            return False
        rect = self.model_list.visualItemRect(current)
        top = self.model_list.viewport().mapTo(self._scroll.widget(), rect.topLeft()).y()
        bottom = top + rect.height()
        bar = self._scroll.verticalScrollBar()
        view_height = self._scroll.viewport().height()
        return bottom <= bar.value() + view_height + 1 and top >= bar.value() - 1

    def _track_selection_visibility(self, _value: int = 0) -> None:
        self._keep_selection_visible = self._is_selection_visible()

    def _scroll_selection_into_view(self, current: QListWidgetItem | None) -> None:
        """Keep the selected row inside the outer scroll area on keyboard navigation."""
        if current is None or getattr(self, "_scroll", None) is None:
            return
        rect = self.model_list.visualItemRect(current)
        top = self.model_list.viewport().mapTo(self._scroll.widget(), rect.topLeft()).y()
        bottom = top + rect.height()
        bar = self._scroll.verticalScrollBar()
        view_height = self._scroll.viewport().height()
        if top < bar.value():
            bar.setValue(max(0, top))
        elif bottom > bar.value() + view_height:
            bar.setValue(bottom - view_height)
        self._keep_selection_visible = True

    def showEvent(self, event) -> None:  # noqa: D102 - clamp to the screen so nothing is cut off
        super().showEvent(event)
        self._sync_list_height()
        # After the layout pass settles: absorb any engine-level content slack
        # and reveal the selected row (its earlier scroll request may have
        # been clamped by a stale scroll range).
        QTimer.singleShot(0, self._reveal_selection)
        screen = self.screen() or QApplication.primaryScreen()
        if screen is None:
            return
        avail = screen.availableGeometry()
        max_w = min(680, avail.width() - 24)
        max_h = avail.height() - 24
        # Shrink the minimum alongside the maximum: a minimum above the maximum
        # would push the effective maximum back up and clip the dialog again.
        self.setMinimumSize(min(620, max_w), min(440, max_h))
        self.setMaximumSize(max_w, max_h)
        if self.width() > max_w or self.height() > max_h:
            self.resize(min(self.width(), max_w), min(self.height(), max_h))

    def _refresh_download_buttons(self) -> None:
        busy = bool(self._downloads)
        for preset_id, button in self._download_buttons.items():
            preset = next(p for p in MODEL_CATALOG if p.id == preset_id)
            if preset_id in self._downloads:
                button.setText("Cancel")
                button.setEnabled(True)
            elif preset_installed(preset, self._models_dir, self._asr_root):
                button.setText("Installed")
                button.setEnabled(False)
            else:
                button.setText("Download")
                button.setEnabled(not busy and self._on_download is not None)

    def _download_clicked(self, preset: ModelPreset) -> None:
        if preset.id in self._downloads:
            event = self._cancel_events.get(preset.id)
            if event is not None:
                event.set()
                self._cancel_pending = True
                self._set_status("Cancelling download…")
            return
        self._start_download(preset)

    def _start_download(self, preset: ModelPreset) -> None:
        if self._on_download is None or preset.id in self._downloads:
            return
        self._set_status(f"Downloading {preset.name}…")
        cancel_event = threading.Event()
        thread = QThread(self)
        worker = _DownloadWorker(preset, self._on_download, cancel_event)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        thread.finished.connect(worker.deleteLater)
        self._downloads[preset.id] = thread
        self._cancel_events[preset.id] = cancel_event
        self._workers[preset.id] = worker
        if self._download_timer is None:
            self._download_timer = QTimer(self)
            self._download_timer.setInterval(50)
            self._download_timer.timeout.connect(self._drain_download_events)
            app = QApplication.instance()
            if app is not None:
                # Workers must terminate before this dialog can be destroyed
                # at application exit, or Qt aborts on a running QThread.
                app.aboutToQuit.connect(self.shutdown_downloads)
        if not self._download_timer.isActive():
            self._download_timer.start()
        self._refresh_download_buttons()
        thread.start()

    def _drain_download_events(self) -> None:
        """Apply queued worker events in FIFO order on the GUI thread.

        Progress events are coalesced: only the newest fraction per drain
        is applied, so a burst of tiny incremental reads cannot flood the
        GUI with redundant repaints.
        """
        for preset_id, worker in list(self._workers.items()):
            events = worker.take_events()
            if not events:
                continue
            last_progress = None
            done_error = _NO_DONE
            for event in events:
                if event[0] == "progress":
                    last_progress = event
                else:
                    done_error = event[1]
            if done_error is not _NO_DONE:
                self._download_done(preset_id, done_error)
            elif last_progress is not None:
                self._apply_download_progress(last_progress[1], last_progress[2])
        if not self._downloads:
            if self._download_timer is not None:
                self._download_timer.stop()

    def _apply_download_progress(self, frac: float, msg: str) -> None:
        if self._cancel_pending:
            # Late progress must not overwrite the cancellation notice.
            return
        self.progress_bar.show()
        self.progress_bar.setValue(int(frac * 100))
        self._set_status(f"{msg} ({frac:.0%})")

    def _download_done(self, preset_id: str, error: str | None) -> None:
        thread = self._downloads.pop(preset_id, None)
        self._cancel_events.pop(preset_id, None)
        self._workers.pop(preset_id, None)
        self._cancel_pending = False
        if thread is not None:
            thread.quit()
            thread.wait(5000)
        self.progress_bar.hide()
        if error == _CANCELLED_MARK:
            self._set_status("Download cancelled.")
        elif error:
            self._set_status(f"Download failed: {error}")
        else:
            self._set_status("Download complete. Pick a model and press Use Selected.")
        self._refresh_list()
        self._refresh_download_buttons()

    def resizeEvent(self, event) -> None:  # noqa: D102 - keep visible selection in view while resizing
        super().resizeEvent(event)
        if self.isVisible():
            reveal = self._keep_selection_visible
            QTimer.singleShot(0, lambda r=reveal: self._reveal_selection(reveal=r))

    def has_active_downloads(self) -> bool:
        """True while a download worker is still running."""
        return bool(self._downloads)

    def shutdown_downloads(self, wait_ms: int = 20000) -> None:
        """Stop all download workers before the dialog can be destroyed.

        Runs on application exit: a running QThread must never outlive its
        parent dialog, or Qt aborts the process. Cancel events make the
        worker return promptly (bounded by the socket stall timeout), and
        quit() ends the thread's event loop even though the drain timer no
        longer fires once the event loop is shutting down.
        """
        if self._download_timer is not None:
            self._download_timer.stop()
        for event in self._cancel_events.values():
            event.set()
        for thread in list(self._downloads.values()):
            if thread is None:
                continue
            thread.quit()
            # A stalled read fails within the 15s socket timeout, but
            # connection setup, extraction, or validation can run longer.
            if not thread.wait(wait_ms):
                # Last resort at process exit: the alternative is Qt
                # aborting on destruction of a running QThread. Installs
                # are committed via a rename-aside swap, so even here the
                # previous model cannot be lost.
                thread.terminate()
                if not thread.wait(5000):
                    # Truly stuck: park it so destroying the dialog cannot
                    # abort the process on a running QThread.
                    thread.setParent(None)
                    _PARKED_THREADS.add(thread)
                    thread.finished.connect(lambda t=thread: _PARKED_THREADS.discard(t))

    def _allow_close(self) -> bool:
        if not self._downloads:
            return True
        if self._cancel_pending:
            # Cancel was pressed; the worker winds down in the background
            # (the event timer keeps draining) and the dialog may close even
            # if a stalled server holds the transfer open.
            return True
        self._set_status("A download is still in progress. Press Cancel or wait for it to finish.")
        return False

    def accept(self) -> None:  # noqa: D102 - guard against active downloads
        if self._allow_close():
            super().accept()

    def reject(self) -> None:  # noqa: D102 - guard against active downloads
        if self._allow_close():
            super().reject()

    def _current_entry(self) -> ModelEntry | None:
        item = self.model_list.currentItem()
        if item is None:
            return None
        return item.data(_ROLE_ENTRY)

    def _sync_buttons(self) -> None:
        entry = self._current_entry()
        if entry is None:
            self.btn_use.setEnabled(False)
            self.btn_delete.setEnabled(False)
            return
        is_active = self._active_path is not None and entry.path.resolve() == self._active_path
        in_store = (
            entry.path.expanduser().resolve().is_relative_to(
                self._models_dir.expanduser().resolve()
            )
        )
        self.btn_use.setEnabled(not is_active)
        # Anything Deng installed into its model folder is deletable:
        # imported models and downloaded presets alike.
        self.btn_delete.setEnabled(in_store and not is_active)

    def _set_status(self, message: str) -> None:
        self.status_label.setText(message)

    def _refresh_list(self) -> None:
        entries, active_path = self._on_refresh()
        self.set_entries(entries, active_path)

    def _pick_ct2_dir(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Select CTranslate2 model folder")
        if not folder:
            return
        try:
            entry = self._on_import_ct2_dir(Path(folder))
        except Exception as exc:
            self._set_status(str(exc))
            return
        self._set_status(f"Imported {entry.name} (CT2).")
        self._refresh_list()

    def _pick_ct2_zip(self) -> None:
        zip_file, _ = QFileDialog.getOpenFileName(
            self,
            "Select CTranslate2 model ZIP",
            "",
            "ZIP archives (*.zip)",
        )
        if not zip_file:
            return
        try:
            entry = self._on_import_ct2_zip(Path(zip_file))
        except Exception as exc:
            self._set_status(str(exc))
            return
        self._set_status(f"Imported {entry.name} (CT2).")
        self._refresh_list()

    def _pick_gguf(self) -> None:
        gguf_file, _ = QFileDialog.getOpenFileName(
            self,
            "Select transcribe.cpp GGUF model",
            "",
            "GGUF models (*.gguf)",
        )
        if not gguf_file:
            return
        try:
            entry = self._on_import_gguf(Path(gguf_file))
        except Exception as exc:
            self._set_status(str(exc))
            return
        self._set_status(f"Imported {entry.name} (GGUF).")
        self._refresh_list()

    def _use_selected(self) -> None:
        entry = self._current_entry()
        if entry is None:
            return
        try:
            self._on_use(entry)
        except Exception as exc:
            self._set_status(str(exc))
            return
        self.accept()

    def _delete_selected(self) -> None:
        entry = self._current_entry()
        if entry is None:
            return
        reply = QMessageBox.question(
            self,
            "Delete model",
            f"Delete {entry.name} from Deng's model folder?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        try:
            self._on_delete(entry)
        except Exception as exc:
            self._set_status(str(exc))
            return
        self._set_status(f"Deleted {entry.name}.")
        self._refresh_list()
