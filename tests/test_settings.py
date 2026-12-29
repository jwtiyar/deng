"""Tests for Deng settings persistence, validation, and SettingsDialog."""

from __future__ import annotations

import os
import stat
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QLabel

from deng.samples import SampleExporter, SampleExportError
from deng.settings import (
    SETTINGS_FILE,
    AppSettings,
    SettingsError,
    _is_link_or_reparse,
    canonical_sample_dir,
    effective_sample_dir,
    load_settings,
    save_settings,
    validate_sample_dir,
)
from deng.ui.controller import DengController
from deng.ui.settings_dialog import SettingsDialog
from deng.ui.theme import load_fonts


class TestSettings(unittest.TestCase):
    def test_defaults_when_missing_or_corrupt(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp).resolve()
            self.assertEqual(load_settings(cfg), AppSettings())
            (cfg / SETTINGS_FILE).write_text("{not json", encoding="utf-8")
            self.assertEqual(load_settings(cfg), AppSettings())
            (cfg / SETTINGS_FILE).write_text('["not a dict"]', encoding="utf-8")
            self.assertEqual(load_settings(cfg), AppSettings())

    def test_save_and_load_forces_share_opt_in_false(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp).resolve()
            save_settings(cfg, AppSettings(sample_dir="/tmp/deng-samples", share_samples_opt_in=True))
            loaded = load_settings(cfg)
            self.assertEqual(loaded.sample_dir, "/tmp/deng-samples")
            self.assertFalse(loaded.share_samples_opt_in)

    def test_validate_sample_dir_rejects_empty_and_symlink(self) -> None:
        with self.assertRaises(SettingsError):
            validate_sample_dir("   ")
        with tempfile.TemporaryDirectory() as tmp:
            real_dir = Path(tmp).resolve() / "real"
            real_dir.mkdir()
            link = Path(tmp).resolve() / "link"
            link.symlink_to(real_dir)
            with self.assertRaises(SettingsError):
                validate_sample_dir(link)
            self.assertEqual(validate_sample_dir(real_dir), real_dir.resolve())

    def test_effective_sample_dir_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            default_dir = base / "default"
            custom_dir = base / "custom"
            self.assertEqual(effective_sample_dir(AppSettings(), default_dir), default_dir)
            resolved = effective_sample_dir(AppSettings(sample_dir=str(custom_dir)), default_dir)
            self.assertEqual(resolved, custom_dir)
            self.assertTrue(custom_dir.is_dir())

    def test_validate_sample_dir_canonicalizes_symlinked_ancestor(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            real_parent = base / "real"
            real_parent.mkdir()
            (real_parent / "clips").mkdir()
            linked_parent = base / "linked"
            linked_parent.symlink_to(real_parent, target_is_directory=True)

            validated = validate_sample_dir(linked_parent / "clips")
            self.assertEqual(validated, (real_parent / "clips").resolve())
            self.assertNotEqual(validated, linked_parent / "clips")

    @unittest.skipIf(
        os.name == "nt",
        "Windows realpath cannot resolve ancestor symlinks for not-yet-existing paths",
    )
    def test_canonicalization_applies_dotdot_after_ancestor_link(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            outer = base / "outer"
            outer.mkdir()
            target = base / "target"
            target.mkdir()
            (outer / "link").symlink_to(target, target_is_directory=True)

            # Kernel order: 'link/..' applies to link's target, so the path
            # lands beside the target, not beside the link.
            canonical = canonical_sample_dir(outer / "link" / ".." / "clips")
            self.assertEqual(canonical, base / "clips")

    def test_unknown_home_uses_settings_error_boundary(self) -> None:
        with mock.patch.object(Path, "expanduser", side_effect=RuntimeError("unknown user")):
            with self.assertRaises(SettingsError):
                validate_sample_dir("~missing/clips")
            self.assertEqual(load_settings(Path("~missing")), AppSettings())
            with self.assertRaises(SettingsError):
                save_settings(Path("~missing"), AppSettings())

    def test_invalid_persisted_path_falls_back_when_home_is_unknown(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            default_dir = Path(tmp).resolve() / "default"
            settings = AppSettings(sample_dir="~missing/clips")
            with mock.patch.object(Path, "expanduser", side_effect=RuntimeError("unknown user")):
                self.assertEqual(effective_sample_dir(settings, default_dir), default_dir)

    def test_nul_in_persisted_path_falls_back_to_default(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            config_dir = base / "config"
            config_dir.mkdir()
            default_dir = base / "default"
            (config_dir / SETTINGS_FILE).write_text(
                '{"sample_dir": "/tmp/a\\u0000b"}\n', encoding="utf-8"
            )
            settings = load_settings(config_dir)
            self.assertEqual(effective_sample_dir(settings, default_dir), default_dir)
            with self.assertRaises(SettingsError):
                validate_sample_dir("/tmp/a\x00b")

    def test_existing_regular_file_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp).resolve() / "not-a-directory"
            path.write_text("file", encoding="utf-8")
            with self.assertRaises(SettingsError):
                validate_sample_dir(path)

    def test_write_probe_rejects_when_access_check_is_misleading(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp).resolve() / "clips"
            directory.mkdir()
            with (
                mock.patch("deng.settings.os.access", return_value=True),
                mock.patch(
                    "deng.settings.tempfile.NamedTemporaryFile",
                    side_effect=PermissionError("ACL denied"),
                ),
            ):
                with self.assertRaises(SettingsError):
                    validate_sample_dir(directory)

    @unittest.skipIf(
        os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0),
        "requires a non-root POSIX user",
    )
    def test_posix_unwritable_directory_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp).resolve() / "clips"
            directory.mkdir()
            directory.chmod(0o555)
            try:
                with self.assertRaises(SettingsError):
                    validate_sample_dir(directory)
            finally:
                directory.chmod(0o755)

    def test_validation_detects_path_change(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            candidate = base / "clips"
            candidate.mkdir()
            canonical = candidate.resolve()
            with mock.patch(
                "deng.settings._resolve_candidate",
                side_effect=[canonical, base / "changed"],
            ):
                with self.assertRaisesRegex(SettingsError, "changed during validation"):
                    validate_sample_dir(candidate)

    def test_stat_error_on_existing_dir_raises_settings_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp).resolve() / "clips"
            directory.mkdir()
            with mock.patch.object(Path, "exists", side_effect=PermissionError("denied")):
                with self.assertRaises(SettingsError):
                    validate_sample_dir(directory)

    def test_resolved_is_dir_error_raises_settings_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp).resolve() / "clips"
            with mock.patch.object(Path, "is_dir", side_effect=PermissionError("denied")):
                with self.assertRaises(SettingsError):
                    validate_sample_dir(directory)

    def test_stat_error_on_custom_path_falls_back_to_default(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            default_dir = base / "default"
            custom_dir = base / "custom"
            settings = AppSettings(sample_dir=str(custom_dir))
            original_exists = Path.exists

            def fail_custom_exists(path: Path, *args, **kwargs):
                if path == custom_dir:
                    raise PermissionError("denied")
                return original_exists(path, *args, **kwargs)

            with mock.patch.object(
                Path, "exists", autospec=True, side_effect=fail_custom_exists
            ):
                self.assertEqual(effective_sample_dir(settings, default_dir), default_dir)

    def test_symlinked_settings_file_is_ignored(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            config_dir = base / "config"
            config_dir.mkdir()
            real_settings = base / "real-settings.json"
            real_settings.write_text('{"sample_dir": "/tmp/clips"}', encoding="utf-8")
            (config_dir / SETTINGS_FILE).symlink_to(real_settings)
            self.assertEqual(load_settings(config_dir), AppSettings())

    @unittest.skipIf(
        os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0),
        "requires a non-root POSIX user",
    )
    def test_untraversable_config_dir_falls_back_to_defaults(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config_dir = Path(tmp).resolve() / "config"
            config_dir.mkdir()
            config_dir.chmod(0o000)
            try:
                self.assertEqual(load_settings(config_dir), AppSettings())
            finally:
                config_dir.chmod(0o755)

    def test_config_dir_stat_errors_fall_back_to_defaults(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config_dir = Path(tmp).resolve() / "config"
            config_dir.mkdir()
            with mock.patch.object(Path, "is_file", side_effect=PermissionError("denied")):
                self.assertEqual(load_settings(config_dir), AppSettings())

    @unittest.skipIf(os.name == "nt", "POSIX allows deleting the current directory")
    def test_relative_path_with_deleted_cwd_falls_back_to_default(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            default_dir = base / "default"
            deleted_cwd = base / "deleted-cwd"
            deleted_cwd.mkdir()
            previous_cwd = os.getcwd()
            os.chdir(deleted_cwd)
            try:
                deleted_cwd.rmdir()
                settings = AppSettings(sample_dir="relative/clips")
                self.assertEqual(effective_sample_dir(settings, default_dir), default_dir)
            finally:
                os.chdir(previous_cwd)

    def test_windows_reparse_tag_policy(self) -> None:
        directory_mode = stat.S_IFDIR | 0o755
        cases = (
            (
                "symlink",
                SimpleNamespace(
                    st_mode=directory_mode,
                    st_reparse_tag=0xA000000C,
                    st_file_attributes=0x400,
                ),
                True,
            ),
            (
                "junction",
                SimpleNamespace(
                    st_mode=directory_mode,
                    st_reparse_tag=0xA0000003,
                    st_file_attributes=0x400,
                ),
                True,
            ),
            (
                "cloud sync",
                SimpleNamespace(
                    st_mode=directory_mode,
                    st_reparse_tag=0x9000101A,
                    st_file_attributes=0x400,
                ),
                False,
            ),
            (
                "regular directory",
                SimpleNamespace(st_mode=directory_mode, st_reparse_tag=0, st_file_attributes=0),
                False,
            ),
            (
                "missing tag fallback",
                SimpleNamespace(st_mode=directory_mode, st_file_attributes=0x400),
                True,
            ),
        )
        with mock.patch("deng.settings.os.name", "nt"):
            for name, info, expected in cases:
                with self.subTest(name=name):
                    self.assertEqual(_is_link_or_reparse(info), expected)


class TestSettingsDialog(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])
        cls.fonts = load_fonts()

    def test_upload_toggle_is_visible_disabled_and_off(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            default_dir = base / "default"
            saved: list[Path] = []
            reset_calls: list[bool] = []
            dialog = SettingsDialog(
                current_sample_dir=default_dir,
                default_sample_dir=default_dir,
                fonts=self.fonts,
                on_save_sample_dir=lambda p: saved.append(p),
                on_reset_sample_dir=lambda: reset_calls.append(True),
            )
            self.assertFalse(dialog.share_switch.isEnabled())
            self.assertFalse(dialog.share_switch.isChecked())

            custom = base / "my-clips"
            dialog.sample_dir_input.setText(str(custom))
            dialog._save()
            self.assertEqual(saved, [custom.resolve()])
            self.assertEqual(reset_calls, [])
            self.assertFalse(default_dir.exists())

            dialog.reset_button.click()
            self.assertEqual(dialog.sample_dir_input.text(), str(default_dir))
            dialog._save()
            self.assertEqual(reset_calls, [True])

    def test_reset_default_can_use_canonicalized_ancestor(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            real_parent = base / "real"
            real_parent.mkdir()
            default_dir = real_parent / "default"
            default_dir.mkdir()
            linked_parent = base / "linked"
            linked_parent.symlink_to(real_parent, target_is_directory=True)
            linked_default = linked_parent / "default"
            reset_calls: list[bool] = []
            dialog = SettingsDialog(
                current_sample_dir=linked_default,
                default_sample_dir=linked_default,
                fonts=self.fonts,
                on_save_sample_dir=lambda p: None,
                on_reset_sample_dir=lambda: reset_calls.append(True),
            )
            dialog._save()
            self.assertEqual(reset_calls, [True])
            dialog.close()

    def test_canonical_target_of_symlinked_default_is_saved_not_reset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            real_default = base / "real-default"
            real_default.mkdir()
            default_link = base / "default"
            default_link.symlink_to(real_default, target_is_directory=True)
            saved: list[Path] = []
            reset_calls: list[bool] = []
            dialog = SettingsDialog(
                current_sample_dir=default_link,
                default_sample_dir=default_link,
                fonts=self.fonts,
                on_save_sample_dir=lambda p: saved.append(p),
                on_reset_sample_dir=lambda: reset_calls.append(True),
            )
            dialog.sample_dir_input.setText(str(real_default))
            dialog._save()
            self.assertEqual(saved, [real_default.resolve()])
            self.assertEqual(reset_calls, [])
            dialog.close()

    def test_default_resolution_error_does_not_block_custom_save(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            default_dir = base / "default"
            default_dir.mkdir()
            custom = base / "custom"
            saved: list[Path] = []
            dialog = SettingsDialog(
                current_sample_dir=default_dir,
                default_sample_dir=default_dir,
                fonts=self.fonts,
                on_save_sample_dir=lambda p: saved.append(p),
                on_reset_sample_dir=lambda: None,
            )
            dialog.sample_dir_input.setText(str(custom))
            original_resolve = Path.resolve

            def fail_default_resolve(path: Path, *args, **kwargs):
                if path == default_dir:
                    raise RuntimeError("symlink loop")
                return original_resolve(path, *args, **kwargs)

            with mock.patch.object(
                Path, "resolve", autospec=True, side_effect=fail_default_resolve
            ):
                dialog._save()
            self.assertEqual(saved, [custom.resolve()])
            self.assertEqual(dialog.error_label.text(), "")
            dialog.close()

    def test_nul_input_shows_inline_error_without_saving(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            saved: list[Path] = []
            reset_calls: list[bool] = []
            dialog = SettingsDialog(
                current_sample_dir=Path("/tmp/a\x00b"),
                default_sample_dir=base / "default",
                fonts=self.fonts,
                on_save_sample_dir=lambda p: saved.append(p),
                on_reset_sample_dir=lambda: reset_calls.append(True),
            )
            dialog.sample_dir_input.setText("/tmp/a\x00b")
            dialog._save()
            self.assertTrue(dialog.error_label.text())
            self.assertFalse(dialog.error_label.isHidden())
            self.assertEqual(saved, [])
            self.assertEqual(reset_calls, [])
            dialog.close()

    def test_exporter_error_is_shown_inline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()

            def fail_export(_: Path) -> None:
                raise SampleExportError("export failed")

            dialog = SettingsDialog(
                current_sample_dir=base / "default",
                default_sample_dir=base / "default",
                fonts=self.fonts,
                on_save_sample_dir=fail_export,
                on_reset_sample_dir=lambda: None,
            )
            dialog.sample_dir_input.setText(str(base / "custom"))
            dialog._save()
            self.assertIn("export failed", dialog.error_label.text())
            dialog.close()

    def test_unknown_home_shows_error_without_saving(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            saved: list[Path] = []
            dialog = SettingsDialog(
                current_sample_dir=base / "default",
                default_sample_dir=base / "default",
                fonts=self.fonts,
                on_save_sample_dir=lambda p: saved.append(p),
                on_reset_sample_dir=lambda: None,
            )
            dialog.sample_dir_input.setText("~missing/clips")
            with mock.patch.object(Path, "expanduser", side_effect=RuntimeError("unknown user")):
                dialog._save()
            self.assertTrue(dialog.error_label.text())
            self.assertEqual(saved, [])
            dialog.close()

    def test_sharing_copy_limits_local_assurance_to_deng_uploads(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            dialog = SettingsDialog(
                current_sample_dir=base / "default",
                default_sample_dir=base / "default",
                fonts=self.fonts,
                on_save_sample_dir=lambda p: None,
                on_reset_sample_dir=lambda: None,
            )
            text = " ".join(label.text() for label in dialog.findChildren(QLabel))
            self.assertNotIn("strictly on this device", text)
            self.assertIn("Deng will not upload", text)
            self.assertIn("cloud-synchronized", text)
            dialog.close()


class TestControllerSettings(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_sample_dir_paths_display_invalid_default_without_validating(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            config_dir = base / "config"
            config_dir.mkdir()
            default_dir = base / "default"
            default_dir.write_text("not a directory", encoding="utf-8")
            controller = DengController()
            self.addCleanup(controller.shutdown)
            with (
                mock.patch("deng.ui.controller.user_data_dir", return_value=config_dir),
                mock.patch("deng.ui.controller.sample_data_dir", return_value=default_dir),
            ):
                self.assertEqual(controller.sample_dir_paths(), (default_dir, default_dir))

    def test_exporter_failure_does_not_persist_settings(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            config_dir = base / "config"
            default_dir = base / "default"
            custom_dir = base / "custom"
            default_dir.mkdir()
            controller = DengController()
            self.addCleanup(controller.shutdown)

            with (
                mock.patch("deng.ui.controller.user_data_dir", return_value=config_dir),
                mock.patch("deng.ui.controller.sample_data_dir", return_value=default_dir),
                mock.patch(
                    "deng.ui.controller.SampleExporter",
                    side_effect=SampleExportError("export failed"),
                ),
            ):
                with self.assertRaises(SampleExportError):
                    controller.set_sample_dir(custom_dir)
                self.assertFalse((config_dir / SETTINGS_FILE).exists())

                with self.assertRaises(SampleExportError):
                    controller.reset_sample_dir()
                self.assertFalse((config_dir / SETTINGS_FILE).exists())

    def test_folder_changes_apply_to_exports_and_survive_restart(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            config_dir = base / "config"
            default_dir = base / "default"
            custom_dir = base / "custom"
            default_dir.mkdir()
            controller = DengController()
            self.addCleanup(controller.shutdown)

            with (
                mock.patch("deng.ui.controller.user_data_dir", return_value=config_dir),
                mock.patch("deng.ui.controller.sample_data_dir", return_value=default_dir),
            ):
                controller.set_sample_dir(custom_dir)
                self.assertIsInstance(controller.exporter, SampleExporter)
                controller.exporter.save(np.zeros(16_000, dtype=np.float32), "sentence", "raw")
                self.assertTrue((custom_dir / "clips" / "0001.wav").is_file())

                restarted = DengController()
                self.addCleanup(restarted.shutdown)
                self.assertEqual(restarted.sample_dir_paths(), (custom_dir, default_dir))

                restarted.reset_sample_dir()
                self.assertIsInstance(restarted.exporter, SampleExporter)
                restarted.exporter.save(np.zeros(16_000, dtype=np.float32), "sentence", "raw")
                self.assertTrue((default_dir / "clips" / "0001.wav").is_file())

                after_reset = DengController()
                self.addCleanup(after_reset.shutdown)
                self.assertEqual(after_reset.sample_dir_paths(), (default_dir, default_dir))


if __name__ == "__main__":
    unittest.main()
