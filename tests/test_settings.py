"""Tests for Deng settings persistence, validation, and SettingsDialog."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from deng.settings import (
    SETTINGS_FILE,
    AppSettings,
    SettingsError,
    effective_sample_dir,
    load_settings,
    save_settings,
    validate_sample_dir,
)
from deng.ui.settings_dialog import SettingsDialog
from deng.ui.theme import load_fonts


class TestSettings(unittest.TestCase):
    def test_defaults_when_missing_or_corrupt(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp)
            self.assertEqual(load_settings(cfg), AppSettings())
            (cfg / SETTINGS_FILE).write_text("{not json", encoding="utf-8")
            self.assertEqual(load_settings(cfg), AppSettings())
            (cfg / SETTINGS_FILE).write_text('["not a dict"]', encoding="utf-8")
            self.assertEqual(load_settings(cfg), AppSettings())

    def test_save_and_load_forces_share_opt_in_false(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp)
            save_settings(cfg, AppSettings(sample_dir="/tmp/deng-samples", share_samples_opt_in=True))
            loaded = load_settings(cfg)
            self.assertEqual(loaded.sample_dir, "/tmp/deng-samples")
            self.assertFalse(loaded.share_samples_opt_in)

    def test_validate_sample_dir_rejects_empty_and_symlink(self) -> None:
        with self.assertRaises(SettingsError):
            validate_sample_dir("   ")
        with tempfile.TemporaryDirectory() as tmp:
            real_dir = Path(tmp) / "real"
            real_dir.mkdir()
            link = Path(tmp) / "link"
            link.symlink_to(real_dir)
            with self.assertRaises(SettingsError):
                validate_sample_dir(link)
            self.assertEqual(validate_sample_dir(real_dir), real_dir.resolve())

    def test_effective_sample_dir_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            default_dir = base / "default"
            custom_dir = base / "custom"
            self.assertEqual(effective_sample_dir(AppSettings(), default_dir), default_dir)
            resolved = effective_sample_dir(AppSettings(sample_dir=str(custom_dir)), default_dir)
            self.assertEqual(resolved, custom_dir)
            self.assertTrue(custom_dir.is_dir())


class TestSettingsDialog(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])
        cls.fonts = load_fonts()

    def test_upload_toggle_is_visible_disabled_and_off(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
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

            dialog.reset_button.click()
            self.assertEqual(dialog.sample_dir_input.text(), str(default_dir))
            dialog._save()
            self.assertEqual(reset_calls, [True])


if __name__ == "__main__":
    unittest.main()
