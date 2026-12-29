"""Native Qt 6 Settings dialog for sample clip storage and future upload opt-in."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ..samples import SampleExportError
from ..settings import SettingsError, canonical_sample_dir, validate_sample_dir
from .theme import FontFamilies
from .widgets import ToggleSwitch


class SettingsDialog(QDialog):
    """Configure sample export folder and preview future opt-in sharing."""

    def __init__(
        self,
        *,
        current_sample_dir: Path,
        default_sample_dir: Path,
        fonts: FontFamilies,
        on_save_sample_dir,
        on_reset_sample_dir,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("modalDialog")
        self.setWindowTitle("Settings")
        self.setMinimumWidth(540)
        self._fonts = fonts
        self._default_sample_dir = Path(default_sample_dir)
        self._on_save_sample_dir = on_save_sample_dir
        self._on_reset_sample_dir = on_reset_sample_dir

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(14)

        title = QLabel("Settings")
        title.setObjectName("dialogTitle")
        layout.addWidget(title)

        # --- Sample clips folder ---
        folder_label = QLabel("Sample clips folder")
        folder_label.setObjectName("hotwordsTitle")
        layout.addWidget(folder_label)

        folder_hint = QLabel(
            "Where Save Sample writes WAV clips, raw predictions, and corrected transcripts. "
            "Models stay in Deng's app data directory."
        )
        folder_hint.setObjectName("dialogBody")
        folder_hint.setWordWrap(True)
        layout.addWidget(folder_hint)

        path_row = QHBoxLayout()
        path_row.setSpacing(8)
        self.sample_dir_input = QLineEdit(str(current_sample_dir))
        self.sample_dir_input.setObjectName("commandInput")
        self.sample_dir_input.setPlaceholderText(str(self._default_sample_dir))
        path_row.addWidget(self.sample_dir_input, 1)

        self.browse_button = QPushButton("Browse…")
        self.browse_button.setObjectName("dialogCancel")
        self.browse_button.clicked.connect(self._browse_folder)
        path_row.addWidget(self.browse_button)
        layout.addLayout(path_row)

        reset_row = QHBoxLayout()
        reset_row.setSpacing(8)
        self.default_hint = QLabel(f"Default: {self._default_sample_dir}")
        self.default_hint.setObjectName("hotwordsHint")
        self.default_hint.setWordWrap(True)
        reset_row.addWidget(self.default_hint, 1)

        self.reset_button = QPushButton("Reset to default")
        self.reset_button.setObjectName("dialogCancel")
        self.reset_button.clicked.connect(self._reset_folder)
        reset_row.addWidget(self.reset_button)
        layout.addLayout(reset_row)

        # --- Future upload opt-in ---
        share_card = QFrame()
        share_card.setObjectName("slugBar")
        share_layout = QVBoxLayout(share_card)
        share_layout.setContentsMargins(12, 12, 12, 12)
        share_layout.setSpacing(6)

        share_top = QHBoxLayout()
        share_top.setSpacing(10)
        share_title = QLabel("Share saved samples for fine-tuning")
        share_title.setObjectName("hotwordsTitle")
        share_top.addWidget(share_title, 1)

        coming_badge = QLabel("COMING SOON")
        coming_badge.setObjectName("edition")
        share_top.addWidget(coming_badge)

        self.share_switch = ToggleSwitch()
        self.share_switch.setAccessibleName("Share saved samples for fine-tuning (coming soon)")
        self.share_switch.setChecked(False)
        self.share_switch.setEnabled(False)
        share_top.addWidget(self.share_switch, 0, Qt.AlignmentFlag.AlignVCenter)
        share_layout.addLayout(share_top)

        share_body = QLabel(
            "Uploads are not active yet. When this option launches in a future update, "
            "it stays off by default. If you turn it on, saved clips (WAV, raw prediction, "
            "and your correction) will be uploaded to the Deng server to improve Sorani Kurdish "
            "transcription. Deng will not upload saved samples while this option is off. "
            "Files in network or cloud-synchronized folders may still leave this device."
        )
        share_body.setObjectName("dialogBody")
        share_body.setWordWrap(True)
        share_layout.addWidget(share_body)
        layout.addWidget(share_card)

        # --- Inline error / status ---
        self.error_label = QLabel("")
        self.error_label.setObjectName("errorText")
        self.error_label.setWordWrap(True)
        self.error_label.hide()
        layout.addWidget(self.error_label)

        # --- Actions ---
        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        btn_row.addStretch(1)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setObjectName("dialogCancel")
        self.cancel_button.clicked.connect(self.reject)
        btn_row.addWidget(self.cancel_button)

        self.save_button = QPushButton("Save")
        self.save_button.setObjectName("dialogConfirm")
        self.save_button.clicked.connect(self._save)
        btn_row.addWidget(self.save_button)
        layout.addLayout(btn_row)

    def _browse_folder(self) -> None:
        start = self.sample_dir_input.text().strip() or str(self._default_sample_dir)
        chosen = QFileDialog.getExistingDirectory(self, "Choose sample clips folder", start)
        if chosen:
            self.sample_dir_input.setText(chosen)
            self.error_label.hide()

    def _reset_folder(self) -> None:
        self.sample_dir_input.setText(str(self._default_sample_dir))
        self.error_label.hide()

    def _is_default_folder(self, validated: Path) -> bool:
        try:
            return validated == canonical_sample_dir(self._default_sample_dir)
        except (SettingsError, OSError, RuntimeError):
            return False

    def _save(self) -> None:
        raw = self.sample_dir_input.text().strip()
        try:
            validated = validate_sample_dir(raw)
            if self._is_default_folder(validated):
                self._on_reset_sample_dir()
            else:
                self._on_save_sample_dir(validated)
        except (SettingsError, SampleExportError) as exc:
            self.error_label.setText(str(exc))
            self.error_label.show()
            return
        except OSError as exc:
            self.error_label.setText(f"Could not save settings: {exc}")
            self.error_label.show()
            return
        self.accept()
