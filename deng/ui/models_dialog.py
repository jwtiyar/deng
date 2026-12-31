"""Native Qt 6 Model Manager dialog for importing and switching CT2 and GGUF models."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ..model_store import ModelEntry, format_size
from .theme import FontFamilies

_ROLE_ENTRY = Qt.ItemDataRole.UserRole


class ModelsDialog(QDialog):
    """Manage local CTranslate2 folders/ZIPs and transcribe.cpp GGUF models."""

    def __init__(
        self,
        *,
        entries: list[ModelEntry],
        active_path: Path | None,
        fonts: FontFamilies,
        on_import_ct2_dir,
        on_import_ct2_zip,
        on_import_gguf,
        on_use,
        on_delete,
        on_refresh,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("modalDialog")
        self.setWindowTitle("Models")
        self.setMinimumSize(620, 440)
        self._fonts = fonts
        self._active_path = active_path.resolve() if active_path is not None else None
        self._on_import_ct2_dir = on_import_ct2_dir
        self._on_import_ct2_zip = on_import_ct2_zip
        self._on_import_gguf = on_import_gguf
        self._on_use = on_use
        self._on_delete = on_delete
        self._on_refresh = on_refresh

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(12)

        title = QLabel("Models")
        title.setObjectName("dialogTitle")
        layout.addWidget(title)

        hint = QLabel(
            "Import CTranslate2 folders/ZIPs (config.json, model.bin, vocabulary.json) "
            "or transcribe.cpp GGUF (.gguf) files. Legacy whisper.cpp .bin files are not supported."
        )
        hint.setObjectName("dialogBody")
        hint.setWordWrap(True)
        layout.addWidget(hint)

        self.model_list = QListWidget()
        self.model_list.setObjectName("commandList")
        self.model_list.currentItemChanged.connect(self._sync_buttons)
        self.model_list.itemDoubleClicked.connect(lambda _item: self._use_selected())
        layout.addWidget(self.model_list, 1)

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

    def set_entries(self, entries: list[ModelEntry], active_path: Path | None) -> None:
        self._active_path = active_path.resolve() if active_path is not None else None
        self.model_list.clear()
        selected_row = 0
        for idx, entry in enumerate(entries):
            is_active = self._active_path is not None and entry.path.resolve() == self._active_path
            badge = {"gguf": "GGUF", "tinyasr": "TINYASR"}.get(entry.format, "CT2")
            source = "imported" if entry.managed else "workspace"
            active_tag = "  ·  ACTIVE" if is_active else ""
            text = f"{entry.name}   [{badge} · {format_size(entry.size_bytes)} · {source}]{active_tag}"
            item = QListWidgetItem(text)
            item.setData(_ROLE_ENTRY, entry)
            self.model_list.addItem(item)
            if is_active:
                selected_row = idx
        if entries:
            self.model_list.setCurrentRow(selected_row)
        self._sync_buttons()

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
        self.btn_use.setEnabled(not is_active)
        self.btn_delete.setEnabled(entry.managed and not is_active)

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
            "Delete imported model",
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
