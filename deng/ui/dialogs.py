"""Modal native Qt 6 dialogs: Command Palette and Clear confirmation."""

from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtCore import QRect, QSize, Qt
from PySide6.QtGui import QColor, QFont, QKeyEvent, QPainter, QPen
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QStyle,
    QStyledItemDelegate,
    QVBoxLayout,
    QWidget,
)

from .theme import BORDER, FG, MUTED, POPOVER, FontFamilies


@dataclass(frozen=True)
class CommandEntry:
    action_id: str
    group: str
    label: str
    shortcut: str
    enabled: bool


_ROLE_ACTION = Qt.ItemDataRole.UserRole
_ROLE_SHORTCUT = Qt.ItemDataRole.UserRole + 1
_ROLE_ENABLED = Qt.ItemDataRole.UserRole + 2
_ROLE_IS_HEADER = Qt.ItemDataRole.UserRole + 3


class _CommandRowDelegate(QStyledItemDelegate):
    """Custom delegate so rows render identically across all OSes and QSS themes."""

    def __init__(self, fonts: FontFamilies, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._fonts = fonts

    def sizeHint(self, option, index) -> QSize:  # noqa: N802
        del option
        if index.data(_ROLE_IS_HEADER):
            return QSize(0, 28)
        return QSize(0, 42)

    def paint(self, painter: QPainter, option, index) -> None:  # noqa: N802
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect: QRect = option.rect

        if index.data(_ROLE_IS_HEADER):
            hfont = QFont(self._fonts.mono)
            hfont.setPixelSize(9)
            painter.setFont(hfont)
            painter.setPen(QColor(MUTED))
            painter.drawText(
                rect.adjusted(10, 8, -10, 0),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                str(index.data(Qt.ItemDataRole.DisplayRole) or ""),
            )
            painter.restore()
            return

        enabled = bool(index.data(_ROLE_ENABLED))
        selected = bool(option.state & QStyle.StateFlag.State_Selected)
        hovered = bool(option.state & QStyle.StateFlag.State_MouseOver)

        row_rect = rect.adjusted(2, 2, -2, -2)
        if enabled and (selected or hovered):
            painter.setBrush(QColor(POPOVER))
            painter.setPen(QPen(QColor(BORDER), 1.0))
            painter.drawRoundedRect(row_rect, 8, 8)

        label_font = QFont(self._fonts.sans)
        label_font.setPixelSize(12)
        painter.setFont(label_font)
        painter.setPen(QColor(FG if enabled else "#6e675a"))
        painter.drawText(
            row_rect.adjusted(12, 0, -140, 0),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            str(index.data(Qt.ItemDataRole.DisplayRole) or ""),
        )

        shortcut = str(index.data(_ROLE_SHORTCUT) or "")
        if shortcut:
            key_font = QFont(self._fonts.mono)
            key_font.setPixelSize(9)
            painter.setFont(key_font)
            painter.setPen(QColor(MUTED if enabled else "#555046"))
            painter.drawText(
                row_rect.adjusted(140, 0, -12, 0),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                shortcut,
            )

        painter.restore()


class CommandPaletteDialog(QDialog):
    """Searchable keyboard-first command palette (Ctrl+K)."""

    def __init__(
        self,
        commands: list[CommandEntry],
        fonts: FontFamilies,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._commands = commands
        self._fonts = fonts
        self.selected_action: str | None = None

        self.setObjectName("modalDialog")
        self.setWindowTitle("Command palette")
        self.setModal(True)
        self.setFixedWidth(520)

        root = QVBoxLayout(self)
        root.setContentsMargins(18, 18, 18, 18)
        root.setSpacing(12)

        title = QLabel("Command palette")
        title.setObjectName("dialogTitle")
        root.addWidget(title)

        self.search = QLineEdit()
        self.search.setObjectName("commandSearch")
        self.search.setPlaceholderText("Type a command…")
        self.search.textChanged.connect(self._populate)
        self.search.installEventFilter(self)
        root.addWidget(self.search)

        self.list_widget = QListWidget()
        self.list_widget.setObjectName("commandList")
        self.list_widget.setItemDelegate(_CommandRowDelegate(fonts, self.list_widget))
        self.list_widget.setMouseTracking(True)
        self.list_widget.setMinimumHeight(316)
        self.list_widget.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.list_widget.itemActivated.connect(self._activate_item)
        self.list_widget.itemClicked.connect(self._activate_item)
        root.addWidget(self.list_widget)

        self.empty_label = QLabel("No matching command.")
        self.empty_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_label.setStyleSheet(f"color: {MUTED}; padding: 24px 0; font-size: 12px;")
        self.empty_label.hide()
        root.addWidget(self.empty_label)

        self._populate("")
        self.search.setFocus()

    def _populate(self, query: str) -> None:
        needle = query.strip().lower()
        self.list_widget.clear()

        matches = [
            cmd
            for cmd in self._commands
            if not needle or needle in cmd.label.lower() or needle in cmd.group.lower()
        ]
        if not matches:
            self.list_widget.hide()
            self.empty_label.show()
            return
        self.empty_label.hide()
        self.list_widget.show()

        last_group: str | None = None
        first_selectable: int | None = None
        for cmd in matches:
            if cmd.group != last_group:
                last_group = cmd.group
                header = QListWidgetItem(cmd.group.upper())
                header.setData(_ROLE_IS_HEADER, True)
                header.setFlags(Qt.ItemFlag.NoItemFlags)
                self.list_widget.addItem(header)

            item = QListWidgetItem(cmd.label)
            item.setData(_ROLE_ACTION, cmd.action_id)
            item.setData(_ROLE_SHORTCUT, cmd.shortcut)
            item.setData(_ROLE_ENABLED, cmd.enabled)
            item.setData(_ROLE_IS_HEADER, False)

            if cmd.enabled:
                item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
                if first_selectable is None:
                    first_selectable = self.list_widget.count()
            else:
                item.setFlags(Qt.ItemFlag.NoItemFlags)

            self.list_widget.addItem(item)

        if first_selectable is not None:
            self.list_widget.setCurrentRow(first_selectable)

    def _move_selection(self, step: int) -> None:
        count = self.list_widget.count()
        if count == 0:
            return
        start = self.list_widget.currentRow()
        idx = start
        for _ in range(count):
            idx = (idx + step) % count
            item = self.list_widget.item(idx)
            if item is not None and (item.flags() & Qt.ItemFlag.ItemIsSelectable):
                self.list_widget.setCurrentRow(idx)
                return

    def eventFilter(self, watched, event) -> bool:  # noqa: N802
        if (
            watched is self.search
            and isinstance(event, QKeyEvent)
            and event.type() == event.Type.KeyPress
        ):
            if event.key() == Qt.Key.Key_Down:
                self._move_selection(1)
                return True
            if event.key() == Qt.Key.Key_Up:
                self._move_selection(-1)
                return True
            if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                current = self.list_widget.currentItem()
                if current is not None:
                    self._activate_item(current)
                return True
        return super().eventFilter(watched, event)

    def _activate_item(self, item: QListWidgetItem) -> None:
        if not (item.flags() & Qt.ItemFlag.ItemIsSelectable):
            return
        action_id = item.data(_ROLE_ACTION)
        if isinstance(action_id, str):
            self.selected_action = action_id
            self.accept()


class ClearConfirmDialog(QDialog):
    """Confirmation dialog for clearing the current take (defaults to Cancel)."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("modalDialog")
        self.setWindowTitle("Clear transcript")
        self.setModal(True)
        self.setFixedWidth(440)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 22, 22, 20)
        layout.setSpacing(12)

        title = QLabel("Clear this transcript?")
        title.setObjectName("dialogTitle")
        layout.addWidget(title)

        body = QLabel(
            "This clears the raw prediction and your edits from the current take. "
            "It does not delete any file."
        )
        body.setObjectName("dialogBody")
        body.setWordWrap(True)
        body.setFixedWidth(396)
        body.setMinimumHeight(44)
        layout.addWidget(body)

        buttons = QHBoxLayout()
        buttons.setSpacing(8)
        buttons.addStretch(1)

        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setObjectName("dialogCancel")
        self.cancel_button.setDefault(True)
        self.cancel_button.setAutoDefault(True)
        self.cancel_button.clicked.connect(self.reject)
        buttons.addWidget(self.cancel_button)

        self.confirm_button = QPushButton("Clear transcript")
        self.confirm_button.setObjectName("dialogDanger")
        self.confirm_button.setAutoDefault(False)
        self.confirm_button.clicked.connect(self.accept)
        buttons.addWidget(self.confirm_button)

        layout.addSpacing(8)
        layout.addLayout(buttons)
        self.cancel_button.setFocus()
