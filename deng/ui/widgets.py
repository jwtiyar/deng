"""Custom-painted native Qt 6 widgets for Deng's studio interface."""

from __future__ import annotations

import math
from pathlib import Path

from PySide6.QtCore import QPoint, QPointF, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QLinearGradient, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import QAbstractButton, QHBoxLayout, QLabel, QSizePolicy, QWidget

from ..diff import format_clock
from ..provision import resource_dir
from .icons import make_pixmap
from .theme import (
    ACCENT,
    ACCENT_HOVER,
    ACCENT_PRESSED,
    BG,
    BORDER,
    DESTRUCTIVE,
    FG,
    MUTED,
    POPOVER,
    POPOVER_HOVER,
    PRIMARY,
    PRIMARY_HOVER,
    PRIMARY_PRESSED,
    PROGRESS_TRACK,
    SUCCESS,
    SWITCH_BORDER,
    TAPE_FG,
    FontFamilies,
)

_TAPE_BARS = [14 + ((i * 37) % 82) for i in range(64)]

_STATE_LABELS = {
    "loading": "LOADING MODEL",
    "idle": "IDLE / READY",
    "recording": "RECORDING / LIVE",
    "transcribing": "TRANSCRIBING / CPU",
    "review": "REVIEW / RAW + CORRECTION",
    "error": "ERROR / CHECK NOTICE",
}


class StatusLamp(QWidget):
    """Painted circular status indicator with soft halo and recording pulse."""

    def __init__(self, diameter: int = 9, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._diameter = diameter
        self._state = "loading"
        self._phase = 0.0
        box = diameter + 10
        self.setFixedSize(box, box)

        self._timer = QTimer(self)
        self._timer.setInterval(45)
        self._timer.timeout.connect(self._tick)

    def set_state(self, state: str) -> None:
        if state == self._state:
            return
        self._state = state
        if state == "recording":
            self._phase = 0.0
            self._timer.start()
        else:
            self._timer.stop()
            self._phase = 0.0
        self.update()

    def _tick(self) -> None:
        self._phase = (self._phase + 0.22) % (math.pi * 2)
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        del event
        color_hex = {
            "recording": PRIMARY,
            "transcribing": ACCENT,
            "loading": ACCENT,
            "review": SUCCESS,
            "error": DESTRUCTIVE,
        }.get(self._state, MUTED)

        alpha = 1.0
        if self._state == "recording":
            alpha = 0.48 + 0.52 * (0.5 + 0.5 * math.cos(self._phase))

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setPen(Qt.PenStyle.NoPen)

        center = QPointF(self.width() / 2.0, self.height() / 2.0)
        halo = QColor(color_hex)
        halo.setAlphaF(0.14 * alpha)
        painter.setBrush(halo)
        painter.drawEllipse(center, self._diameter / 2.0 + 4.0, self._diameter / 2.0 + 4.0)

        dot = QColor(color_hex)
        dot.setAlphaF(alpha)
        painter.setBrush(dot)
        painter.drawEllipse(center, self._diameter / 2.0, self._diameter / 2.0)
        painter.end()


class TapeWidget(QWidget):
    """Studio waveform deck with glowing playhead, LTR counter, and busy sweep."""

    def __init__(self, fonts: FontFamilies, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._fonts = fonts
        self._state = "idle"
        self._level = 0.0
        self._time_s = 0.0
        self._heights = [float(h) for h in _TAPE_BARS]
        self._phase = 0.0
        self.setMinimumHeight(130)
        self.setMaximumHeight(160)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setLayoutDirection(Qt.LayoutDirection.LeftToRight)

        self._timer = QTimer(self)
        self._timer.setInterval(40)
        self._timer.timeout.connect(self._tick)

    def set_status(self, state: str, elapsed_s: float, level: float) -> None:
        self._state = state
        self._time_s = max(0.0, float(elapsed_s))
        self._level = min(1.0, max(0.0, float(level)))
        if state in ("recording", "transcribing", "loading"):
            if not self._timer.isActive():
                self._timer.start()
        else:
            self._timer.stop()
            self._heights = [float(h) for h in _TAPE_BARS]
        self.update()

    def _tick(self) -> None:
        self._phase += 0.14
        for idx, base in enumerate(_TAPE_BARS):
            if self._state == "recording":
                ripple = 0.85 + 0.15 * math.sin(self._phase * 1.4 + idx * 0.45)
                target = max(8.0, min(100.0, base * (0.45 + self._level) * ripple))
            else:
                target = 18.0 + ((idx * 13) % 42) + 8.0 * math.sin(self._phase + idx * 0.28)
            self._heights[idx] += (target - self._heights[idx]) * 0.35
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        del event
        w = float(self.width())
        h = float(self.height())
        busy = self._state in ("loading", "transcribing")

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        # Outer dark deck
        deck_rect = QRectF(0.5, 0.5, w - 1.0, h - 1.0)
        deck_path = QPainterPath()
        deck_path.addRoundedRect(deck_rect, 12.0, 12.0)
        painter.fillPath(deck_path, QColor(BG))
        painter.setPen(QPen(QColor("#000000"), 1.0))
        painter.drawPath(deck_path)

        # Waveform bars
        pad_x = 18.0
        wave_top = 12.0
        wave_height = max(54.0, min(88.0, h - 54.0))
        wave_width = max(10.0, w - pad_x * 2)
        count = len(_TAPE_BARS)
        gap = 4.0 if wave_width > 520 else 2.5
        bar_w = max(2.0, min(11.0, (wave_width - gap * (count - 1)) / count))
        total_w = count * bar_w + (count - 1) * gap
        start_x = (w - total_w) / 2.0
        mid_y = wave_top + wave_height / 2.0

        painter.setPen(Qt.PenStyle.NoPen)
        neutral = QColor(TAPE_FG)
        neutral.setAlphaF(0.72)
        primary = QColor(PRIMARY)

        for idx, pct in enumerate(self._heights):
            bh = max(4.0, wave_height * (pct / 100.0))
            bx = start_x + idx * (bar_w + gap)
            by = mid_y - bh / 2.0
            painter.setBrush(primary if idx % 5 == 0 else neutral)
            painter.drawRoundedRect(QRectF(bx, by, bar_w, bh), 2.0, 2.0)

        # Playhead line at 61%
        playhead_x = w * 0.61
        ph_alpha = 0.78
        if self._state == "recording":
            ph_alpha = 0.35 + 0.65 * (0.5 + 0.5 * math.cos(self._phase * 1.1))
        glow = QColor(PRIMARY)
        glow.setAlphaF(0.24 * ph_alpha)
        painter.setBrush(glow)
        painter.drawRect(QRectF(playhead_x - 3.0, 12.0, 6.0, wave_height + 12.0))
        core = QColor(PRIMARY)
        core.setAlphaF(ph_alpha)
        painter.setBrush(core)
        painter.drawRect(QRectF(playhead_x - 1.0, 12.0, 2.0, wave_height + 12.0))

        # Bottom metadata row
        meta_y = wave_top + wave_height + 14.0
        meta_h = 26.0
        counter_font = QFont(self._fonts.mono)
        counter_font.setPixelSize(18)
        painter.setFont(counter_font)
        painter.setPen(QColor(TAPE_FG))
        painter.drawText(
            QRectF(pad_x, meta_y, 120.0, meta_h),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            format_clock(self._time_s),
        )

        meta_font = QFont(self._fonts.mono)
        meta_font.setPixelSize(10)
        painter.setFont(meta_font)
        painter.setPen(QColor(MUTED))
        painter.drawText(
            QRectF(pad_x, meta_y, w - pad_x * 2, meta_h),
            Qt.AlignmentFlag.AlignCenter,
            "16 kHz · mono · LTR time",
        )

        label = f"● {_STATE_LABELS.get(self._state, self._state.upper())}"
        painter.setPen(QColor(ACCENT if self._state == "review" else MUTED))
        painter.drawText(
            QRectF(w - pad_x - 240.0, meta_y, 240.0, meta_h),
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
            label,
        )

        # Indeterminate sweeping progress bar when loading/transcribing
        if busy:
            bar_y = h - 7.0
            track = QRectF(pad_x, bar_y, w - pad_x * 2, 3.0)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(PROGRESS_TRACK))
            painter.drawRoundedRect(track, 1.5, 1.5)

            sweep_frac = (math.sin(self._phase * 0.7) * 0.5 + 0.5)
            chunk_w = track.width() * 0.32
            chunk_x = track.left() + (track.width() - chunk_w) * sweep_frac
            grad = QLinearGradient(chunk_x, bar_y, chunk_x + chunk_w, bar_y)
            c0 = QColor(ACCENT)
            c0.setAlphaF(0.35)
            grad.setColorAt(0.0, c0)
            grad.setColorAt(0.5, QColor(ACCENT))
            grad.setColorAt(1.0, c0)
            painter.setBrush(grad)
            painter.drawRoundedRect(QRectF(chunk_x, bar_y, chunk_w, 3.0), 1.5, 1.5)

        painter.end()


class ToggleSwitch(QAbstractButton):
    """Compact 38x22 studio pill toggle switch."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setCheckable(True)
        self.setFixedSize(40, 24)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self._pos = 0.0
        self._timer = QTimer(self)
        self._timer.setInterval(16)
        self._timer.timeout.connect(self._animate)
        self.toggled.connect(self._start_anim)

    def _start_anim(self, checked: bool) -> None:
        del checked
        if not self._timer.isActive():
            self._timer.start()

    def _animate(self) -> None:
        target = 1.0 if self.isChecked() else 0.0
        delta = target - self._pos
        if abs(delta) < 0.05:
            self._pos = target
            self._timer.stop()
        else:
            self._pos += delta * 0.35
        self.update()

    def sizeHint(self) -> QSize:
        return QSize(40, 24)

    def paintEvent(self, event) -> None:  # noqa: N802
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        if not self.isEnabled():
            painter.setOpacity(0.42)

        track_rect = QRectF(1.0, 1.0, 38.0, 22.0)
        if self.hasFocus():
            painter.setPen(QPen(QColor(ACCENT), 1.5))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(QRectF(0.0, 0.0, 40.0, 24.0), 12.0, 12.0)

        checked = self.isChecked()
        painter.setBrush(QColor(ACCENT if checked else BORDER))
        painter.setPen(QPen(QColor(ACCENT if checked else SWITCH_BORDER), 1.0))
        painter.drawRoundedRect(track_rect, 11.0, 11.0)

        thumb_x = 4.0 + self._pos * 16.0
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(BG if checked else FG))
        painter.drawEllipse(QRectF(thumb_x, 4.0, 16.0, 16.0))
        painter.end()


class RecordButton(QAbstractButton):
    """Primary Record/Stop action button with circular icon badge and mono hint."""

    def __init__(self, fonts: FontFamilies, shortcut_text: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._fonts = fonts
        self._shortcut = shortcut_text
        self._recording = False
        self._hovered = False
        self._pressed = False
        self.setMinimumHeight(64)
        self.setMaximumHeight(74)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.setAccessibleName("Record")

    def sizeHint(self) -> QSize:
        return QSize(196, 68)

    def minimumSizeHint(self) -> QSize:
        return QSize(160, 62)

    def set_recording(self, recording: bool) -> None:
        self._recording = recording
        self.setAccessibleName("Stop" if recording else "Record")
        self.update()

    def set_shortcut_text(self, text: str) -> None:
        self._shortcut = text
        self.update()

    def enterEvent(self, event) -> None:  # noqa: N802
        self._hovered = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802
        self._hovered = False
        self.update()
        super().leaveEvent(event)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        self._pressed = True
        self.update()
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        self._pressed = False
        self.update()
        super().mouseReleaseEvent(event)

    def paintEvent(self, event) -> None:  # noqa: N802
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        if not self.isEnabled():
            painter.setOpacity(0.45)

        if self._recording:
            bg = ACCENT_PRESSED if self._pressed else (ACCENT_HOVER if self._hovered else ACCENT)
            fg = BG
            label = "Stop"
            icon_name = "stop"
        else:
            bg = PRIMARY_PRESSED if self._pressed else (PRIMARY_HOVER if self._hovered else PRIMARY)
            fg = "#ffffff"
            label = "Record"
            icon_name = "mic"

        rect = QRectF(1.0, 1.0, self.width() - 2.0, self.height() - 2.0)
        painter.setBrush(QColor(bg))
        painter.setPen(QPen(QColor(ACCENT if self.hasFocus() else bg), 2.0 if self.hasFocus() else 0.0))
        painter.drawRoundedRect(rect, 12.0, 12.0)

        badge_rect = QRectF(14.0, (self.height() - 36.0) / 2.0, 36.0, 36.0)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor(fg), 1.2))
        painter.drawEllipse(badge_rect)

        px = make_pixmap(icon_name, fg, size=18, stroke=1.8)
        painter.drawPixmap(
            QPointF(badge_rect.center().x() - 9.0, badge_rect.center().y() - 9.0),
            px,
        )

        text_x = 62.0
        title_font = QFont(self._fonts.sans)
        title_font.setPixelSize(15)
        title_font.setWeight(QFont.Weight.Bold)
        painter.setFont(title_font)
        painter.setPen(QColor(fg))
        painter.drawText(
            QRectF(text_x, self.height() / 2.0 - 20.0, self.width() - text_x - 10.0, 22.0),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            label,
        )

        sub_font = QFont(self._fonts.mono)
        sub_font.setPixelSize(9)
        painter.setFont(sub_font)
        sub_color = QColor(fg)
        sub_color.setAlphaF(0.84)
        painter.setPen(sub_color)
        painter.drawText(
            QRectF(text_x, self.height() / 2.0 + 3.0, self.width() - text_x - 10.0, 16.0),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            self._shortcut,
        )
        painter.end()


class TransportButton(QAbstractButton):
    """Secondary studio transport button (stacked tile or horizontal row)."""

    def __init__(
        self,
        icon_name: str,
        label: str,
        shortcut_text: str,
        fonts: FontFamilies,
        *,
        horizontal: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._icon_name = icon_name
        self._label = label
        self._shortcut = shortcut_text
        self._fonts = fonts
        self._horizontal = horizontal
        self._hovered = False
        self.setMinimumHeight(40 if horizontal else 54)
        self.setMaximumHeight(46 if horizontal else 62)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.setAccessibleName(label)

    def set_label(self, label: str) -> None:
        if self._label != label:
            self._label = label
            self.setAccessibleName(label)
            self.updateGeometry()
            self.update()

    def sizeHint(self) -> QSize:
        return QSize(196 if self._horizontal else 96, 40 if self._horizontal else 54)

    def minimumSizeHint(self) -> QSize:
        return QSize(120 if self._horizontal else 84, 38 if self._horizontal else 50)

    def enterEvent(self, event) -> None:  # noqa: N802
        self._hovered = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802
        self._hovered = False
        self.update()
        super().leaveEvent(event)

    def paintEvent(self, event) -> None:  # noqa: N802
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        if not self.isEnabled():
            painter.setOpacity(0.38)

        bg = POPOVER_HOVER if (self._hovered and self.isEnabled()) else POPOVER
        border = ACCENT if (self.hasFocus() or (self._hovered and self.isEnabled())) else BORDER
        rect = QRectF(0.5, 0.5, self.width() - 1.0, self.height() - 1.0)
        painter.setBrush(QColor(bg))
        painter.setPen(QPen(QColor(border), 1.0))
        painter.drawRoundedRect(rect, 10.0, 10.0)

        px = make_pixmap(self._icon_name, FG, size=15, stroke=1.7)
        label_font = QFont(self._fonts.sans)
        label_font.setPixelSize(11)
        label_font.setWeight(QFont.Weight.Medium)
        key_font = QFont(self._fonts.mono)
        key_font.setPixelSize(8)

        if self._horizontal:
            painter.drawPixmap(QPointF(12.0, (self.height() - 15.0) / 2.0), px)
            painter.setFont(label_font)
            painter.setPen(QColor(FG))
            painter.drawText(
                QRectF(34.0, 0.0, 80.0, self.height()),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                self._label,
            )
            painter.setFont(key_font)
            painter.setPen(QColor(MUTED))
            painter.drawText(
                QRectF(self.width() - 112.0, 0.0, 100.0, self.height()),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                self._shortcut,
            )
        else:
            painter.drawPixmap(QPointF(10.0, 11.0), px)
            painter.setFont(label_font)
            painter.setPen(QColor(FG))
            painter.drawText(
                QRectF(30.0, 9.0, self.width() - 38.0, 24.0),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                self._label,
            )
            painter.setFont(key_font)
            painter.setPen(QColor(MUTED))
            painter.drawText(
                QRectF(10.0, self.height() - 22.0, self.width() - 20.0, 16.0),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                self._shortcut,
            )
        painter.end()


class EqualizerMini(QWidget):
    """Tiny 5-bar red equalizer mark for the floating status pill."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedSize(26, 14)

    def paintEvent(self, event) -> None:  # noqa: N802
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(PRIMARY))
        heights = (3.0, 6.0, 10.0, 5.0, 12.0)
        for idx, bh in enumerate(heights):
            x = idx * 5.0 + 1.0
            painter.drawRoundedRect(QRectF(x, self.height() - bh - 1.0, 3.0, bh), 1.0, 1.0)
        painter.end()


class _WindowControlButton(QAbstractButton):
    """Frameless window caption button (Minimize, Maximize/Restore, Close)."""

    def __init__(
        self,
        icon_name: str,
        label: str,
        *,
        danger: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._icon_name = icon_name
        self._danger = danger
        self._hovered = False
        self._pressed = False
        self.setFixedSize(34, 26)
        self.setCursor(Qt.CursorShape.ArrowCursor)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setAccessibleName(label)
        self.setToolTip(label)

    def set_icon_name(self, icon_name: str, label: str) -> None:
        self._icon_name = icon_name
        self.setAccessibleName(label)
        self.setToolTip(label)
        self.update()

    def sizeHint(self) -> QSize:
        return QSize(34, 26)

    def enterEvent(self, event) -> None:  # noqa: N802
        self._hovered = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802
        self._hovered = False
        self._pressed = False
        self.update()
        super().leaveEvent(event)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        self._pressed = True
        self.update()
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        self._pressed = False
        self.update()
        super().mouseReleaseEvent(event)

    def paintEvent(self, event) -> None:  # noqa: N802
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        if self._danger and self._pressed:
            bg, fg = PRIMARY_PRESSED, "#ffffff"
        elif self._danger and self._hovered:
            bg, fg = PRIMARY, "#ffffff"
        elif self._pressed:
            bg, fg = POPOVER_HOVER, FG
        elif self._hovered:
            bg, fg = POPOVER, FG
        else:
            bg, fg = None, MUTED

        if bg is not None:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(bg))
            painter.drawRoundedRect(QRectF(0.0, 0.0, self.width(), self.height()), 6.0, 6.0)

        px = make_pixmap(self._icon_name, fg, size=14, stroke=1.6)
        painter.drawPixmap(
            QPointF((self.width() - 14.0) / 2.0, (self.height() - 14.0) / 2.0),
            px,
        )
        painter.end()


class TitleBar(QWidget):
    """Integrated dark studio titlebar with drag handle and window controls."""

    minimize_requested = Signal()
    toggle_maximize_requested = Signal()
    close_requested = Signal()

    def __init__(self, fonts: FontFamilies, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._drag_offset: QPoint | None = None
        self.setFixedHeight(32)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(4, 2, 0, 2)
        layout.setSpacing(6)

        icon_path = resource_dir() / "desktop" / "deng.png"
        if not icon_path.is_file():
            icon_path = Path(__file__).resolve().parents[2] / "desktop" / "deng.png"
        if icon_path.is_file():
            icon_lbl = QLabel()
            px = QPixmap(str(icon_path))
            if not px.isNull():
                icon_lbl.setPixmap(
                    px.scaled(
                        16,
                        16,
                        Qt.AspectRatioMode.KeepAspectRatio,
                        Qt.TransformationMode.SmoothTransformation,
                    )
                )
                layout.addWidget(icon_lbl)

        title = QLabel("deng")
        tfont = QFont(fonts.mono)
        tfont.setPixelSize(11)
        title.setFont(tfont)
        title.setStyleSheet(f"color: {MUTED}; background: transparent;")
        layout.addWidget(title)

        layout.addStretch(1)

        controls = QHBoxLayout()
        controls.setContentsMargins(0, 0, 0, 0)
        controls.setSpacing(4)

        self.min_button = _WindowControlButton("win_min", "Minimize", parent=self)
        self.max_button = _WindowControlButton("win_max", "Maximize", parent=self)
        self.close_button = _WindowControlButton(
            "win_close", "Close", danger=True, parent=self
        )

        self.min_button.clicked.connect(self.minimize_requested.emit)
        self.max_button.clicked.connect(self.toggle_maximize_requested.emit)
        self.close_button.clicked.connect(self.close_requested.emit)

        controls.addWidget(self.min_button)
        controls.addWidget(self.max_button)
        controls.addWidget(self.close_button)
        layout.addLayout(controls)

    def set_maximized(self, maximized: bool) -> None:
        if maximized:
            self.max_button.set_icon_name("win_restore", "Restore")
        else:
            self.max_button.set_icon_name("win_max", "Maximize")

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            win = self.window()
            handle = win.windowHandle()
            if handle is not None and handle.startSystemMove():
                self._drag_offset = None
                event.accept()
                return
            self._drag_offset = event.globalPosition().toPoint() - win.frameGeometry().topLeft()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self._drag_offset is not None and (event.buttons() & Qt.MouseButton.LeftButton):
            self.window().move(event.globalPosition().toPoint() - self._drag_offset)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        self._drag_offset = None
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self.toggle_maximize_requested.emit()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)
