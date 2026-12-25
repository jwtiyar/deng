"""Crisp HiDPI vector icons rendered with QPainter (no QtSvg dependency)."""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap


def _draw_icon(painter: QPainter, name: str, size: float) -> None:
    s = size / 24.0
    if name == "mic":
        painter.drawRoundedRect(QRectF(9 * s, 3 * s, 6 * s, 11 * s), 3 * s, 3 * s)
        arc = QPainterPath()
        arc.moveTo(5.5 * s, 10.5 * s)
        arc.cubicTo(5.5 * s, 15.5 * s, 8.4 * s, 17.8 * s, 12 * s, 17.8 * s)
        arc.cubicTo(15.6 * s, 17.8 * s, 18.5 * s, 15.5 * s, 18.5 * s, 10.5 * s)
        painter.drawPath(arc)
        painter.drawLine(QPointF(12 * s, 17.8 * s), QPointF(12 * s, 21 * s))
        painter.drawLine(QPointF(8.5 * s, 21 * s), QPointF(15.5 * s, 21 * s))
    elif name == "stop":
        painter.drawRoundedRect(QRectF(6.5 * s, 6.5 * s, 11 * s, 11 * s), 2.5 * s, 2.5 * s)
    elif name == "play":
        tri = QPainterPath()
        tri.moveTo(7.5 * s, 5.5 * s)
        tri.lineTo(18.5 * s, 12 * s)
        tri.lineTo(7.5 * s, 18.5 * s)
        tri.closeSubpath()
        painter.drawPath(tri)
    elif name == "copy":
        painter.drawRoundedRect(QRectF(9 * s, 9 * s, 11 * s, 11 * s), 2 * s, 2 * s)
        painter.drawRoundedRect(QRectF(4.5 * s, 4.5 * s, 10.5 * s, 10.5 * s), 2 * s, 2 * s)
    elif name == "save":
        painter.drawRoundedRect(QRectF(4 * s, 4 * s, 16 * s, 16 * s), 2.5 * s, 2.5 * s)
        painter.drawRoundedRect(QRectF(8 * s, 4 * s, 8 * s, 5.5 * s), 1 * s, 1 * s)
        painter.drawRoundedRect(QRectF(7.5 * s, 13 * s, 9 * s, 7 * s), 1 * s, 1 * s)
    elif name == "trash":
        painter.drawLine(QPointF(4.5 * s, 7 * s), QPointF(19.5 * s, 7 * s))
        painter.drawLine(QPointF(9 * s, 7 * s), QPointF(9 * s, 4.5 * s))
        painter.drawLine(QPointF(9 * s, 4.5 * s), QPointF(15 * s, 4.5 * s))
        painter.drawLine(QPointF(15 * s, 4.5 * s), QPointF(15 * s, 7 * s))
        body = QPainterPath()
        body.moveTo(6.5 * s, 7 * s)
        body.lineTo(7.5 * s, 19.5 * s)
        body.lineTo(16.5 * s, 19.5 * s)
        body.lineTo(17.5 * s, 7 * s)
        painter.drawPath(body)
        painter.drawLine(QPointF(10.2 * s, 11 * s), QPointF(10.5 * s, 16 * s))
        painter.drawLine(QPointF(13.8 * s, 11 * s), QPointF(13.5 * s, 16 * s))
    elif name == "command":
        painter.drawRoundedRect(QRectF(9 * s, 9 * s, 6 * s, 6 * s), 0.5 * s, 0.5 * s)
        for cx, cy in ((6.5, 6.5), (17.5, 6.5), (6.5, 17.5), (17.5, 17.5)):
            painter.drawEllipse(QPointF(cx * s, cy * s), 2.5 * s, 2.5 * s)
    elif name == "shield":
        shield = QPainterPath()
        shield.moveTo(12 * s, 3.2 * s)
        shield.lineTo(19 * s, 6.2 * s)
        shield.lineTo(19 * s, 11.8 * s)
        shield.cubicTo(19 * s, 16.5 * s, 15.8 * s, 19.4 * s, 12 * s, 21 * s)
        shield.cubicTo(8.2 * s, 19.4 * s, 5 * s, 16.5 * s, 5 * s, 11.8 * s)
        shield.lineTo(5 * s, 6.2 * s)
        shield.closeSubpath()
        painter.drawPath(shield)
        check = QPainterPath()
        check.moveTo(9 * s, 12 * s)
        check.lineTo(11.1 * s, 14.1 * s)
        check.lineTo(15.2 * s, 9.8 * s)
        painter.drawPath(check)
    elif name == "wave":
        heights = (5, 10, 16, 12, 18, 9, 5)
        for i, h in enumerate(heights):
            x = (4.2 + i * 2.6) * s
            painter.drawLine(QPointF(x, (12 - h / 2.0) * s), QPointF(x, (12 + h / 2.0) * s))
    elif name == "alert":
        painter.drawEllipse(QPointF(12 * s, 12 * s), 9 * s, 9 * s)
        painter.drawLine(QPointF(12 * s, 7.5 * s), QPointF(12 * s, 13 * s))
        painter.drawPoint(QPointF(12 * s, 16.5 * s))
    elif name == "win_min":
        painter.drawLine(QPointF(6.5 * s, 12.0 * s), QPointF(17.5 * s, 12.0 * s))
    elif name == "win_max":
        painter.drawRoundedRect(QRectF(6.5 * s, 6.5 * s, 11.0 * s, 11.0 * s), 1.5 * s, 1.5 * s)
    elif name == "win_restore":
        painter.drawRoundedRect(QRectF(5.5 * s, 8.5 * s, 9.5 * s, 9.5 * s), 1.2 * s, 1.2 * s)
        back = QPainterPath()
        back.moveTo(8.5 * s, 8.5 * s)
        back.lineTo(8.5 * s, 6.0 * s)
        back.lineTo(18.0 * s, 6.0 * s)
        back.lineTo(18.0 * s, 15.5 * s)
        back.lineTo(15.0 * s, 15.5 * s)
        painter.drawPath(back)
    elif name == "win_close":
        painter.drawLine(QPointF(7.0 * s, 7.0 * s), QPointF(17.0 * s, 17.0 * s))
        painter.drawLine(QPointF(17.0 * s, 7.0 * s), QPointF(7.0 * s, 17.0 * s))


def make_pixmap(name: str, color: str, size: int = 18, stroke: float = 1.7) -> QPixmap:
    """Render a crisp 2x HiDPI pixmap for the requested vector icon."""
    dpr = 2
    px = QPixmap(size * dpr, size * dpr)
    px.setDevicePixelRatio(dpr)
    px.fill(Qt.GlobalColor.transparent)

    painter = QPainter(px)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    pen = QPen(QColor(color))
    pen.setWidthF(stroke * (size / 18.0))
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    painter.setPen(pen)
    painter.setBrush(Qt.BrushStyle.NoBrush)
    _draw_icon(painter, name, float(size))
    painter.end()
    return px


def make_icon(name: str, color: str, size: int = 18, stroke: float = 1.7) -> QIcon:
    return QIcon(make_pixmap(name, color, size=size, stroke=stroke))
