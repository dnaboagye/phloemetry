"""Programmatically painted tool icons.

A single, consistent icon family drawn with QPainter (no emoji, no external
assets) so the tool rail renders crisply at any DPI and adapts to the theme via a
stroke colour. Each glyph is a small vector drawing on a transparent pixmap.
"""

from __future__ import annotations

import math

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QIcon, QPainter, QPen, QPixmap, QPolygonF

_S = 26  # icon canvas size (px)


def _canvas(color: QColor):
    pm = QPixmap(_S, _S)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing, True)
    pen = QPen(color, 1.8)
    pen.setCapStyle(Qt.RoundCap)
    pen.setJoinStyle(Qt.RoundJoin)
    p.setPen(pen)
    return pm, p


def _hand(p):
    # Stylized open hand / pan glyph: palm + four fingers.
    p.drawRoundedRect(QRectF(8, 12, 10, 9), 3, 3)
    for i, x in enumerate((9.5, 12.3, 15.1)):
        p.drawLine(QPointF(x, 12), QPointF(x, 6 + i % 2))
    p.drawLine(QPointF(17.5, 12), QPointF(19.5, 9))  # thumb


def _zoom(p):
    p.drawEllipse(QRectF(6, 6, 11, 11))
    p.drawLine(QPointF(15.5, 15.5), QPointF(21, 21))
    p.drawLine(QPointF(9, 11.5), QPointF(14, 11.5))
    p.drawLine(QPointF(11.5, 9), QPointF(11.5, 14))


def _scalebar(p):
    p.drawLine(QPointF(5, 13), QPointF(21, 13))
    for x in (5, 21):
        p.drawLine(QPointF(x, 9), QPointF(x, 17))
    for x in (10, 13, 16):
        p.drawLine(QPointF(x, 11), QPointF(x, 15))


def _delete(p):
    p.drawEllipse(QRectF(6, 6, 14, 14))
    p.drawLine(QPointF(10, 10), QPointF(16, 16))
    p.drawLine(QPointF(16, 10), QPointF(10, 16))


def _exclude(p):
    p.drawEllipse(QRectF(6, 6, 14, 14))
    p.drawLine(QPointF(9, 17), QPointF(17, 9))


def _polygon(p):
    pts = [(13, 5), (21, 11), (18, 20), (8, 20), (5, 11)]
    p.drawPolygon(QPolygonF([QPointF(x, y) for x, y in pts]))


def _ellipse(p):
    p.drawEllipse(QRectF(5, 8, 16, 11))


def _brush(p):
    # Paintbrush: handle + ferrule + tip.
    p.drawLine(QPointF(20, 6), QPointF(12, 14))
    tip = QPolygonF([QPointF(12, 14), QPointF(9, 17), QPointF(7, 19),
                     QPointF(9, 15), QPointF(10, 12)])
    p.setBrush(QBrush(p.pen().color()))
    p.drawPolygon(tip)
    p.setBrush(Qt.NoBrush)


def _lasso(p):
    p.setBrush(Qt.NoBrush)
    pen = p.pen()
    pen.setStyle(Qt.DashLine)
    p.setPen(pen)
    p.drawEllipse(QRectF(6, 5, 13, 11))
    pen.setStyle(Qt.SolidLine)
    p.setPen(pen)
    p.drawLine(QPointF(9, 16), QPointF(11, 21))


def _line(p):
    p.drawLine(QPointF(6, 20), QPointF(20, 6))
    for x, y in ((6, 20), (20, 6)):
        p.drawEllipse(QRectF(x - 1.6, y - 1.6, 3.2, 3.2))


def _polyline(p):
    pts = [(5, 18), (11, 9), (16, 16), (21, 7)]
    for i in range(len(pts) - 1):
        p.drawLine(QPointF(*pts[i]), QPointF(*pts[i + 1]))
    for x, y in pts:
        p.drawEllipse(QRectF(x - 1.3, y - 1.3, 2.6, 2.6))


def _angle(p):
    p.drawLine(QPointF(6, 20), QPointF(20, 20))
    p.drawLine(QPointF(6, 20), QPointF(19, 8))
    p.drawArc(QRectF(2, 14, 12, 12), 0 * 16, 40 * 16)


def _text(p):
    f = p.font()
    f.setPixelSize(17)
    f.setBold(True)
    p.setFont(f)
    p.drawText(QRectF(0, 0, _S, _S), Qt.AlignCenter, "A")


def _two_line_label(p, top: str, bottom: str, shape: str):
    # Faint region shape for context, then a bold two-line label on top.
    pen = p.pen()
    faint = QColor(pen.color())
    faint.setAlpha(70)
    p.setPen(QPen(faint, 1.4))
    if shape == "polygon":
        _polygon(p)
    else:
        _ellipse(p)
    p.setPen(pen)
    f = p.font()
    f.setBold(True)
    f.setPixelSize(9)
    p.setFont(f)
    p.drawText(QRectF(0, 2, _S, _S / 2), Qt.AlignCenter, top)
    f.setPixelSize(8)
    p.setFont(f)
    p.drawText(QRectF(0, _S / 2 - 1, _S, _S / 2), Qt.AlignCenter, bottom)


def _add_pore_poly(p):
    # Polygon outline with a filled dark dot in the middle (a pore) + a small plus.
    _polygon(p)
    p.setBrush(QBrush(p.pen().color()))
    p.drawEllipse(QRectF(11, 11, 4, 4))
    p.setBrush(Qt.NoBrush)
    p.drawLine(QPointF(19, 6), QPointF(19, 11))
    p.drawLine(QPointF(16.5, 8.5), QPointF(21.5, 8.5))


def _tube_adj(p):
    _two_line_label(p, "Tube", "Adj", "polygon")


def _plate_adj(p):
    _two_line_label(p, "Plate", "Adj", "ellipse")


def _arrow(p):
    p.drawLine(QPointF(6, 20), QPointF(19, 7))
    head = QPolygonF([QPointF(19, 7), QPointF(13, 8.5), QPointF(17.5, 13)])
    p.setBrush(QBrush(p.pen().color()))
    p.drawPolygon(head)
    p.setBrush(Qt.NoBrush)


_PAINTERS = {
    "hand": _hand, "zoom": _zoom, "scalebar": _scalebar, "delete": _delete,
    "exclude": _exclude, "polygon": _polygon, "ellipse": _ellipse, "brush": _brush,
    "lasso": _lasso, "line": _line, "polyline": _polyline, "angle": _angle,
    "text": _text, "arrow": _arrow, "tube_adj": _tube_adj, "plate_adj": _plate_adj,
    "add_pore_poly": _add_pore_poly,
}


def tool_icon(name: str, color: str = "#D7DEE8") -> QIcon:
    pm, p = _canvas(QColor(color))
    painter = _PAINTERS.get(name)
    if painter:
        painter(p)
    p.end()
    return QIcon(pm)
