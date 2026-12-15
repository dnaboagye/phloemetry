"""Programmatically painted tool icons.

A single, consistent icon family drawn with QPainter (no emoji, no external
assets) so every glyph renders crisply at any DPI and adapts to the theme via a
stroke colour.

Design rules, applied to every glyph:

* **One 26x26 logical grid** with a ~4px optical margin, so icons look the same
  weight beside each other.
* **1.7px round-capped strokes**, with solid fills reserved for the one element
  that carries the meaning (a pore, an arrowhead), giving a light two-tone look
  rather than a heavy silhouette.
* **Painted at 3x and downscaled by Qt**, so they stay sharp on Retina displays
  instead of the soft 1x bitmaps a fixed-size pixmap produces.
"""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFontMetricsF,
    QIcon,
    QPainter,
    QPen,
    QPixmap,
    QPolygonF,
)

_S = 26          # logical icon grid (px)
_SCALE = 3       # supersampling factor; Qt downscales smoothly for display
_STROKE = 1.7


def _canvas(color: QColor):
    """A transparent pixmap painted in logical 26x26 space at 3x resolution."""
    pm = QPixmap(_S * _SCALE, _S * _SCALE)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing, True)
    p.setRenderHint(QPainter.SmoothPixmapTransform, True)
    p.scale(_SCALE, _SCALE)
    pen = QPen(color, _STROKE)
    pen.setCapStyle(Qt.RoundCap)
    pen.setJoinStyle(Qt.RoundJoin)
    p.setPen(pen)
    return pm, p


def _fill(p, on: bool = True):
    p.setBrush(QBrush(p.pen().color()) if on else Qt.NoBrush)


def _tint(p, alpha: int) -> QPen:
    """Switch to a faded stroke (for secondary detail); returns the old pen."""
    old = p.pen()
    c = QColor(old.color())
    c.setAlpha(alpha)
    pen = QPen(c, _STROKE)
    pen.setCapStyle(Qt.RoundCap)
    pen.setJoinStyle(Qt.RoundJoin)
    p.setPen(pen)
    return old


# --------------------------------------------------------------------------- #
# Navigation / view tools
# --------------------------------------------------------------------------- #
def _hand(p):
    # Open hand seen from the palm: one closed outline running up and down
    # four fingers, then round the thumb, so it reads as a hand rather than a
    # box with sticks. Finger tips are round caps on the outline itself.
    from PySide6.QtGui import QPainterPath
    path = QPainterPath()
    path.moveTo(7.6, 21.6)                         # heel of the hand, left
    path.lineTo(7.6, 14.0)
    # thumb: out to the left and back
    path.cubicTo(7.6, 12.0, 4.2, 10.4, 3.9, 12.6)
    path.cubicTo(3.7, 14.0, 6.0, 15.2, 7.2, 16.6)
    path.moveTo(7.6, 14.0)
    # index
    path.lineTo(7.6, 8.2)
    path.cubicTo(7.6, 6.2, 10.4, 6.2, 10.4, 8.2)
    path.lineTo(10.4, 12.6)
    # middle
    path.moveTo(10.4, 12.6)
    path.lineTo(10.4, 5.8)
    path.cubicTo(10.4, 3.8, 13.2, 3.8, 13.2, 5.8)
    path.lineTo(13.2, 12.6)
    # ring
    path.moveTo(13.2, 12.6)
    path.lineTo(13.2, 6.8)
    path.cubicTo(13.2, 4.8, 16.0, 4.8, 16.0, 6.8)
    path.lineTo(16.0, 12.6)
    # little
    path.moveTo(16.0, 12.6)
    path.lineTo(16.0, 9.0)
    path.cubicTo(16.0, 7.0, 18.8, 7.0, 18.8, 9.0)
    path.lineTo(18.8, 15.0)
    # palm down to the wrist and back to the heel
    path.cubicTo(18.8, 19.4, 16.4, 21.6, 13.0, 21.6)
    path.lineTo(7.6, 21.6)
    p.drawPath(path)


def _zoom(p):
    p.drawEllipse(QRectF(5.5, 5.5, 12, 12))
    p.drawLine(QPointF(16.6, 16.6), QPointF(21.0, 21.0))
    p.drawLine(QPointF(8.8, 11.5), QPointF(14.2, 11.5))
    p.drawLine(QPointF(11.5, 8.8), QPointF(11.5, 14.2))


def _scalebar(p):
    # A measuring bar: full-width rule, tall end caps, shorter ticks between.
    p.drawLine(QPointF(4.5, 15.5), QPointF(21.5, 15.5))
    for x in (4.5, 21.5):
        p.drawLine(QPointF(x, 11.0), QPointF(x, 20.0))
    old = _tint(p, 150)
    for x in (9.0, 13.0, 17.0):
        p.drawLine(QPointF(x, 12.6), QPointF(x, 15.5))
    p.setPen(old)


# --------------------------------------------------------------------------- #
# Pore corrections
# --------------------------------------------------------------------------- #
def _pore(p, cx, cy, r, filled=True):
    _fill(p, filled)
    p.drawEllipse(QRectF(cx - r, cy - r, 2 * r, 2 * r))
    _fill(p, False)


def _delete(p):
    # A pore with a cross through it.
    old = _tint(p, 150)
    _pore(p, 12.0, 12.5, 5.4, filled=False)
    p.setPen(old)
    p.drawLine(QPointF(8.6, 9.1), QPointF(15.4, 15.9))
    p.drawLine(QPointF(15.4, 9.1), QPointF(8.6, 15.9))


def _exclude(p):
    # A pore struck through: kept in the list, out of the statistics.
    _pore(p, 12.5, 12.5, 6.0, filled=False)
    p.drawLine(QPointF(8.3, 16.7), QPointF(16.7, 8.3))


def _brush(p):
    # Magic wand: a filled pore plus a sparkle, i.e. "click a hole to add it".
    _pore(p, 11.0, 14.0, 4.2)
    old = _tint(p, 170)
    p.drawLine(QPointF(18.5, 6.0), QPointF(18.5, 10.4))
    p.drawLine(QPointF(16.3, 8.2), QPointF(20.7, 8.2))
    p.setPen(old)


def _add_pore_poly(p):
    # Polygon outline enclosing a filled pore, with a plus.
    old = _tint(p, 150)
    pts = [(11.5, 5.5), (18.5, 9.5), (17.0, 17.5), (7.0, 17.5), (5.0, 10.0)]
    p.drawPolygon(QPolygonF([QPointF(x, y) for x, y in pts]))
    p.setPen(old)
    _pore(p, 11.4, 12.0, 3.4)
    p.drawLine(QPointF(20.0, 5.4), QPointF(20.0, 10.0))
    p.drawLine(QPointF(17.7, 7.7), QPointF(22.3, 7.7))


# --------------------------------------------------------------------------- #
# Region drawing
# --------------------------------------------------------------------------- #
def _polygon(p):
    pts = [(12.8, 4.8), (20.8, 10.6), (17.8, 20.2), (7.6, 20.2), (4.8, 10.6)]
    p.drawPolygon(QPolygonF([QPointF(x, y) for x, y in pts]))


def _ellipse(p):
    p.drawEllipse(QRectF(4.5, 7.5, 17, 11.5))


def _lasso(p):
    # Magnetic lasso: dashed loop with a tail and a magnet-ish node.
    pen = p.pen()
    dashed = QPen(pen)
    dashed.setStyle(Qt.CustomDashLine)
    dashed.setDashPattern([2.4, 2.0])
    p.setPen(dashed)
    p.drawEllipse(QRectF(5.5, 4.8, 14, 11.4))
    p.setPen(pen)
    p.drawLine(QPointF(9.6, 16.2), QPointF(11.4, 21.2))
    _pore(p, 11.4, 21.2, 1.5)


def _freehand(p):
    # Paintbrush: handle, ferrule and a filled tip.
    p.drawLine(QPointF(20.6, 5.6), QPointF(12.6, 13.6))
    old = _tint(p, 150)
    p.drawLine(QPointF(18.6, 3.6), QPointF(22.6, 7.6))
    p.setPen(old)
    tip = QPolygonF([QPointF(12.6, 13.6), QPointF(9.0, 17.4), QPointF(5.4, 21.0),
                     QPointF(8.2, 16.4), QPointF(10.0, 12.6)])
    _fill(p)
    p.drawPolygon(tip)
    _fill(p, False)


# --------------------------------------------------------------------------- #
# Measurement
# --------------------------------------------------------------------------- #
def _node(p, x, y, r=1.7):
    _fill(p)
    p.drawEllipse(QRectF(x - r, y - r, 2 * r, 2 * r))
    _fill(p, False)


def _line(p):
    p.drawLine(QPointF(6.0, 20.0), QPointF(20.0, 6.0))
    _node(p, 6.0, 20.0)
    _node(p, 20.0, 6.0)


def _polyline(p):
    pts = [(4.8, 18.6), (10.6, 9.4), (16.0, 16.4), (21.2, 7.0)]
    for i in range(len(pts) - 1):
        p.drawLine(QPointF(*pts[i]), QPointF(*pts[i + 1]))
    for x, y in pts:
        _node(p, x, y, 1.5)


def _angle(p):
    p.drawLine(QPointF(5.5, 19.5), QPointF(21.0, 19.5))
    p.drawLine(QPointF(5.5, 19.5), QPointF(19.0, 7.5))
    old = _tint(p, 150)
    p.drawArc(QRectF(1.5, 13.5, 13, 13), 8 * 16, 40 * 16)
    p.setPen(old)
    _node(p, 5.5, 19.5, 1.5)


# --------------------------------------------------------------------------- #
# Annotation
# --------------------------------------------------------------------------- #
def _text(p):
    # A serif-ish "A" with a baseline, rather than a bare glyph.
    p.drawLine(QPointF(7.0, 19.0), QPointF(12.6, 6.4))
    p.drawLine(QPointF(12.6, 6.4), QPointF(18.2, 19.0))
    p.drawLine(QPointF(9.2, 14.6), QPointF(16.0, 14.6))


def _arrow(p):
    p.drawLine(QPointF(5.8, 20.2), QPointF(17.6, 8.4))
    head = QPolygonF([QPointF(20.6, 5.4), QPointF(13.2, 7.0), QPointF(19.0, 12.8)])
    _fill(p)
    p.drawPolygon(head)
    _fill(p, False)


# --------------------------------------------------------------------------- #
# Region adjust. The ribbon writes the tool's name under each of these, so the
# glyph only has to say *which* region: the tube is the outer outline, the
# plate the inner one, the intact plate the inner one completed with a dashed
# stretch, and "cut away" the plate with a bite out of it.
# --------------------------------------------------------------------------- #
_TUBE_PTS = [(12.5, 3.6), (20.4, 7.4), (22.2, 15.6), (16.4, 22.2), (8.6, 22.2),
             (2.8, 15.6), (4.6, 7.4)]
_PLATE_PTS = [(12.5, 8.2), (17.4, 10.6), (18.4, 15.4), (15.0, 18.6), (10.0, 18.6),
              (6.6, 15.4), (7.6, 10.6)]


def _poly(p, pts):
    p.drawPolygon(QPolygonF([QPointF(x, y) for x, y in pts]))


def _tube_adj(p):
    _poly(p, _TUBE_PTS)
    for x, y in _TUBE_PTS[::2]:
        _node(p, x, y, 1.6)


def _plate_adj(p):
    old = _tint(p, 110)
    _poly(p, _TUBE_PTS)
    p.setPen(old)
    _poly(p, _PLATE_PTS)
    for x, y in _PLATE_PTS[::2]:
        _node(p, x, y, 1.5)


def _intact_adj(p):
    # The visible part of the plate drawn solid, the traced-in part dashed.
    old = _tint(p, 110)
    _poly(p, _TUBE_PTS)
    p.setPen(old)
    pts = [QPointF(x, y) for x, y in _PLATE_PTS]
    solid = pts[1:6]
    for a, b in zip(solid, solid[1:]):
        p.drawLine(a, b)
    pen = QPen(old)
    pen.setStyle(Qt.DashLine)
    pen.setDashPattern([2.2, 1.8])
    p.setPen(pen)
    for a, b in ((pts[5], pts[6]), (pts[6], pts[0]), (pts[0], pts[1])):
        p.drawLine(a, b)
    p.setPen(old)


def _cutaway(p):
    # A plate with a bite taken out of one side.
    old = _tint(p, 110)
    _poly(p, _TUBE_PTS)
    p.setPen(old)
    pts = [(12.5, 8.2), (17.4, 10.6), (18.4, 15.4), (15.0, 18.6), (10.0, 18.6),
           (8.4, 16.2), (11.2, 14.4), (8.6, 12.4), (7.6, 10.6)]
    _poly(p, pts)


def _occlusion(p):
    # A plate with a solid blob lying on it, clear of the plate's edge.
    old = _tint(p, 110)
    _poly(p, _TUBE_PTS)
    p.setPen(old)
    _poly(p, _PLATE_PTS)
    fill = QColor(old.color())
    fill.setAlpha(215)
    p.setBrush(fill)
    _poly(p, [(11.0, 11.4), (14.6, 11.0), (16.0, 13.6), (14.2, 16.0), (11.2, 15.6), (10.0, 13.4)])
    p.setBrush(Qt.NoBrush)


# --------------------------------------------------------------------------- #
# App actions (top bar / ribbons / start screen)
# --------------------------------------------------------------------------- #
def _home(p):
    p.drawPolyline(QPolygonF([QPointF(4.6, 12.4), QPointF(13.0, 5.2),
                              QPointF(21.4, 12.4)]))
    p.drawPolyline(QPolygonF([QPointF(6.8, 11.4), QPointF(6.8, 20.6),
                              QPointF(19.2, 20.6), QPointF(19.2, 11.4)]))
    old = _tint(p, 150)
    p.drawRect(QRectF(10.8, 15.2, 4.4, 5.4))
    p.setPen(old)


def _projects(p):
    # Tiles, matching the Projects view.
    p.drawRoundedRect(QRectF(4.5, 5.0, 7.6, 7.6), 1.8, 1.8)
    p.drawRoundedRect(QRectF(14.0, 5.0, 7.6, 7.6), 1.8, 1.8)
    p.drawRoundedRect(QRectF(4.5, 14.4, 7.6, 7.6), 1.8, 1.8)
    old = _tint(p, 150)
    p.drawRoundedRect(QRectF(14.0, 14.4, 7.6, 7.6), 1.8, 1.8)
    p.setPen(old)


def _folder(p):
    p.drawPolyline(QPolygonF([QPointF(4.2, 19.8), QPointF(4.2, 7.4),
                              QPointF(10.2, 7.4), QPointF(12.2, 10.0),
                              QPointF(21.8, 10.0)]))
    p.drawPolyline(QPolygonF([QPointF(4.2, 19.8), QPointF(21.8, 19.8),
                              QPointF(21.8, 10.0)]))


def _image(p):
    p.drawRoundedRect(QRectF(4.0, 6.0, 18, 14), 2.4, 2.4)
    _pore(p, 9.6, 11.0, 1.9)
    old = _tint(p, 170)
    p.drawPolyline(QPolygonF([QPointF(5.4, 18.4), QPointF(11.4, 13.2),
                              QPointF(15.0, 16.2), QPointF(18.2, 13.4),
                              QPointF(20.6, 15.6)]))
    p.setPen(old)


def _sparkle(p):
    # Four-point star: "new".
    star = QPolygonF([QPointF(13.0, 3.6), QPointF(15.1, 10.9), QPointF(22.4, 13.0),
                      QPointF(15.1, 15.1), QPointF(13.0, 22.4), QPointF(10.9, 15.1),
                      QPointF(3.6, 13.0), QPointF(10.9, 10.9)])
    _fill(p)
    p.drawPolygon(star)
    _fill(p, False)


def _batch(p):
    # Stacked frames feeding an arrow: analyze many.
    old = _tint(p, 120)
    p.drawRoundedRect(QRectF(3.6, 5.4, 11, 8.4), 1.8, 1.8)
    p.setPen(old)
    p.drawRoundedRect(QRectF(6.2, 9.4, 11, 8.4), 1.8, 1.8)
    p.drawLine(QPointF(18.4, 18.4), QPointF(22.4, 18.4))
    head = QPolygonF([QPointF(22.8, 18.4), QPointF(19.8, 16.7), QPointF(19.8, 20.1)])
    _fill(p)
    p.drawPolygon(head)
    _fill(p, False)


def _curved_arrow(p, mirror: bool):
    """A circular arrow: arc over the top with the head on the leading end.

    ``mirror`` flips it horizontally, so undo and redo are exact mirrors and read
    as a pair rather than two loosely similar hooks.
    """
    p.save()
    if mirror:
        p.translate(_S, 0)
        p.scale(-1, 1)
    # Arc across the top, sweeping from the right round to the left.
    p.drawArc(QRectF(6.0, 7.5, 14, 12.5), 15 * 16, 165 * 16)
    # Tail down the right-hand side, so the stroke has somewhere to come from.
    p.drawLine(QPointF(19.6, 14.6), QPointF(19.6, 18.6))
    # Head at the left end, pointing down-left along the tangent.
    head = QPolygonF([QPointF(5.0, 16.6), QPointF(6.2, 10.4), QPointF(10.6, 14.0)])
    _fill(p)
    p.drawPolygon(head)
    _fill(p, False)
    p.restore()


def _undo(p):
    _curved_arrow(p, mirror=False)


def _redo(p):
    _curved_arrow(p, mirror=True)


def _save(p):
    # Floppy-style save: body, shutter, label.
    p.drawRoundedRect(QRectF(4.6, 4.6, 16.8, 16.8), 2.4, 2.4)
    old = _tint(p, 150)
    p.drawRect(QRectF(9.0, 4.6, 8.0, 5.6))
    p.setPen(old)
    p.drawRoundedRect(QRectF(8.2, 13.4, 9.6, 8.0), 1.2, 1.2)


def _prev(p):
    head = QPolygonF([QPointF(9.0, 13.0), QPointF(16.0, 7.0), QPointF(16.0, 19.0)])
    _fill(p)
    p.drawPolygon(head)
    _fill(p, False)


def _next(p):
    head = QPolygonF([QPointF(17.0, 13.0), QPointF(10.0, 7.0), QPointF(10.0, 19.0)])
    _fill(p)
    p.drawPolygon(head)
    _fill(p, False)


_PAINTERS = {
    # view / calibrate
    "hand": _hand, "zoom": _zoom, "scalebar": _scalebar,
    # pore corrections
    "delete": _delete, "exclude": _exclude, "brush": _brush,
    "add_pore_poly": _add_pore_poly,
    # regions
    "polygon": _polygon, "ellipse": _ellipse, "lasso": _lasso,
    "freehand": _freehand,
    "tube_adj": _tube_adj, "plate_adj": _plate_adj, "intact_adj": _intact_adj, "cutaway": _cutaway,
    "occlusion": _occlusion,
    # measure
    "line": _line, "polyline": _polyline, "angle": _angle,
    # annotate
    "text": _text, "arrow": _arrow,
    # app actions
    "home": _home, "projects": _projects, "folder": _folder, "image": _image,
    "sparkle": _sparkle, "batch": _batch, "undo": _undo, "redo": _redo,
    "save": _save, "prev": _prev, "next": _next,
}


def tool_icon(name: str, color: str = "#D7DEE8") -> QIcon:
    pm, p = _canvas(QColor(color))
    painter = _PAINTERS.get(name)
    if painter:
        painter(p)
    p.end()
    return QIcon(pm)


def icon_pixmap(name: str, size: int = 26, color: str = "#D7DEE8") -> QPixmap:
    """A standalone pixmap of a glyph, scaled for use in labels/cards."""
    return tool_icon(name, color).pixmap(size, size)


def close_image_path(color: str = "#8A94A6") -> str:
    """Path to a small "x" PNG for a tab's close button, cached like the caret.

    The tab bar carries a stylesheet, and once it does the platform style's own
    close glyph no longer paints, so the button is invisible unless given an
    image. Painted at 3x and downscaled so it stays crisp on Retina.
    """
    import tempfile
    from pathlib import Path

    out = Path(tempfile.gettempdir()) / f"phloemetry_close_{color.lstrip('#')}.png"
    if not out.exists():
        s, scale = 12, 3
        pm = QPixmap(s * scale, s * scale)
        pm.fill(Qt.transparent)
        p = QPainter(pm)
        p.setRenderHint(QPainter.Antialiasing, True)
        p.scale(scale, scale)
        pen = QPen(QColor(color), 1.5)
        pen.setCapStyle(Qt.RoundCap)
        p.setPen(pen)
        p.drawLine(3.5, 3.5, 8.5, 8.5)
        p.drawLine(8.5, 3.5, 3.5, 8.5)
        p.end()
        pm.save(str(out), "PNG")
    return str(out).replace("\\", "/")


def caret_image_path(color: str = "#5A626F") -> str:
    """Path to a small down-caret PNG, for a stylesheet ``image: url(...)``.

    Qt's stylesheet engine does not collapse the CSS "transparent borders"
    triangle into an arrow (it paints a filled box), and the native arrow is easy
    to miss, so the caret is painted and cached on disk instead. Returned with
    forward slashes, which is what QSS expects on every platform.
    """
    import tempfile
    from pathlib import Path

    out = Path(tempfile.gettempdir()) / f"phloemetry_caret_{color.lstrip('#')}.png"
    if not out.exists():
        s, scale = 12, 3
        pm = QPixmap(s * scale, s * scale)
        pm.fill(Qt.transparent)
        p = QPainter(pm)
        p.setRenderHint(QPainter.Antialiasing, True)
        p.scale(scale, scale)
        pen = QPen(QColor(color), 1.6)
        pen.setCapStyle(Qt.RoundCap)
        pen.setJoinStyle(Qt.RoundJoin)
        p.setPen(pen)
        p.drawPolyline(QPolygonF([QPointF(2.6, 4.6), QPointF(6.0, 8.0),
                                  QPointF(9.4, 4.6)]))
        p.end()
        pm.save(str(out))
    return str(out).replace("\\", "/")
