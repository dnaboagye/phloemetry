"""Interactive micrograph canvas (QGraphicsView).

Scene coordinates equal image pixel coordinates (1:1), so every emitted geometry
is already in image pixels. The canvas is modal: the active :class:`Tool` decides
what mouse actions do.

Tools
-----
* ``VIEW``          — pan (drag) and zoom (wheel).
* ``SCALEBAR``      — drag a line over the scale bar; emits its endpoints.
* ``DELETE_PORE``   — click a pore to remove it.
* ``EXCLUDE_PORE``  — click a pore to toggle its exclusion from statistics.
* ``DRAW_POLYGON``  — click vertices, double-click to close.
* ``DRAW_FREEHAND`` — press and drag to trace an outline; release to close.
* ``DRAW_ELLIPSE``  — drag a bounding box to make an elliptical region.
* ``DRAW_MAGNETIC`` — magnetic lasso: click anchors that snap to edges; double-click closes.

All four drawing tools emit ``region_completed(points)``; the main window then
shows a popup asking what the region is (sieve tube / plate / pore / exclude).
"""

from __future__ import annotations

import math
from enum import Enum, auto

import numpy as np
from PySide6.QtCore import QPointF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QImage, QPainterPath, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import (
    QGraphicsEllipseItem,
    QGraphicsPathItem,
    QGraphicsPixmapItem,
    QGraphicsScene,
    QGraphicsSimpleTextItem,
    QGraphicsView,
)

from ..core.schema import ImageAnalysisResult
from .livewire import LiveWire

_TUBE = QColor(255, 200, 0)
_PLATE = QColor(0, 120, 255)
_PORE = QColor(0, 230, 0)
_PORE_EXCLUDED = QColor(150, 150, 150)
_SCALEBAR = QColor(255, 60, 60)
_TEMP = QColor(255, 255, 0)

_DRAW_TOOLS = None  # populated after Tool is defined


class Tool(Enum):
    VIEW = auto()
    SCALEBAR = auto()
    DELETE_PORE = auto()
    EXCLUDE_PORE = auto()
    DRAW_POLYGON = auto()
    DRAW_FREEHAND = auto()
    DRAW_ELLIPSE = auto()
    DRAW_MAGNETIC = auto()


_DRAW_TOOLS = {Tool.DRAW_POLYGON, Tool.DRAW_FREEHAND, Tool.DRAW_ELLIPSE, Tool.DRAW_MAGNETIC}


def _numpy_to_qpixmap(arr: np.ndarray) -> QPixmap:
    a = np.ascontiguousarray(arr)
    if a.ndim == 2:
        h, w = a.shape
        img = QImage(a.data, w, h, w, QImage.Format_Grayscale8)
    else:
        h, w, _ = a.shape
        img = QImage(a.data, w, h, 3 * w, QImage.Format_RGB888)
    return QPixmap.fromImage(img.copy())


class MicrographCanvas(QGraphicsView):
    scalebar_drawn = Signal(float, float, float, float)
    pore_delete_requested = Signal(int)
    pore_toggle_requested = Signal(int)
    region_completed = Signal(list)          # [(x, y), ...] image-pixel polygon
    status = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self.setMouseTracking(True)

        self._pixmap_item: QGraphicsPixmapItem | None = None
        self._overlay_items: list = []
        self.result: ImageAnalysisResult | None = None
        self.tool = Tool.VIEW
        self.livewire = LiveWire()

        # transient drawing state
        self._start: QPointF | None = None
        self._temp_item = None
        self._poly_points: list[QPointF] = []       # polygon / freehand vertices
        self._mag_points: list[tuple[float, float]] = []  # committed magnetic path
        self._mag_seeded = False

        self.show_tubes = True
        self.show_plates = True
        self.show_pores = True
        self.show_labels = True

    # ------------------------------------------------------------------ #
    def set_image(self, arr: np.ndarray, gray_for_livewire: np.ndarray | None = None) -> None:
        self._scene.clear()
        self._overlay_items.clear()
        self._temp_item = None
        self._pixmap_item = self._scene.addPixmap(_numpy_to_qpixmap(arr))
        self._scene.setSceneRect(self._pixmap_item.boundingRect())
        self.resetTransform()
        self.fitInView(self._pixmap_item, Qt.KeepAspectRatio)
        self.result = None
        if gray_for_livewire is not None:
            self.livewire.set_image(gray_for_livewire)

    def set_tool(self, tool: Tool) -> None:
        self.tool = tool
        self._reset_drawing()
        self.setDragMode(QGraphicsView.ScrollHandDrag if tool == Tool.VIEW
                         else QGraphicsView.NoDrag)
        self.setCursor(Qt.ArrowCursor if tool == Tool.VIEW else Qt.CrossCursor)
        if tool in _DRAW_TOOLS:
            self.status.emit(_HINTS.get(tool, ""))

    def _reset_drawing(self):
        self._poly_points.clear()
        self._mag_points.clear()
        self._mag_seeded = False
        self.livewire.reset()
        self._clear_temp()

    # ------------------------------------------------------------------ #
    def _pen(self, color: QColor, width: int = 2) -> QPen:
        pen = QPen(color, width)
        pen.setCosmetic(True)
        return pen

    def _clear_temp(self):
        if self._temp_item is not None:
            self._scene.removeItem(self._temp_item)
            self._temp_item = None
        self._start = None

    def _clear_temp_only(self):
        if self._temp_item is not None:
            self._scene.removeItem(self._temp_item)
            self._temp_item = None

    def render_overlays(self, result: ImageAnalysisResult | None = None) -> None:
        if result is not None:
            self.result = result
        for it in self._overlay_items:
            self._scene.removeItem(it)
        self._overlay_items.clear()
        if self.result is None:
            return
        if self.show_tubes:
            for t in self.result.tubes:
                self._add_polygon(t.polygon, self._pen(_TUBE, 4))     # tube: thickest
        if self.show_plates:
            for p in self.result.plates:
                self._add_polygon(p.polygon, self._pen(_PLATE, 2))
        if self.show_pores:
            for pore in self.result.pores:
                color = _PORE_EXCLUDED if pore.excluded else _PORE
                self._add_polygon(pore.polygon, self._pen(color, 1))
                if self.show_labels:
                    self._add_label(str(pore.id), pore.centroid_px)

    def _add_polygon(self, pts, pen: QPen):
        if len(pts) < 2:
            return
        path = QPainterPath()
        path.moveTo(pts[0][0], pts[0][1])
        for x, y in pts[1:]:
            path.lineTo(x, y)
        path.closeSubpath()
        item = QGraphicsPathItem(path)
        item.setPen(pen)
        self._scene.addItem(item)
        self._overlay_items.append(item)

    def _add_label(self, text, centroid):
        item = QGraphicsSimpleTextItem(text)
        item.setBrush(QBrush(QColor(255, 255, 255)))
        item.setPos(centroid[0] + 2, centroid[1] + 2)
        item.setFlag(item.GraphicsItemFlag.ItemIgnoresTransformations, True)
        self._scene.addItem(item)
        self._overlay_items.append(item)

    # ------------------------------------------------------------------ #
    def wheelEvent(self, event):
        factor = 1.25 if event.angleDelta().y() > 0 else 1 / 1.25
        self.scale(factor, factor)

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Escape:
            self._reset_drawing()
            self.status.emit("Drawing cancelled.")
        elif event.key() in (Qt.Key_Return, Qt.Key_Enter):
            self._finish_current_polygon()
        else:
            super().keyPressEvent(event)

    def _nearest_pore_id(self, pt: QPointF) -> int | None:
        if not self.result:
            return None
        best, best_d = None, float("inf")
        upp = max(self.result.calibration.um_per_px, 1e-9)
        for pore in self.result.pores:
            cx, cy = pore.centroid_px
            d = math.hypot(cx - pt.x(), cy - pt.y())
            r = max(6.0, pore.equivalent_diameter_um / 2 / upp)
            if d < best_d and d <= r + 5:
                best, best_d = pore.id, d
        return best

    # ------------------------------------------------------------------ #
    def mousePressEvent(self, event):
        if self._pixmap_item is None or event.button() != Qt.LeftButton:
            return super().mousePressEvent(event)
        pos = self.mapToScene(event.position().toPoint())

        if self.tool in (Tool.SCALEBAR, Tool.DRAW_ELLIPSE, Tool.DRAW_FREEHAND):
            self._start = pos
            if self.tool == Tool.DRAW_FREEHAND:
                self._poly_points = [pos]
            return
        if self.tool == Tool.DELETE_PORE:
            pid = self._nearest_pore_id(pos)
            if pid is not None:
                self.pore_delete_requested.emit(pid)
            return
        if self.tool == Tool.EXCLUDE_PORE:
            pid = self._nearest_pore_id(pos)
            if pid is not None:
                self.pore_toggle_requested.emit(pid)
            return
        if self.tool == Tool.DRAW_POLYGON:
            self._poly_points.append(pos)
            self._refresh_temp_polygon(self._poly_points)
            return
        if self.tool == Tool.DRAW_MAGNETIC:
            self._magnetic_click(pos)
            return
        return super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        pos = self.mapToScene(event.position().toPoint())
        self.status.emit(f"x={pos.x():.0f}, y={pos.y():.0f} px")

        if self._start is not None and self.tool == Tool.SCALEBAR:
            self._clear_temp_only()
            self._temp_item = self._scene.addLine(self._start.x(), self._start.y(),
                                                  pos.x(), pos.y(), self._pen(_SCALEBAR, 2))
        elif self._start is not None and self.tool == Tool.DRAW_ELLIPSE:
            self._clear_temp_only()
            r = QGraphicsEllipseItem(min(self._start.x(), pos.x()), min(self._start.y(), pos.y()),
                                     abs(pos.x() - self._start.x()), abs(pos.y() - self._start.y()))
            r.setPen(self._pen(_TEMP, 2))
            self._scene.addItem(r)
            self._temp_item = r
        elif self._start is not None and self.tool == Tool.DRAW_FREEHAND:
            self._poly_points.append(pos)
            self._refresh_temp_polygon(self._poly_points, closed=False)
        elif self.tool == Tool.DRAW_MAGNETIC and self._mag_seeded:
            self._magnetic_preview(pos)
        return super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self._start is not None and event.button() == Qt.LeftButton:
            pos = self.mapToScene(event.position().toPoint())
            if self.tool == Tool.SCALEBAR:
                self._clear_temp()
                self.scalebar_drawn.emit(self._start.x(), self._start.y(), pos.x(), pos.y())
            elif self.tool == Tool.DRAW_ELLIPSE:
                self._emit_ellipse(self._start, pos)
                self._clear_temp()
            elif self.tool == Tool.DRAW_FREEHAND:
                self._start = None
                self._finish_current_polygon()
            return
        return super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event):
        if self.tool == Tool.DRAW_POLYGON:
            self._finish_current_polygon()
            return
        if self.tool == Tool.DRAW_MAGNETIC:
            self._magnetic_finish()
            return
        return super().mouseDoubleClickEvent(event)

    # ---- shape emission ---- #
    def _emit_ellipse(self, p0: QPointF, p1: QPointF):
        cx, cy = (p0.x() + p1.x()) / 2, (p0.y() + p1.y()) / 2
        rx, ry = abs(p1.x() - p0.x()) / 2, abs(p1.y() - p0.y()) / 2
        if rx > 1 and ry > 1:
            poly = [(cx + rx * math.cos(t), cy + ry * math.sin(t))
                    for t in np.linspace(0, 2 * math.pi, 60, endpoint=False)]
            self.region_completed.emit(poly)

    def _finish_current_polygon(self):
        if len(self._poly_points) >= 3:
            poly = [(p.x(), p.y()) for p in self._poly_points]
            self._reset_drawing()
            self.region_completed.emit(poly)
        else:
            self._reset_drawing()

    def _refresh_temp_polygon(self, points, closed=True):
        self._clear_temp_only()
        if len(points) >= 1:
            item = self._scene.addPolygon(QPolygonF(points), self._pen(_TEMP, 2))
            self._temp_item = item

    # ---- magnetic lasso ---- #
    def _magnetic_click(self, pos: QPointF):
        if not self.livewire.ready:
            # No cost map: fall back to plain polygon vertices.
            self._poly_points.append(pos)
            self._refresh_temp_polygon(self._poly_points)
            return
        if not self._mag_seeded:
            self._mag_points = [(pos.x(), pos.y())]
            self.livewire.set_seed(pos.x(), pos.y())
            self._mag_seeded = True
            self.status.emit("Magnetic lasso: click along the edge; double-click to close.")
            return
        seg = self.livewire.path_to(pos.x(), pos.y())
        self._mag_points.extend(seg)
        self.livewire.set_seed(pos.x(), pos.y())
        self._draw_mag_preview(self._mag_points)

    def _magnetic_preview(self, pos: QPointF):
        seg = self.livewire.path_to(pos.x(), pos.y())
        self._draw_mag_preview(self._mag_points + seg)

    def _draw_mag_preview(self, pts):
        self._clear_temp_only()
        if len(pts) >= 2:
            qpts = [QPointF(x, y) for x, y in pts]
            item = self._scene.addPolygon(QPolygonF(qpts), self._pen(_TEMP, 2))
            self._temp_item = item

    def _magnetic_finish(self):
        if len(self._mag_points) >= 3:
            if self.livewire.ready and self._mag_seeded:
                closing = self.livewire.path_to(*self._mag_points[0])
                self._mag_points.extend(closing)
            poly = list(self._mag_points)
            self._reset_drawing()
            self.region_completed.emit(poly)
        else:
            self._reset_drawing()


_HINTS = {
    Tool.DRAW_POLYGON: "Polygon: click vertices, double-click to finish.",
    Tool.DRAW_FREEHAND: "Freehand: press and drag to trace, release to finish.",
    Tool.DRAW_ELLIPSE: "Ellipse: drag a box.",
    Tool.DRAW_MAGNETIC: "Magnetic lasso: click along the edge; double-click to close.",
}
