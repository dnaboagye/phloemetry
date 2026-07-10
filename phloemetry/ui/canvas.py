"""Interactive micrograph canvas (QGraphicsView).

Scene coordinates equal image pixel coordinates (1:1), so every emitted geometry
is already in image pixels — no manual mapping needed elsewhere. The canvas is
modal: the active :class:`Tool` decides what mouse actions do.

Tools
-----
* ``VIEW``        — pan (drag) and zoom (wheel).
* ``SCALEBAR``    — drag a line over the scale bar; emits its endpoints.
* ``ADD_PORE``    — drag a bounding box; emits an elliptical pore polygon.
* ``DELETE_PORE`` — click a pore to remove it.
* ``EXCLUDE_PORE``— click a pore to toggle its exclusion from statistics.
* ``DRAW_TUBE`` / ``DRAW_PLATE`` — click vertices, double-click to finish a polygon.

The canvas never mutates the analysis result itself; it emits signals and the
main window applies edits through the core, keeping the UI a thin client.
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

# RGB overlay colors (match phloemetry.core.overlay).
_TUBE = QColor(255, 200, 0)
_PLATE = QColor(0, 120, 255)
_PORE = QColor(0, 230, 0)
_PORE_EXCLUDED = QColor(150, 150, 150)
_SCALEBAR = QColor(255, 60, 60)
_TEMP = QColor(255, 255, 0)


class Tool(Enum):
    VIEW = auto()
    SCALEBAR = auto()
    ADD_PORE = auto()
    DELETE_PORE = auto()
    EXCLUDE_PORE = auto()
    DRAW_TUBE = auto()
    DRAW_PLATE = auto()


def _numpy_to_qpixmap(arr: np.ndarray) -> QPixmap:
    a = np.ascontiguousarray(arr)
    if a.ndim == 2:
        h, w = a.shape
        img = QImage(a.data, w, h, w, QImage.Format_Grayscale8)
    else:
        h, w, _ = a.shape
        img = QImage(a.data, w, h, 3 * w, QImage.Format_RGB888)
    return QPixmap.fromImage(img.copy())  # copy detaches from numpy buffer


class MicrographCanvas(QGraphicsView):
    scalebar_drawn = Signal(float, float, float, float)   # x1, y1, x2, y2
    pore_delete_requested = Signal(int)
    pore_toggle_requested = Signal(int)
    pore_added = Signal(list)                              # [(x, y), ...] ellipse
    region_drawn = Signal(str, list)                      # kind, [(x, y), ...]
    status = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self.setRenderHints(self.renderHints())
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self.setMouseTracking(True)

        self._pixmap_item: QGraphicsPixmapItem | None = None
        self._overlay_items: list = []
        self.result: ImageAnalysisResult | None = None
        self.tool = Tool.VIEW

        # transient drawing state
        self._start: QPointF | None = None
        self._temp_item = None
        self._poly_points: list[QPointF] = []

        # visibility toggles
        self.show_tubes = True
        self.show_plates = True
        self.show_pores = True
        self.show_labels = True

    # ------------------------------------------------------------------ #
    def set_image(self, arr: np.ndarray) -> None:
        self._scene.clear()
        self._overlay_items.clear()
        self._pixmap_item = self._scene.addPixmap(_numpy_to_qpixmap(arr))
        self._scene.setSceneRect(self._pixmap_item.boundingRect())
        self.resetTransform()
        self.fitInView(self._pixmap_item, Qt.KeepAspectRatio)
        self.result = None

    def set_tool(self, tool: Tool) -> None:
        self.tool = tool
        self._poly_points.clear()
        self._clear_temp()
        self.setDragMode(QGraphicsView.ScrollHandDrag if tool == Tool.VIEW
                         else QGraphicsView.NoDrag)
        self.setCursor(Qt.ArrowCursor if tool == Tool.VIEW else Qt.CrossCursor)

    # ------------------------------------------------------------------ #
    def _pen(self, color: QColor, width: int = 2) -> QPen:
        pen = QPen(color, width)
        pen.setCosmetic(True)       # constant on-screen width regardless of zoom
        return pen

    def _clear_temp(self):
        if self._temp_item is not None:
            self._scene.removeItem(self._temp_item)
            self._temp_item = None
        self._start = None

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
                self._add_polygon(t.polygon, self._pen(_TUBE, 3))
        if self.show_plates:
            for p in self.result.plates:
                self._add_polygon(p.polygon, self._pen(_PLATE, 2))
        if self.show_pores:
            for pore in self.result.pores:
                color = _PORE_EXCLUDED if pore.excluded else _PORE
                self._add_polygon(pore.polygon, self._pen(color, 1))
                if self.show_labels:
                    self._add_label(str(pore.id), pore.centroid_px, color)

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

    def _add_label(self, text, centroid, color: QColor):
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

    def _nearest_pore_id(self, pt: QPointF) -> int | None:
        if not self.result:
            return None
        best, best_d = None, float("inf")
        for pore in self.result.pores:
            cx, cy = pore.centroid_px
            d = math.hypot(cx - pt.x(), cy - pt.y())
            # Accept a click within the pore's equivalent radius (+ a few px slack).
            r = max(6.0, pore.equivalent_diameter_um / 2 / max(self.result.calibration.um_per_px, 1e-9))
            if d < best_d and d <= r + 5:
                best, best_d = pore.id, d
        return best

    def mousePressEvent(self, event):
        if self._pixmap_item is None or event.button() != Qt.LeftButton:
            return super().mousePressEvent(event)
        pos = self.mapToScene(event.position().toPoint())

        if self.tool in (Tool.SCALEBAR, Tool.ADD_PORE):
            self._start = pos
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
        if self.tool in (Tool.DRAW_TUBE, Tool.DRAW_PLATE):
            self._poly_points.append(pos)
            self._refresh_temp_polygon()
            return
        return super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        pos = self.mapToScene(event.position().toPoint())
        self.status.emit(f"x={pos.x():.0f}, y={pos.y():.0f} px")
        if self._start is not None and self.tool == Tool.SCALEBAR:
            self._clear_temp_only()
            self._temp_item = self._scene.addLine(self._start.x(), self._start.y(),
                                                  pos.x(), pos.y(), self._pen(_SCALEBAR, 2))
        elif self._start is not None and self.tool == Tool.ADD_PORE:
            self._clear_temp_only()
            r = QGraphicsEllipseItem(min(self._start.x(), pos.x()), min(self._start.y(), pos.y()),
                                     abs(pos.x() - self._start.x()), abs(pos.y() - self._start.y()))
            r.setPen(self._pen(_TEMP, 2))
            self._scene.addItem(r)
            self._temp_item = r
        return super().mouseMoveEvent(event)

    def _clear_temp_only(self):
        if self._temp_item is not None:
            self._scene.removeItem(self._temp_item)
            self._temp_item = None

    def mouseReleaseEvent(self, event):
        if self._start is not None and event.button() == Qt.LeftButton:
            pos = self.mapToScene(event.position().toPoint())
            if self.tool == Tool.SCALEBAR:
                self._clear_temp()
                self.scalebar_drawn.emit(self._start.x(), self._start.y(), pos.x(), pos.y())
            elif self.tool == Tool.ADD_PORE:
                cx, cy = (self._start.x() + pos.x()) / 2, (self._start.y() + pos.y()) / 2
                rx, ry = abs(pos.x() - self._start.x()) / 2, abs(pos.y() - self._start.y()) / 2
                if rx > 1 and ry > 1:
                    poly = [(cx + rx * math.cos(t), cy + ry * math.sin(t))
                            for t in np.linspace(0, 2 * math.pi, 48, endpoint=False)]
                    self.pore_added.emit(poly)
                self._clear_temp()
            return
        return super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event):
        if self.tool in (Tool.DRAW_TUBE, Tool.DRAW_PLATE) and len(self._poly_points) >= 3:
            kind = "tube" if self.tool == Tool.DRAW_TUBE else "plate"
            poly = [(p.x(), p.y()) for p in self._poly_points]
            self._poly_points.clear()
            self._clear_temp()
            self.region_drawn.emit(kind, poly)
            return
        return super().mouseDoubleClickEvent(event)

    def _refresh_temp_polygon(self):
        self._clear_temp_only()
        if len(self._poly_points) >= 1:
            poly = QPolygonF(self._poly_points)
            item = self._scene.addPolygon(poly, self._pen(_TEMP, 2))
            self._temp_item = item
