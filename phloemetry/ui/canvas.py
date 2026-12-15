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
from PySide6.QtGui import (QBrush, QColor, QImage, QPainterPath, QPen, QPixmap, QPolygonF,
                           QTransform)
from PySide6.QtWidgets import (
    QGraphicsEllipseItem,
    QGraphicsPathItem,
    QGraphicsPixmapItem,
    QGraphicsScene,
    QGraphicsSimpleTextItem,
    QGraphicsView,
)

from ..core.overlay import DEFAULT_BAND_COLORS
from ..core.schema import ImageAnalysisResult
from .livewire import LiveWire

_TUBE = QColor(255, 200, 0)
_PLATE = QColor(0, 120, 255)
_OCCLUSION = QColor(235, 40, 40, 95)        # transparent red mask
_OCCLUSION_EDGE = QColor(235, 60, 60)
_PORE = QColor(0, 230, 0)
_PORE_EXCLUDED = QColor(150, 150, 150)

_BAND_ALPHA = 150

# Estimated geometry is magenta throughout. Deliberately distinct from all three
# measured-outline colours (amber tube, blue plate, green pore) and from the
# contribution ramp, so an estimate can never be mistaken for a measurement.
_ESTIMATE = QColor(210, 60, 200)
_ESTIMATE_FILL = QColor(210, 60, 200, 70)
_SCALEBAR = QColor(255, 60, 60)
_TEMP = QColor(255, 255, 0)
_MEASURE = QColor(0, 220, 220)
_ANNOT = QColor(255, 210, 40)

_DRAW_TOOLS = None  # populated after Tool is defined


class Tool(Enum):
    VIEW = auto()          # hand / scroll (pan)
    ZOOM = auto()          # magnifier
    SCALEBAR = auto()
    DELETE_PORE = auto()
    EXCLUDE_PORE = auto()
    ADD_PORE_WAND = auto()   # magic-wand: click a hole to add it
    ADD_PORE_POLYGON = auto()  # click a polygon around a pore to add it
    ADJUST_TUBE = auto()    # trace to replace the sieve tube
    ADJUST_PLATE = auto()   # trace to replace the sieve plate
    ADJUST_INTACT = auto()  # trace the intact plate through a cut or overhang
    DRAW_OCCLUSION = auto()  # outline material lying over the plate
    DRAW_POLYGON = auto()
    DRAW_FREEHAND = auto()  # paintbrush
    DRAW_ELLIPSE = auto()
    DRAW_MAGNETIC = auto()
    MEASURE_LINE = auto()   # straight line
    MEASURE_POLYLINE = auto()  # segmented line
    MEASURE_ANGLE = auto()  # angle
    TEXT = auto()
    ARROW = auto()


# Tools that use the magnetic-lasso tracing interaction and emit region_completed.
_MAGNETIC_TOOLS = None  # set after class body


_DRAW_TOOLS = {Tool.DRAW_POLYGON, Tool.DRAW_FREEHAND, Tool.DRAW_ELLIPSE, Tool.DRAW_MAGNETIC}
_MAGNETIC_TOOLS = {Tool.DRAW_MAGNETIC}
# Polygon (click-vertices, double-click to close) is used by the polygon tool and
# the adjust-tube / adjust-plate tools (which set the region role directly).
_POLYGON_TOOLS = {Tool.DRAW_POLYGON, Tool.ADD_PORE_POLYGON, Tool.ADJUST_TUBE, Tool.ADJUST_PLATE,
                  Tool.ADJUST_INTACT, Tool.DRAW_OCCLUSION}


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
    pore_wand_requested = Signal(float, float)   # magic-wand add pore at (x, y)
    region_completed = Signal(list)          # [(x, y), ...] image-pixel polygon
    context_requested = Signal(float, float)  # right-click at (x, y), image pixels
    status = Signal(str)
    resized = Signal()                       # so overlaid ribbons can reposition

    def __init__(self, parent=None):
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self.setMouseTracking(True)

        self._pixmap_item: QGraphicsPixmapItem | None = None
        self._overlay_items: list = []
        self._annot_items: list = []                # persistent measurement/annotation items
        self.result: ImageAnalysisResult | None = None
        self.calibration = None                     # set by the main window for measurements
        self._user_zoomed = False
        self.tool = Tool.VIEW
        self.livewire = LiveWire()

        # transient drawing state
        self._start: QPointF | None = None
        self._temp_item = None
        self._poly_points: list[QPointF] = []       # polygon / freehand / measure vertices
        self._mag_points: list[tuple[float, float]] = []  # committed magnetic path
        self._mag_seeded = False
        self._measure_points: list[QPointF] = []    # polyline / angle vertices

        self.show_tubes = True
        self.show_plates = True
        self.show_pores = True
        self.show_labels = True
        # Per-pore k contribution overlay. Drawn as translucent fills so it never
        # reads as an annotation; pore outlines dim while it is on.
        self.show_contributions = False
        # Contribution band colours, highest first. Overridden from the params
        # panel, which persists the user's choice.
        self.band_colors = [QColor(c) for c in DEFAULT_BAND_COLORS]
        # Estimated-geometry layers: the reconstructed plate and the tilt readout.
        self.show_reconstruction = False
        self.show_tilt = False

    # ------------------------------------------------------------------ #
    def set_image(self, arr: np.ndarray, gray_for_livewire: np.ndarray | None = None) -> None:
        self._scene.clear()
        self._overlay_items.clear()
        self._annot_items.clear()
        self._temp_item = None
        self._pixmap_item = self._scene.addPixmap(_numpy_to_qpixmap(arr))
        self._scene.setSceneRect(self._pixmap_item.boundingRect())
        self.resetTransform()
        self._user_zoomed = False
        self.fitInView(self._pixmap_item, Qt.KeepAspectRatio)
        self.result = None
        if gray_for_livewire is not None:
            self.livewire.set_image(gray_for_livewire)

    def clear_image(self) -> None:
        """Show nothing: no image, no overlays, no annotations."""
        self._temp_item = None                      # the scene deletes it below
        self._scene.clear()
        self._overlay_items.clear()
        self._annot_items.clear()
        self._pixmap_item = None
        self.result = None
        self._start = None
        self._poly_points.clear()
        self._mag_points.clear()
        self._measure_points.clear()
        self._mag_seeded = False
        self.livewire.reset()

    # ---- what a document tab puts away and brings back ------------------ #
    def take_annotations(self) -> list:
        """Hand over the measurement and text annotations, off the scene.

        They are drawn straight on the scene and belong to no result, so a tab
        that is put away has to carry them itself; :meth:`put_annotations`
        brings them back.
        """
        self._reset_drawing()
        items = list(self._annot_items)
        for it in items:
            self._scene.removeItem(it)
        self._annot_items.clear()
        return items

    def put_annotations(self, items) -> None:
        for it in items or []:
            self._scene.addItem(it)
            self._annot_items.append(it)

    def view_state(self) -> tuple:
        """Zoom and scroll position, for :meth:`set_view_state`."""
        return (QTransform(self.transform()), self.horizontalScrollBar().value(),
                self.verticalScrollBar().value(), self._user_zoomed)

    def set_view_state(self, state) -> None:
        if not state:
            return
        transform, h, v, zoomed = state
        self.setTransform(transform)
        self.horizontalScrollBar().setValue(h)
        self.verticalScrollBar().setValue(v)
        self._user_zoomed = zoomed

    def set_tool(self, tool: Tool) -> None:
        self.tool = tool
        self._reset_drawing()
        self.setDragMode(QGraphicsView.ScrollHandDrag if tool == Tool.VIEW
                         else QGraphicsView.NoDrag)
        if tool == Tool.VIEW:
            self.setCursor(Qt.OpenHandCursor)
        elif tool == Tool.TEXT:
            self.setCursor(Qt.IBeamCursor)
        else:
            self.setCursor(Qt.CrossCursor)
        if tool in _HINTS:
            self.status.emit(_HINTS[tool])

    def _reset_drawing(self):
        self._poly_points.clear()
        self._mag_points.clear()
        self._measure_points.clear()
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
                if len(self.result.tubes) > 1 and len(t.polygon) >= 3:
                    # Several tubes: number them as the Results panel does.
                    top = min(t.polygon, key=lambda pt: pt[1])
                    self._add_label(f"Tube {t.id}", (top[0], top[1] - 18), _TUBE)
        if self.show_plates:
            for p in self.result.plates:
                # Material lying over the plate: a transparent red mask, with a
                # dashed edge while nobody has decided what to do about it.
                for o in getattr(p, "occlusions", []) or []:
                    if o.treatment == "dismissed" or len(o.polygon) < 3:
                        continue
                    self._add_filled_polygon(o.polygon, _OCCLUSION)
                    edge = self._pen(_OCCLUSION_EDGE, 2)
                    if o.treatment == "ask":
                        edge.setStyle(Qt.DashLine)
                    self._add_polygon(o.polygon, edge)
                self._add_polygon(p.polygon, self._pen(_PLATE, 2))
        # Fills go under the outlines so both stay readable.
        if self.show_reconstruction:
            self._render_reconstruction()
        if self.show_contributions:
            self._render_contributions()
        if self.show_pores:
            for pore in self.result.pores:
                color = _PORE_EXCLUDED if pore.excluded else _PORE
                # Dim the outlines under the heat fills, or the green competes
                # with the banding and neither reads cleanly.
                width = 1
                if self.show_contributions and not pore.excluded:
                    color = QColor(color)
                    color.setAlpha(90)
                self._add_polygon(pore.polygon, self._pen(color, width))
                if self.show_labels:
                    self._add_label(str(pore.id), pore.centroid_px)
        if self.show_tilt:
            self._render_tilt()

    def _render_reconstruction(self):
        """Shade the part of the plate that was estimated rather than measured.

        The cut end found on the plate is drawn as a solid line in the same
        colour, whether or not an estimate was made from it.

        The estimated intact outline is drawn dashed and the region between it and
        the measured plate is filled, so the amount being extrapolated is visible
        rather than buried in a number.
        """
        for pl in self.result.plates:
            rc = getattr(pl, "reconstruction", None)
            # The cut end the estimate went by, so it can be checked by eye.
            for line in getattr(pl, "cut_edges", None) or []:
                if len(line) < 2:
                    continue
                path = QPainterPath()
                path.moveTo(*line[0])
                for x, y in line[1:]:
                    path.lineTo(x, y)
                item = QGraphicsPathItem(path)
                item.setPen(self._pen(_ESTIMATE, 3))
                self._scene.addItem(item)
                self._overlay_items.append(item)
            if rc is None or not rc.ok or len(rc.reconstructed_polygon) < 3:
                continue
            recon = self._path(rc.reconstructed_polygon)
            missing = recon.subtracted(self._path(pl.polygon)) if len(pl.polygon) >= 3 else recon

            fill = QGraphicsPathItem(missing)
            fill.setPen(QPen(Qt.NoPen))
            fill.setBrush(QBrush(_ESTIMATE_FILL))
            self._scene.addItem(fill)
            self._overlay_items.append(fill)

            pen = self._pen(_ESTIMATE, 2)
            pen.setStyle(Qt.DashLine)
            edge = QGraphicsPathItem(recon)
            edge.setPen(pen)
            self._scene.addItem(edge)
            self._overlay_items.append(edge)

            if rc.visible_fraction is not None:
                self._add_label(f"{rc.visible_fraction * 100:.0f}% measured",
                                pl.centroid_px, _ESTIMATE)

    def _render_tilt(self):
        """Draw how the plate is inclined: hinge, foreshortening axis, and angle.

        The solid line is the hinge the plate is tipped about, along which nothing
        is foreshortened. The arrowed line is the direction lengths are compressed.
        The dashed outline is the plate as it would look face-on, which is exactly
        what the correction undoes.
        """
        for pl in self.result.plates:
            tl = getattr(pl, "tilt", None)
            if tl is None or not tl.ok or tl.cos_theta is None:
                continue
            cx, cy = pl.centroid_px
            # axis_deg is the compression direction; the hinge is perpendicular.
            comp = math.radians(tl.axis_deg or 0.0)
            hinge = comp + math.pi / 2.0
            span = max(30.0, 0.40 * self._poly_extent(pl.polygon))

            hp = self._pen(_ESTIMATE, 2)
            self._add_line(cx, cy, hinge, span, hp)
            cp = self._pen(_ESTIMATE, 2)
            cp.setStyle(Qt.DotLine)
            self._add_line(cx, cy, comp, span * tl.cos_theta, cp)

            # What the plate would look like rotated flat: stretch it back out
            # along the compression direction by 1/cos(theta).
            # Skipped when it would run outside the image: at large angles a
            # clipped outline crossing every edge is noise, and the axes and the
            # angle already say what the correction does.
            if len(pl.polygon) >= 3 and tl.cos_theta > 0:
                pts = self._stretch(pl.polygon, (cx, cy), comp, 1.0 / tl.cos_theta)
                rect = self._scene.sceneRect()
                if all(rect.contains(x, y) for x, y in pts):
                    pen = self._pen(_ESTIMATE, 1)
                    pen.setStyle(Qt.DashDotLine)
                    item = QGraphicsPathItem(self._path(pts))
                    item.setPen(pen)
                    self._scene.addItem(item)
                    self._overlay_items.append(item)

            self._add_label(f"{tl.theta_deg:.0f}°", (cx, cy), _ESTIMATE)

    @staticmethod
    def _stretch(pts, centre, direction: float, factor: float):
        """Scale a polygon by ``factor`` along ``direction``, about ``centre``."""
        cx, cy = centre
        ca, sa = math.cos(direction), math.sin(direction)
        out = []
        for x, y in pts:
            dx, dy = x - cx, y - cy
            along = dx * ca + dy * sa          # component along the direction
            across = -dx * sa + dy * ca        # component perpendicular to it
            along *= factor
            out.append((cx + along * ca - across * sa, cy + along * sa + across * ca))
        return out

    @staticmethod
    def _poly_extent(pts) -> float:
        if len(pts) < 2:
            return 0.0
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        return max(max(xs) - min(xs), max(ys) - min(ys))

    def _add_line(self, cx, cy, angle: float, half_len: float, pen: QPen):
        dx, dy = math.cos(angle) * half_len, math.sin(angle) * half_len
        path = QPainterPath()
        path.moveTo(cx - dx, cy - dy)
        path.lineTo(cx + dx, cy + dy)
        item = QGraphicsPathItem(path)
        item.setPen(pen)
        self._scene.addItem(item)
        self._overlay_items.append(item)

    def _path(self, pts) -> QPainterPath:
        path = QPainterPath()
        if len(pts) >= 3:
            path.moveTo(pts[0][0], pts[0][1])
            for x, y in pts[1:]:
                path.lineTo(x, y)
            path.closeSubpath()
        return path

    def _render_contributions(self):
        """Fill each pore by its contribution band. Silent when k was not computed."""
        for pore in self.result.pores:
            band = getattr(pore, "k_contribution_band", None)
            if band is None or not (1 <= band <= 3) or len(pore.polygon) < 3:
                continue
            color = QColor(self.band_colors[band - 1])
            color.setAlpha(_BAND_ALPHA)
            self._add_filled_polygon(pore.polygon, color)

    def _add_filled_polygon(self, pts, color: QColor):
        path = QPainterPath()
        path.moveTo(pts[0][0], pts[0][1])
        for x, y in pts[1:]:
            path.lineTo(x, y)
        path.closeSubpath()
        item = QGraphicsPathItem(path)
        item.setPen(QPen(Qt.NoPen))
        item.setBrush(QBrush(color))
        self._scene.addItem(item)
        self._overlay_items.append(item)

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

    def _add_label(self, text, centroid, color: QColor | None = None):
        item = QGraphicsSimpleTextItem(text)
        item.setBrush(QBrush(color or QColor(255, 255, 255)))
        item.setPos(centroid[0] + 2, centroid[1] + 2)
        item.setFlag(item.GraphicsItemFlag.ItemIgnoresTransformations, True)
        self._scene.addItem(item)
        self._overlay_items.append(item)

    # ------------------------------------------------------------------ #
    def wheelEvent(self, event):
        factor = 1.25 if event.angleDelta().y() > 0 else 1 / 1.25
        self.scale(factor, factor)
        self._user_zoomed = True

    def resizeEvent(self, event):
        super().resizeEvent(event)
        # Keep the image fit-to-view until the user zooms, so it fills the canvas
        # regardless of when the image was loaded relative to the window sizing.
        if self._pixmap_item is not None and not getattr(self, "_user_zoomed", False):
            self.fitInView(self._pixmap_item, Qt.KeepAspectRatio)
        self.resized.emit()

    def contextMenuEvent(self, event):
        """Right-click: let the main window offer what applies at that point."""
        if self._pixmap_item is None or self._poly_points or self._mag_points:
            return super().contextMenuEvent(event)
        pos = self.mapToScene(event.pos())
        self.context_requested.emit(pos.x(), pos.y())
        event.accept()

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

        if self.tool in (Tool.SCALEBAR, Tool.DRAW_ELLIPSE, Tool.DRAW_FREEHAND,
                         Tool.MEASURE_LINE, Tool.ARROW):
            self._start = pos
            if self.tool == Tool.DRAW_FREEHAND:
                self._poly_points = [pos]
            return
        if self.tool == Tool.ZOOM:
            mod = event.modifiers()
            factor = 1 / 1.4 if (mod & Qt.AltModifier) else 1.4
            self.scale(factor, factor)
            self.centerOn(pos)
            self._user_zoomed = True
            return
        if self.tool == Tool.TEXT:
            self._place_text(pos)
            return
        if self.tool == Tool.MEASURE_POLYLINE:
            self._measure_points.append(pos)
            self._refresh_temp_polygon(self._measure_points, closed=False)
            return
        if self.tool == Tool.MEASURE_ANGLE:
            self._measure_points.append(pos)
            if len(self._measure_points) >= 3:
                self._finish_angle()
            else:
                self._refresh_temp_polygon(self._measure_points, closed=False)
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
        if self.tool == Tool.ADD_PORE_WAND:
            self.pore_wand_requested.emit(pos.x(), pos.y())
            return
        if self.tool in _POLYGON_TOOLS:
            self._poly_points.append(pos)
            self._refresh_temp_polygon(self._poly_points)
            return
        if self.tool in _MAGNETIC_TOOLS:
            self._magnetic_click(pos)
            return
        return super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        pos = self.mapToScene(event.position().toPoint())
        self.status.emit(f"x={pos.x():.0f}, y={pos.y():.0f} px")

        if self._start is not None and self.tool in (Tool.SCALEBAR, Tool.MEASURE_LINE, Tool.ARROW):
            self._clear_temp_only()
            color = _SCALEBAR if self.tool == Tool.SCALEBAR else _TEMP
            self._temp_item = self._scene.addLine(self._start.x(), self._start.y(),
                                                  pos.x(), pos.y(), self._pen(color, 2))
            if self.tool == Tool.MEASURE_LINE:
                self.status.emit("Length: " + self._um(math.hypot(
                    pos.x() - self._start.x(), pos.y() - self._start.y())))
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
        elif self.tool in _MAGNETIC_TOOLS and self._mag_seeded:
            self._magnetic_preview(pos)
        return super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self._start is not None and event.button() == Qt.LeftButton:
            pos = self.mapToScene(event.position().toPoint())
            if self.tool == Tool.SCALEBAR:
                x1, y1 = self._start.x(), self._start.y()   # capture before clearing
                self._clear_temp()
                self.scalebar_drawn.emit(x1, y1, pos.x(), pos.y())
            elif self.tool == Tool.DRAW_ELLIPSE:
                self._emit_ellipse(self._start, pos)
                self._clear_temp()
            elif self.tool == Tool.DRAW_FREEHAND:
                self._start = None
                self._finish_current_polygon()
            elif self.tool == Tool.MEASURE_LINE:
                self._finish_measure_line(self._start, pos)
                self._clear_temp()
            elif self.tool == Tool.ARROW:
                self._finish_arrow(self._start, pos)
                self._clear_temp()
            return
        return super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event):
        if self.tool in _POLYGON_TOOLS:
            self._finish_current_polygon()
            return
        if self.tool in _MAGNETIC_TOOLS:
            self._magnetic_finish()
            return
        if self.tool == Tool.MEASURE_POLYLINE:
            self._finish_polyline()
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

    # ---- measurements & annotations (persistent scene items) ---- #
    def _um(self, length_px: float) -> str:
        if self.calibration is not None:
            return f"{length_px * self.calibration.um_per_px:.3f} µm"
        return f"{length_px:.0f} px (uncalibrated)"

    def _annot_label(self, text: str, at: QPointF, color=_MEASURE):
        item = QGraphicsSimpleTextItem(text)
        item.setBrush(QBrush(color))
        item.setPos(at.x() + 4, at.y() + 4)
        item.setFlag(item.GraphicsItemFlag.ItemIgnoresTransformations, True)
        self._scene.addItem(item)
        self._annot_items.append(item)

    def _annot_line(self, p0: QPointF, p1: QPointF, color):
        it = self._scene.addLine(p0.x(), p0.y(), p1.x(), p1.y(), self._pen(color, 2))
        self._annot_items.append(it)

    def _finish_measure_line(self, p0: QPointF, p1: QPointF):
        length = math.hypot(p1.x() - p0.x(), p1.y() - p0.y())
        if length < 1:
            return
        self._annot_line(p0, p1, _MEASURE)
        self._annot_label(self._um(length), QPointF((p0.x() + p1.x()) / 2, (p0.y() + p1.y()) / 2))
        self.status.emit("Line length: " + self._um(length))

    def _finish_polyline(self):
        pts = self._measure_points
        if len(pts) < 2:
            self._reset_drawing()
            return
        total = sum(math.hypot(pts[i + 1].x() - pts[i].x(), pts[i + 1].y() - pts[i].y())
                    for i in range(len(pts) - 1))
        for i in range(len(pts) - 1):
            self._annot_line(pts[i], pts[i + 1], _MEASURE)
        self._annot_label("Σ " + self._um(total), pts[-1])
        self.status.emit("Segmented length: " + self._um(total))
        self._reset_drawing()

    def _finish_angle(self):
        a, b, c = self._measure_points[:3]   # a = vertex
        v1 = (b.x() - a.x(), b.y() - a.y())
        v2 = (c.x() - a.x(), c.y() - a.y())
        n1 = math.hypot(*v1) or 1e-9
        n2 = math.hypot(*v2) or 1e-9
        cosang = max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)))
        deg = math.degrees(math.acos(cosang))
        self._annot_line(a, b, _MEASURE)
        self._annot_line(a, c, _MEASURE)
        self._annot_label(f"{deg:.1f}°", a)
        self.status.emit(f"Angle: {deg:.1f}°")
        self._reset_drawing()

    def _finish_arrow(self, p0: QPointF, p1: QPointF):
        if math.hypot(p1.x() - p0.x(), p1.y() - p0.y()) < 2:
            return
        self._annot_line(p0, p1, _ANNOT)
        ang = math.atan2(p1.y() - p0.y(), p1.x() - p0.x())
        size = 12.0
        for da in (math.radians(150), -math.radians(150)):
            hx = p1.x() + size * math.cos(ang + da)
            hy = p1.y() + size * math.sin(ang + da)
            self._annot_line(p1, QPointF(hx, hy), _ANNOT)

    def _place_text(self, pos: QPointF):
        from PySide6.QtWidgets import QInputDialog
        text, ok = QInputDialog.getText(self, "Text annotation", "Text:")
        if ok and text:
            self._annot_label(text, pos, _ANNOT)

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
    Tool.VIEW: "Hand: drag to pan, wheel to zoom.",
    Tool.ZOOM: "Magnifier: click to zoom in, Alt+click to zoom out.",
    Tool.SCALEBAR: "Scale bar: drag a line along the printed bar, then confirm its length.",
    Tool.DELETE_PORE: "Delete pore: click a pore to remove it.",
    Tool.EXCLUDE_PORE: "Toggle exclude: click a pore to include/exclude it.",
    Tool.ADD_PORE_WAND: "Add pore (magic wand): click a dark hole to add it.",
    Tool.ADD_PORE_POLYGON: "Add pore (polygon): click vertices around a pore, double-click to close.",
    Tool.ADJUST_TUBE: "Adjust tube: click vertices around the tube, double-click to close.",
    Tool.ADJUST_PLATE: "Adjust plate: click vertices around the plate, double-click to close.",
    Tool.ADJUST_INTACT: "Trace intact plate: outline the whole plate as it would be without the cut "
                        "or overhang; double-click to close.",
    Tool.DRAW_OCCLUSION: "Covered part: click vertices around the material lying over the plate, "
                         "double-click to close.",
    Tool.DRAW_POLYGON: "Polygon: click vertices, double-click to finish.",
    Tool.DRAW_FREEHAND: "Paintbrush: press and drag to trace, release to finish.",
    Tool.DRAW_ELLIPSE: "Ellipse: drag a box.",
    Tool.DRAW_MAGNETIC: "Magnetic lasso: click along the edge; double-click to close.",
    Tool.MEASURE_LINE: "Line: drag to measure a straight distance.",
    Tool.MEASURE_POLYLINE: "Segmented line: click points, double-click to total.",
    Tool.MEASURE_ANGLE: "Angle: click the vertex, then two arms.",
    Tool.TEXT: "Text: click to place a label.",
    Tool.ARROW: "Arrow: drag from tail to head.",
}
