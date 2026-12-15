"""Dialogs for choosing what a batch analyzes and how it is calibrated.

Two things a folder-only picker could not do, both raised by real use:

* A project's images are rarely one flat folder. They arrive as a few files
  here, two folders there, and more later. :class:`SourcePickerDialog` queues
  files and folders together in one place and shows how many images that
  resolves to before anything runs.
* Micrographs from some instruments carry no pixel-size metadata. The batch finds
  out up front and :class:`CalibrationPromptDialog` shows each affected image
  before anything is analyzed. The scale bar is drawn on that preview, because
  the bar's stated length can only be read off the image. One answer can be
  applied to the images that follow. The metadata route is not offered here,
  because the dialog only appears when there is no metadata to use.
"""

from __future__ import annotations

from pathlib import Path

import math

import numpy as np
from PySide6.QtCore import QPointF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGraphicsScene,
    QGraphicsView,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QRadioButton,
    QVBoxLayout,
    QWidget,
)

from ..core.calibration import calibration_from_scalebar, calibration_from_um_per_px
from ..core.imageio import SUPPORTED_SUFFIXES
from ..core.project import resolve_source_images
from ..core.units import SUPPORTED_UNITS

_IMAGE_FILTER = "Micrographs (" + " ".join(f"*{s}" for s in sorted(SUPPORTED_SUFFIXES)) + ")"


class SourcePickerDialog(QDialog):
    """Queue images and folders to analyze, from one place.

    Folders contribute their top-level images only (see
    :func:`~phloemetry.core.project.resolve_source_images`), so the count shown
    is exactly what will run.
    """

    def __init__(self, parent=None, *, title: str = "Choose images",
                 ok_label: str = "Analyze {n} image(s)", initial: list[dict] | None = None,
                 allow_empty: bool = False, empty_label: str | None = None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setModal(True)
        self.resize(560, 380)
        self._ok_label = ok_label
        self._allow_empty = allow_empty
        self._empty_label = empty_label

        lay = QVBoxLayout(self)
        hint = QLabel("Add individual images, whole folders, or both. A folder adds the "
                      "images directly inside it; add a subfolder separately if you want "
                      "its images too.")
        hint.setWordWrap(True)
        hint.setStyleSheet("color:#8A94A6;")
        lay.addWidget(hint)

        self._list = QListWidget()
        self._list.setSelectionMode(QListWidget.ExtendedSelection)
        lay.addWidget(self._list, 1)

        btns = QHBoxLayout()
        self._add_files = QPushButton("Add images…")
        self._add_files.clicked.connect(self._pick_files)
        self._add_folder = QPushButton("Add folder…")
        self._add_folder.clicked.connect(self._pick_folder)
        self._remove = QPushButton("Remove selected")
        self._remove.clicked.connect(self._remove_selected)
        for b in (self._add_files, self._add_folder, self._remove):
            btns.addWidget(b)
        btns.addStretch(1)
        lay.addLayout(btns)

        self._count = QLabel()
        self._count.setStyleSheet("font-weight:600;")
        lay.addWidget(self._count)

        self._buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self._buttons.accepted.connect(self.accept)
        self._buttons.rejected.connect(self.reject)
        lay.addWidget(self._buttons)

        self._entries: list[dict] = []
        for e in initial or []:
            self._append(e["kind"], e["path"])
        self._refresh()

    # ---- model ---- #
    def _append(self, kind: str, path: str) -> None:
        key = (kind, str(Path(path).resolve()))
        if any((e["kind"], str(Path(e["path"]).resolve())) == key for e in self._entries):
            return
        self._entries.append({"kind": kind, "path": str(Path(path))})
        glyph = "📁" if kind == "folder" else "🖼"
        item = QListWidgetItem(f"{glyph}  {path}")
        item.setData(Qt.UserRole, len(self._entries) - 1)
        self._list.addItem(item)

    def add_paths(self, paths, kind: str) -> None:
        """Programmatic add, so the picker can be driven without native dialogs."""
        for p in paths:
            self._append(kind, str(p))
        self._refresh()

    def sources(self) -> list[dict]:
        return [dict(e) for e in self._entries]

    def images(self) -> list[Path]:
        return resolve_source_images(self._entries)

    # ---- actions ---- #
    def _pick_files(self):
        files, _ = QFileDialog.getOpenFileNames(self, "Add images", "", _IMAGE_FILTER)
        if files:
            self.add_paths(files, "file")

    def _pick_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Add a folder of images")
        if folder:
            self.add_paths([folder], "folder")

    def _remove_selected(self):
        rows = sorted({self._list.row(i) for i in self._list.selectedItems()}, reverse=True)
        for r in rows:
            self._list.takeItem(r)
            del self._entries[r]
        self._refresh()

    def _refresh(self):
        n = len(self.images())
        n_src = len(self._entries)
        self._count.setText(
            f"{n} image(s) from {n_src} source(s)" if n_src else "Nothing added yet")
        ok = self._buttons.button(QDialogButtonBox.Ok)
        if n == 0 and self._allow_empty and self._empty_label:
            ok.setText(self._empty_label)
        else:
            ok.setText(self._ok_label.format(n=n))
        ok.setEnabled(n > 0 or self._allow_empty)


#: A drawn bar shorter than this many pixels is a slip of the mouse, not a bar.
MIN_BAR_PX = 3.0
_BAR_COLOR = QColor(255, 60, 60)


class ScaleBarView(QGraphicsView):
    """A preview of one image on which a single line, the scale bar, is dragged.

    Left-drag draws the line (Shift keeps it level or upright), the wheel zooms
    about the pointer and a right- or middle-drag moves the image. Coordinates
    are pixels of the whole image, databar included, since that is where the
    bar is printed.
    """

    bar_changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self.setRenderHint(QPainter.SmoothPixmapTransform, True)
        self.setRenderHint(QPainter.Antialiasing, True)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.AnchorViewCenter)
        self.setFrameShape(QFrame.StyledPanel)
        self.setBackgroundBrush(QColor("#1A1F27"))
        self.setCursor(Qt.CrossCursor)
        self.setMinimumSize(520, 400)
        self._pixmap_item = None
        self._line = None
        self._caps: list = []
        self._bar = None                    # ((x1, y1), (x2, y2)) or None
        self._start = None
        self._pan_from = None
        self._zoomed = False

    # ---- content ---- #
    def set_image(self, gray) -> None:
        """Show ``gray`` (uint8, H x W or H x W x 3); ``None`` clears the view."""
        self._scene.clear()
        self._pixmap_item = self._line = None
        self._caps = []
        self._bar = self._start = None
        self._zoomed = False
        if gray is None:
            return
        a = np.ascontiguousarray(gray)
        if a.ndim == 2:
            h, w = a.shape
            img = QImage(a.data, w, h, w, QImage.Format_Grayscale8)
        else:
            h, w, _ = a.shape
            img = QImage(a.data, w, h, 3 * w, QImage.Format_RGB888)
        self._pixmap_item = self._scene.addPixmap(QPixmap.fromImage(img.copy()))
        self._scene.setSceneRect(0, 0, w, h)
        self.fit()

    def has_image(self) -> bool:
        return self._pixmap_item is not None

    def fit(self) -> None:
        if self._pixmap_item is not None:
            self.resetTransform()
            self.fitInView(self._scene.sceneRect(), Qt.KeepAspectRatio)
            self._zoomed = False

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if not self._zoomed:
            self.fit()

    # ---- the bar ---- #
    def bar(self):
        """The drawn bar as ``((x1, y1), (x2, y2))``, or ``None``."""
        return self._bar

    def bar_length_px(self) -> float:
        if self._bar is None:
            return 0.0
        (x1, y1), (x2, y2) = self._bar
        return math.hypot(x2 - x1, y2 - y1)

    def set_bar(self, p1, p2) -> None:
        """Place the bar; ``set_bar(None, None)`` removes it."""
        self._bar = None if p1 is None or p2 is None else (
            (float(p1[0]), float(p1[1])), (float(p2[0]), float(p2[1])))
        self._draw_line(self._bar)
        self.bar_changed.emit()

    def _draw_line(self, bar) -> None:
        for item in [self._line, *self._caps]:
            if item is not None:
                self._scene.removeItem(item)
        self._line, self._caps = None, []
        if bar is None or self._pixmap_item is None:
            return
        (x1, y1), (x2, y2) = bar
        pen = QPen(_BAR_COLOR, 2)
        pen.setCosmetic(True)               # two screen pixels at any zoom
        self._line = self._scene.addLine(x1, y1, x2, y2, pen)
        # End ticks, so the two ends can be set against the ends of the bar.
        length = math.hypot(x2 - x1, y2 - y1)
        if length > 0:
            scale = self.transform().m11() or 1.0
            half = 7.0 / scale
            nx, ny = -(y2 - y1) / length * half, (x2 - x1) / length * half
            for x, y in ((x1, y1), (x2, y2)):
                self._caps.append(self._scene.addLine(x - nx, y - ny, x + nx, y + ny, pen))

    def _scene_pos(self, event) -> QPointF:
        pos = self.mapToScene(event.position().toPoint())
        r = self._scene.sceneRect()
        return QPointF(min(max(pos.x(), r.left()), r.right()),
                       min(max(pos.y(), r.top()), r.bottom()))

    @staticmethod
    def _constrained(start: QPointF, pos: QPointF, event) -> QPointF:
        if event.modifiers() & Qt.ShiftModifier:
            if abs(pos.x() - start.x()) >= abs(pos.y() - start.y()):
                return QPointF(pos.x(), start.y())
            return QPointF(start.x(), pos.y())
        return pos

    def mousePressEvent(self, event):
        if self._pixmap_item is None:
            return super().mousePressEvent(event)
        if event.button() == Qt.LeftButton:
            self._start = self._scene_pos(event)
        elif event.button() in (Qt.RightButton, Qt.MiddleButton):
            self._pan_from = event.position().toPoint()
            self.setCursor(Qt.ClosedHandCursor)

    def mouseMoveEvent(self, event):
        if self._start is not None:
            pos = self._constrained(self._start, self._scene_pos(event), event)
            self._draw_line(((self._start.x(), self._start.y()), (pos.x(), pos.y())))
        elif self._pan_from is not None:
            now = event.position().toPoint()
            d = now - self._pan_from
            self._pan_from = now
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - d.x())
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() - d.y())
        else:
            super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton and self._start is not None:
            start, self._start = self._start, None
            pos = self._constrained(start, self._scene_pos(event), event)
            if math.hypot(pos.x() - start.x(), pos.y() - start.y()) >= MIN_BAR_PX:
                self.set_bar((start.x(), start.y()), (pos.x(), pos.y()))
            else:
                self._draw_line(self._bar)          # a click: keep what was there
        elif event.button() in (Qt.RightButton, Qt.MiddleButton) and self._pan_from is not None:
            self._pan_from = None
            self.setCursor(Qt.CrossCursor)
        else:
            super().mouseReleaseEvent(event)

    def wheelEvent(self, event):
        if self._pixmap_item is None:
            return
        factor = 1.25 if event.angleDelta().y() > 0 else 1 / 1.25
        self.scale(factor, factor)
        self._zoomed = True
        self._draw_line(self._bar)                  # end ticks keep their screen size


def _preview_of(path) -> np.ndarray:
    from ..core.imageio import load_image
    return load_image(path).gray


class CalibrationPromptDialog(QDialog):
    """Calibrate the images of a batch that carry no pixel-size metadata.

    Each such image is shown in turn, before anything is analyzed. The user
    draws along its printed scale bar and states the bar's length, or types the
    pixel size, or leaves the image out. One answer can be applied to the
    images that follow. Accepting on the last image starts the batch;
    rejecting the dialog cancels the whole batch, which is a real choice and is
    labelled as one. The answers are read with :meth:`calibrations` and
    :meth:`skipped`.

    ``preview`` maps a path to the pixels to show (the whole image, databar
    included). It exists so the dialog can be driven without files.
    """

    def __init__(self, parent=None, *, files, default_um_per_px: float | None = None,
                 default_length: float = 10.0, default_unit: str = "um", preview=None):
        super().__init__(parent)
        self.setWindowTitle("Images without calibration")
        self.setModal(True)
        self._files = [Path(f) for f in files]
        self._preview = preview or _preview_of
        self._index = 0
        # One answer per image, filled in as the user goes: mode, bar, length,
        # unit, um_per_px. ``None`` until the image has been visited.
        self._answers: list = [None] * len(self._files)
        self._carry = {"mode": "scalebar", "length": float(default_length),
                       "unit": default_unit if default_unit in SUPPORTED_UNITS else "um",
                       "um_per_px": float(default_um_per_px) if default_um_per_px else 0.05}
        self._loading = False

        outer = QHBoxLayout(self)
        self.view = ScaleBarView()
        outer.addWidget(self.view, 1)

        side = QVBoxLayout()
        side.setSpacing(8)
        holder = QWidget()
        holder.setLayout(side)
        holder.setFixedWidth(330)
        outer.addWidget(holder, 0)

        self._title = QLabel()
        self._title.setWordWrap(True)
        self._title.setTextFormat(Qt.RichText)
        side.addWidget(self._title)
        why = QLabel("This image carries no pixel-size metadata, so the app cannot tell "
                     "how large a pixel is.")
        why.setWordWrap(True)
        side.addWidget(why)

        # Scale bar.
        self._r_bar = QRadioButton("Draw the scale bar")
        side.addWidget(self._r_bar)
        self._bar_hint = QLabel("Drag a line along the printed bar, end to end. Scroll to "
                                "zoom in on it, right-drag to move the image, hold Shift "
                                "to keep the line level.")
        self._bar_hint.setWordWrap(True)
        self._bar_hint.setStyleSheet("color:#8A94A6;")
        self._bar_hint.setContentsMargins(24, 0, 0, 0)
        side.addWidget(self._bar_hint)
        self._length_label = QLabel("Length printed at the bar")
        self._length_label.setContentsMargins(24, 2, 0, 0)
        side.addWidget(self._length_label)
        self._length = QDoubleSpinBox()
        self._length.setRange(1e-6, 1e9)
        self._length.setDecimals(3)
        self._unit = QComboBox()
        self._unit.addItems(list(SUPPORTED_UNITS))
        self._unit.setMinimumWidth(84)      # room for the unit and its arrow
        row = QHBoxLayout()
        row.setContentsMargins(24, 0, 0, 0)
        row.addWidget(self._length, 1)
        row.addWidget(self._unit, 0)
        side.addLayout(row)
        self._readout = QLabel()
        self._readout.setWordWrap(True)
        self._readout.setContentsMargins(24, 0, 0, 0)
        side.addWidget(self._readout)
        self._fit = QPushButton("Show the whole image")
        self._fit.setAutoDefault(False)
        self._fit.clicked.connect(self.view.fit)
        fit_row = QHBoxLayout()
        fit_row.setContentsMargins(24, 0, 0, 4)
        fit_row.addWidget(self._fit)
        fit_row.addStretch(1)
        side.addLayout(fit_row)

        # Manual µm/px.
        self._r_manual = QRadioButton("Enter the pixel size")
        side.addWidget(self._r_manual)
        mform = QFormLayout()
        mform.setContentsMargins(24, 0, 0, 4)
        self._um = QDoubleSpinBox()
        self._um.setRange(1e-6, 1e4)
        self._um.setDecimals(6)
        self._um.setSuffix(" µm / px")
        mform.addRow(self._um)
        side.addLayout(mform)

        # Skip.
        self._r_skip = QRadioButton("Leave this image out of the analysis")
        side.addWidget(self._r_skip)

        self._apply_rest = QCheckBox()
        side.addWidget(self._apply_rest)
        side.addStretch(1)

        buttons = QDialogButtonBox()
        self._back = buttons.addButton("Back", QDialogButtonBox.ActionRole)
        self._ok = buttons.addButton("Next image", QDialogButtonBox.ActionRole)
        cancel = buttons.addButton("Cancel the analysis", QDialogButtonBox.RejectRole)
        self._back.clicked.connect(self.back)
        self._ok.clicked.connect(self.next)
        buttons.rejected.connect(self.reject)
        for b in (self._back, cancel):
            b.setAutoDefault(False)
        self._ok.setDefault(True)
        side.addWidget(buttons)

        for r in (self._r_manual, self._r_bar, self._r_skip):
            r.toggled.connect(self._sync)
        self._apply_rest.toggled.connect(self._sync)
        self._length.valueChanged.connect(self._sync)
        self._unit.currentTextChanged.connect(self._sync)
        self.view.bar_changed.connect(self._sync)
        self.resize(1040, 640)
        self._show(0)

    # ---- one image at a time ---- #
    def _show(self, index: int) -> None:
        self._index = index
        f = self._files[index]
        n = len(self._files)
        self._title.setText(f"Image {index + 1} of {n}<br><b>{f.name}</b>")
        try:
            pixels = self._preview(f)
        except Exception:                       # noqa: BLE001 - unreadable image
            pixels = None
        a = self._answers[index] or dict(self._carry, bar=None)
        if pixels is None and a["mode"] == "scalebar":
            a["mode"] = "manual"                # no preview: nothing to draw on
        self._loading = True
        try:
            self.view.set_image(pixels)
            self._r_bar.setEnabled(pixels is not None)
            {"scalebar": self._r_bar, "manual": self._r_manual,
             "skip": self._r_skip}[a["mode"]].setChecked(True)
            self._length.setValue(a["length"])
            self._unit.setCurrentText(a["unit"])
            self._um.setValue(a["um_per_px"])
            if a.get("bar") and pixels is not None:
                self.view.set_bar(*a["bar"])
            rest = n - index - 1
            self._apply_rest.setChecked(False)
            self._apply_rest.setVisible(rest > 0)
            self._apply_rest.setText(
                f"Use this for the {rest} image{'s' if rest != 1 else ''} that "
                f"follow{'' if rest != 1 else 's'} as well")
        finally:
            self._loading = False
        self._sync()

    def _answer(self) -> dict:
        mode = "scalebar" if self._r_bar.isChecked() else (
            "manual" if self._r_manual.isChecked() else "skip")
        return {"mode": mode, "bar": self.view.bar(),
                "length": float(self._length.value()), "unit": self._unit.currentText(),
                "um_per_px": float(self._um.value())}

    def _ready(self) -> bool:
        """Whether the image on screen has a usable answer."""
        return not self._r_bar.isChecked() or self.view.bar_length_px() >= MIN_BAR_PX

    def _sync(self, *_):
        if self._loading:
            return
        bar_mode = self._r_bar.isChecked()
        for w in (self._length, self._unit, self._length_label, self._bar_hint,
                  self._readout, self._fit):
            w.setEnabled(bar_mode)
        self._um.setEnabled(self._r_manual.isChecked())
        length_px = self.view.bar_length_px()
        if length_px >= MIN_BAR_PX:
            cal = calibration_from_scalebar(*self.view.bar(), self._length.value(),
                                            self._unit.currentText())
            self._readout.setText(f"Bar drawn: {length_px:.1f} px, which gives "
                                  f"<b>{cal.um_per_px_x:.5g} µm per pixel</b>.")
        elif not self.view.has_image():
            self._readout.setText("This image could not be shown, so its bar cannot be "
                                  "drawn here.")
        else:
            self._readout.setText("No bar drawn yet.")
        last = self._index == len(self._files) - 1 or (
            self._apply_rest.isChecked() and not self._apply_rest.isHidden())
        self._ok.setText("Start the analysis" if last else "Next image")
        self._ok.setEnabled(self._ready())
        self._back.setEnabled(self._index > 0)

    def next(self) -> None:
        """Keep the answer for the image on screen and move on, or finish."""
        if not self._ready():
            return
        a = self._answer()
        self._answers[self._index] = a
        self._carry = {k: a[k] for k in ("mode", "length", "unit", "um_per_px")}
        rest = range(self._index + 1, len(self._files))
        if self._apply_rest.isChecked() and not self._apply_rest.isHidden():
            # The same pixel size, not the same line: the later images are not
            # on screen, and the bar found here says how large their pixels are.
            for i in rest:
                self._answers[i] = dict(a)
            self.accept()
        elif self._index == len(self._files) - 1:
            self.accept()
        else:
            self._show(self._index + 1)

    def back(self) -> None:
        if self._index > 0:
            self._answers[self._index] = self._answer()
            self._show(self._index - 1)

    # ---- the outcome ---- #
    def calibrations(self) -> dict:
        """``{str(path): Calibration}`` for every image that was not left out."""
        out = {}
        for f, a in zip(self._files, self._answers):
            if a is None or a["mode"] == "skip":
                continue
            if a["mode"] == "scalebar":
                out[str(f)] = calibration_from_scalebar(*a["bar"], a["length"], a["unit"])
            else:
                out[str(f)] = calibration_from_um_per_px(a["um_per_px"])
        return out

    def skipped(self) -> set:
        """Paths (as strings) of the images to leave out of the batch."""
        return {str(f) for f, a in zip(self._files, self._answers)
                if a is None or a["mode"] == "skip"}

    def last_scalebar(self) -> tuple | None:
        """``(length, unit)`` of the last bar stated, for the side panel to remember."""
        for a in reversed(self._answers):
            if a is not None and a["mode"] == "scalebar":
                return a["length"], a["unit"]
        return None
