"""Main application window: orchestrates canvas, panels, and the analysis core.

The window owns the current :class:`LoadedImage`, :class:`Calibration`, and
:class:`ImageAnalysisResult`. All detection and measurement go through
:mod:`phloemetry.core`; the window only wires user intent (from the canvas and
panels) to core calls and applies the results back to the view.

Manual corrections (add / delete / re-draw / toggle-exclude) mutate the current
result in place, marking edited items with ``MeasurementSource.MANUAL`` or
``CORRECTED`` so they can later be exported as ground truth for model training.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QActionGroup
from PySide6.QtWidgets import (
    QApplication,
    QDockWidget,
    QFileDialog,
    QMainWindow,
    QMessageBox,
    QTabWidget,
    QToolBar,
)

from ..core import (
    Project,
    UncalibratedError,
    analyze_array,
    calibration_from_scalebar,
    calibration_from_um_per_px,
    export_all,
    export_batch,
    load_image,
)
from ..core import measure as measure_ops
from ..core import stats as stats_ops
from ..core.imageio import SUPPORTED_SUFFIXES, LoadedImage
from ..core.pipeline import analyze_file
from ..core.schema import (
    Calibration,
    CalibrationSource,
    ImageAnalysisResult,
    MeasurementSource,
    PlateMeasurement,
    PoreMeasurement,
    TubeMeasurement,
)
from .canvas import MicrographCanvas, Tool
from .widgets import CalibrationPanel, ParamsPanel, ResultsPanel

_IMAGE_FILTER = "Micrographs (*.tif *.tiff *.png *.jpg *.jpeg *.bmp)"


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Phloemetry — SEM sieve tube / plate morphometry")
        self.resize(1400, 900)

        self.loaded: LoadedImage | None = None
        self.calibration: Calibration | None = None
        self.result: ImageAnalysisResult | None = None
        self.project: Project | None = None

        self.canvas = MicrographCanvas(self)
        self.setCentralWidget(self.canvas)

        self.cal_panel = CalibrationPanel()
        self.params_panel = ParamsPanel()
        self.results_panel = ResultsPanel()
        self._build_docks()
        self._build_menu_and_toolbars()
        self._connect_signals()
        self.statusBar().showMessage("Open a micrograph to begin.")

    # ------------------------------------------------------------------ #
    def _build_docks(self):
        tabs = QTabWidget()
        tabs.addTab(self.cal_panel, "Calibration")
        tabs.addTab(self.params_panel, "Analysis")
        dock = QDockWidget("Setup", self)
        dock.setWidget(tabs)
        dock.setAllowedAreas(Qt.RightDockWidgetArea | Qt.LeftDockWidgetArea)
        self.addDockWidget(Qt.RightDockWidgetArea, dock)

        rdock = QDockWidget("Results", self)
        rdock.setWidget(self.results_panel)
        self.addDockWidget(Qt.RightDockWidgetArea, rdock)

    def _build_menu_and_toolbars(self):
        m = self.menuBar()
        filemenu = m.addMenu("&File")
        self._act("Open image…", filemenu, self.open_image, "Ctrl+O")
        self._act("Batch analyze folder…", filemenu, self.batch_analyze, "Ctrl+B")
        filemenu.addSeparator()
        self._act("Open/attach project…", filemenu, self.open_project)
        self._act("Save to project", filemenu, self.save_to_project, "Ctrl+S")
        filemenu.addSeparator()
        self._act("Export results…", filemenu, self.export_results, "Ctrl+E")
        filemenu.addSeparator()
        self._act("Quit", filemenu, self.close, "Ctrl+Q")

        # Tool toolbar (mutually exclusive editing tools).
        tb = QToolBar("Tools", self)
        tb.setMovable(False)
        self.addToolBar(tb)
        self._tool_group = QActionGroup(self)
        self._tool_group.setExclusive(True)
        self._tool_actions: dict[Tool, QAction] = {}
        for label, tool in [
            ("View/Pan", Tool.VIEW),
            ("Scale bar", Tool.SCALEBAR),
            ("Add pore", Tool.ADD_PORE),
            ("Delete pore", Tool.DELETE_PORE),
            ("Toggle exclude", Tool.EXCLUDE_PORE),
            ("Draw tube", Tool.DRAW_TUBE),
            ("Draw plate", Tool.DRAW_PLATE),
        ]:
            act = QAction(label, self, checkable=True)
            act.triggered.connect(lambda _=False, t=tool: self.canvas.set_tool(t))
            self._tool_group.addAction(act)
            tb.addAction(act)
            self._tool_actions[tool] = act
        self._tool_actions[Tool.VIEW].setChecked(True)

        tb.addSeparator()
        self._act("Analyze", tb, self.run_analysis)

        # View toggles.
        vb = QToolBar("Layers", self)
        self.addToolBar(vb)
        for label, attr in [("Tubes", "show_tubes"), ("Plates", "show_plates"),
                            ("Pores", "show_pores"), ("Labels", "show_labels")]:
            a = QAction(label, self, checkable=True)
            a.setChecked(True)
            a.triggered.connect(lambda checked, at=attr: self._toggle_layer(at, checked))
            vb.addAction(a)

    def _act(self, text, target, slot, shortcut=None):
        act = QAction(text, self)
        if shortcut:
            act.setShortcut(shortcut)
        act.triggered.connect(slot)
        (target.addAction(act) if isinstance(target, (QToolBar,)) else target.addAction(act))
        return act

    def _connect_signals(self):
        self.cal_panel.scalebar_tool_requested.connect(
            lambda: self._activate_tool(Tool.SCALEBAR))
        self.cal_panel.manual_um_per_px_applied.connect(self._apply_manual_calibration)
        self.cal_panel.use_metadata_requested.connect(self._apply_metadata_calibration)
        self.params_panel.analyze_requested.connect(self.run_analysis)

        self.canvas.scalebar_drawn.connect(self._on_scalebar_drawn)
        self.canvas.pore_delete_requested.connect(self._delete_pore)
        self.canvas.pore_toggle_requested.connect(self._toggle_pore)
        self.canvas.pore_added.connect(self._add_pore)
        self.canvas.region_drawn.connect(self._region_drawn)
        self.canvas.status.connect(lambda s: self.statusBar().showMessage(s))

    def _activate_tool(self, tool: Tool):
        self._tool_actions[tool].setChecked(True)
        self.canvas.set_tool(tool)

    def _toggle_layer(self, attr: str, checked: bool):
        setattr(self.canvas, attr, checked)
        self.canvas.render_overlays()

    # ------------------------------------------------------------------ #
    # File / calibration
    # ------------------------------------------------------------------ #
    def open_image(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open micrograph", "", _IMAGE_FILTER)
        if not path:
            return
        self._load_path(path)

    def _load_path(self, path: str):
        try:
            self.loaded = load_image(path)
        except Exception as e:
            QMessageBox.critical(self, "Load failed", f"{type(e).__name__}: {e}")
            return
        self.result = None
        self.calibration = None
        base = self.loaded.rgb if self.loaded.rgb is not None else self.loaded.gray
        self.canvas.set_image(base)
        self.results_panel.set_result(None)

        # Prefer a previously saved project calibration, else embedded metadata.
        cal = None
        if self.project is not None:
            cal = self.project.get_calibration(self.loaded.sha1)
        if cal is None:
            cal = self.loaded.suggested_calibration
        if cal is not None:
            self.calibration = cal
        self.cal_panel.show_calibration(self.calibration)
        meta = self.loaded.suggested_calibration
        self.cal_panel.set_metadata_available(
            meta is not None, f"{meta.um_per_px:.5g} µm/px" if meta else "")
        self.setWindowTitle(f"Phloemetry — {Path(path).name}")
        msg = "; ".join(self.loaded.warnings) or "Image loaded."
        self.statusBar().showMessage(msg)

    def _on_scalebar_drawn(self, x1, y1, x2, y2):
        cal = calibration_from_scalebar(
            (x1, y1), (x2, y2),
            self.cal_panel.scalebar_length(), self.cal_panel.scalebar_unit())
        self.calibration = cal
        self.cal_panel.show_calibration(cal)
        self._activate_tool(Tool.VIEW)
        self.statusBar().showMessage(cal.notes)

    def _apply_manual_calibration(self, um_per_px: float):
        self.calibration = calibration_from_um_per_px(um_per_px)
        self.cal_panel.show_calibration(self.calibration)

    def _apply_metadata_calibration(self):
        if self.loaded and self.loaded.suggested_calibration:
            self.calibration = self.loaded.suggested_calibration
            self.cal_panel.show_calibration(self.calibration)

    # ------------------------------------------------------------------ #
    # Analysis
    # ------------------------------------------------------------------ #
    def run_analysis(self):
        if self.loaded is None:
            QMessageBox.information(self, "No image", "Open a micrograph first.")
            return
        if self.calibration is None:
            QMessageBox.information(
                self, "Not calibrated",
                "Calibrate first: draw the scale bar, enter µm/px, or use metadata.")
            return
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            self.result = analyze_array(self.loaded, self.calibration, self.params_panel.params())
        except UncalibratedError as e:
            QMessageBox.information(self, "Not calibrated", str(e))
            return
        except Exception as e:
            QMessageBox.critical(self, "Analysis failed", f"{type(e).__name__}: {e}")
            return
        finally:
            QApplication.restoreOverrideCursor()
        self.canvas.render_overlays(self.result)
        self.results_panel.set_result(self.result)
        self.statusBar().showMessage(
            f"Analyzed: {self.result.image_stats.count} pores across "
            f"{len(self.result.plates)} plate(s).")

    # ------------------------------------------------------------------ #
    # Manual corrections (become training ground truth)
    # ------------------------------------------------------------------ #
    def _require_result(self) -> bool:
        if self.result is None:
            QMessageBox.information(self, "Analyze first", "Run an analysis before editing.")
            return False
        return True

    def _delete_pore(self, pore_id: int):
        if not self._require_result():
            return
        self.result.pores = [p for p in self.result.pores if p.id != pore_id]
        for pl in self.result.plates:
            if pore_id in pl.pore_ids:
                pl.pore_ids.remove(pore_id)
        self._recompute_and_refresh()

    def _toggle_pore(self, pore_id: int):
        if not self._require_result():
            return
        for p in self.result.pores:
            if p.id == pore_id:
                p.excluded = not p.excluded
                p.exclude_reason = "manually excluded" if p.excluded else ""
                if p.source == MeasurementSource.AUTO:
                    p.source = MeasurementSource.CORRECTED
                break
        self._recompute_and_refresh()

    def _add_pore(self, polygon):
        if not self._require_result():
            return
        h, w = self.loaded.analysis_gray().shape
        mask = measure_ops.polygon_to_mask(polygon, (h, w))
        meas = measure_ops.measure_mask(mask, self.calibration)
        if meas is None:
            return
        new_id = (max((p.id for p in self.result.pores), default=0) + 1)
        plate_id = self._plate_containing(meas.centroid_px)
        pore = PoreMeasurement(
            id=new_id, area_um2=meas.area_um2, area_px=meas.area_px,
            perimeter_um=meas.perimeter_um,
            equivalent_diameter_um=meas.equivalent_diameter_um,
            centroid_px=meas.centroid_px, eccentricity=meas.eccentricity,
            solidity=meas.solidity, edge_touching=meas.edge_touching,
            source=MeasurementSource.MANUAL, polygon=meas.polygon, plate_id=plate_id)
        self.result.pores.append(pore)
        if plate_id is not None:
            for pl in self.result.plates:
                if pl.id == plate_id:
                    pl.pore_ids.append(new_id)
        self._recompute_and_refresh()
        self._activate_tool(Tool.VIEW)

    def _region_drawn(self, kind: str, polygon):
        if not self._require_result():
            return
        h, w = self.loaded.analysis_gray().shape
        mask = measure_ops.polygon_to_mask(polygon, (h, w))
        meas = measure_ops.measure_mask(mask, self.calibration)
        if meas is None:
            return
        if kind == "tube":
            new_id = (max((t.id for t in self.result.tubes), default=0) + 1)
            self.result.tubes.append(TubeMeasurement(
                id=new_id, area_um2=meas.area_um2, perimeter_um=meas.perimeter_um,
                equivalent_diameter_um=meas.equivalent_diameter_um,
                centroid_px=meas.centroid_px, edge_touching=meas.edge_touching,
                source=MeasurementSource.MANUAL, polygon=meas.polygon))
        else:
            new_id = (max((pl.id for pl in self.result.plates), default=0) + 1)
            self.result.plates.append(PlateMeasurement(
                id=new_id, area_um2=meas.area_um2, perimeter_um=meas.perimeter_um,
                centroid_px=meas.centroid_px, source=MeasurementSource.MANUAL,
                polygon=meas.polygon))
        self._recompute_and_refresh()
        self._activate_tool(Tool.VIEW)

    def _plate_containing(self, point) -> int | None:
        for pl in self.result.plates:
            if len(pl.polygon) >= 3:
                contour = np.array([[int(x), int(y)] for x, y in pl.polygon], dtype=np.int32)
                if cv2.pointPolygonTest(contour, (float(point[0]), float(point[1])), False) >= 0:
                    return pl.id
        return None

    def _recompute_and_refresh(self):
        # Recompute per-plate stats and the image-level aggregate from current pores.
        by_plate: dict[int, list[PoreMeasurement]] = {}
        for p in self.result.pores:
            by_plate.setdefault(p.plate_id, []).append(p)
        for pl in self.result.plates:
            pl.stats = stats_ops.compute_pore_stats(by_plate.get(pl.id, []))
            pl.pore_ids = [p.id for p in by_plate.get(pl.id, [])]
        self.result.image_stats = stats_ops.compute_pore_stats(self.result.pores)
        self.canvas.render_overlays(self.result)
        self.results_panel.set_result(self.result)

    # ------------------------------------------------------------------ #
    # Project / export / batch
    # ------------------------------------------------------------------ #
    def open_project(self):
        path = QFileDialog.getExistingDirectory(self, "Choose or create a project folder")
        if not path:
            return
        try:
            self.project = (Project.open(path) if (Path(path) / "project.json").exists()
                            else Project.create(path))
        except Exception as e:
            QMessageBox.critical(self, "Project error", str(e))
            return
        self.statusBar().showMessage(f"Project attached: {path}")

    def save_to_project(self):
        if self.result is None or self.loaded is None:
            QMessageBox.information(self, "Nothing to save", "Analyze an image first.")
            return
        if self.project is None:
            self.open_project()
            if self.project is None:
                return
        self.project.save_calibration(self.loaded.sha1, self.loaded.path,
                                      self.loaded.width, self.loaded.height, self.calibration)
        ann = self.project.save_result(self.result)
        self.statusBar().showMessage(f"Saved calibration + result to {ann}")

    def export_results(self):
        if self.result is None or self.loaded is None:
            QMessageBox.information(self, "Nothing to export", "Analyze an image first.")
            return
        out = QFileDialog.getExistingDirectory(self, "Choose export folder")
        if not out:
            return
        base = self.loaded.rgb if self.loaded.rgb is not None else self.loaded.gray
        paths = export_all(self.result, base, out, stem=Path(self.loaded.path).stem)
        QMessageBox.information(self, "Exported",
                               "Wrote:\n" + "\n".join(str(p) for p in paths.values()))

    def batch_analyze(self):
        folder = QFileDialog.getExistingDirectory(self, "Folder of micrographs")
        if not folder:
            return
        out = QFileDialog.getExistingDirectory(self, "Output folder")
        if not out:
            return
        params = self.params_panel.params()
        override = self.calibration if (self.calibration and
                   self.calibration.source in (CalibrationSource.MANUAL_ENTRY,
                                               CalibrationSource.MANUAL_SCALEBAR)) else None
        files = [f for f in sorted(Path(folder).iterdir())
                 if f.suffix.lower() in SUPPORTED_SUFFIXES]
        results, failures = [], []
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            for f in files:
                try:
                    r = analyze_file(f, calibration=override, params=params)
                    img = load_image(f)
                    base = img.rgb if img.rgb is not None else img.gray
                    export_all(r, base, Path(out) / f.stem, stem=f.stem)
                    results.append(r)
                except Exception as e:
                    failures.append(f"{f.name}: {e}")
            if results:
                export_batch(results, out)
        finally:
            QApplication.restoreOverrideCursor()
        summary = f"Analyzed {len(results)}/{len(files)} images.\nOutput: {out}"
        if failures:
            summary += "\n\nSkipped/failed:\n" + "\n".join(failures[:15])
        QMessageBox.information(self, "Batch complete", summary)
