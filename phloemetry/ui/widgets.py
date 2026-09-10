"""Docked side panels: calibration, analysis parameters, and results.

Panels are thin forms that emit intent via Qt signals; the main window performs
the work through :mod:`phloemetry.core`. This keeps all science in the core and
makes the panels trivially testable.
"""

from __future__ import annotations

from PySide6.QtGui import QColor
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ..core.schema import (
    AnalysisParams,
    Calibration,
    CalibrationSource,
    DetectionStrategyName,
    ImageAnalysisResult,
)
from ..core.units import SUPPORTED_UNITS


def _combo_qss() -> str:
    """Combo styling with an unmistakable drop-down caret.

    Long model names live in these fields, so the popup is allowed to grow wider
    than the field (see :func:`_fit_popup`) and the arrow is an explicit painted
    caret rather than the easily-missed native indicator.
    """
    from .icons import caret_image_path
    caret = caret_image_path("#5A626F")
    return f"""
QComboBox {{
    border: 1px solid #B9C0CC; border-radius: 5px; padding: 3px 28px 3px 8px;
    background: #FFFFFF; color: #1A1F27; min-height: 21px;
}}
QComboBox:hover {{ border-color: #2563EB; }}
QComboBox::drop-down {{
    subcontrol-origin: padding; subcontrol-position: center right;
    width: 22px; border-left: 1px solid #D5DAE3;
}}
QComboBox::down-arrow {{ image: url({caret}); width: 12px; height: 12px; }}
QComboBox QAbstractItemView {{
    border: 1px solid #B9C0CC; background: #FFFFFF; color: #1A1F27;
    selection-background-color: #2563EB; selection-color: #FFFFFF;
    outline: none; padding: 2px;
}}
"""


def _fit_popup(combo) -> None:
    """Widen the drop-down list to the longest entry, so names are never cut off.

    The field itself stays narrow to fit the side panel; only the popup grows.
    """
    fm = combo.fontMetrics()
    widest = max((fm.horizontalAdvance(combo.itemText(i)) for i in range(combo.count())),
                 default=0)
    combo.view().setMinimumWidth(widest + 44)


class CollapsibleSection(QWidget):
    """A header button that expands/collapses a content widget (accordion item)."""

    toggled = Signal(object)   # emits self when opened

    def __init__(self, title: str, parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        self.header = QToolButton()
        self.header.setText(title)
        self.header.setCheckable(True)
        self.header.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.header.setArrowType(Qt.RightArrow)
        self.header.setStyleSheet(
            "QToolButton{border:1px solid #2A323D;border-radius:6px;padding:7px 10px;"
            "font-weight:600;text-align:left;background:#1E2530;}"
            "QToolButton:hover{border-color:#2563EB;}"
            "QToolButton:checked{background:#2563EB;color:white;}")
        self.header.clicked.connect(self._on_click)
        self.content = QWidget()
        self.content.setVisible(False)
        lay.addWidget(self.header)
        lay.addWidget(self.content)

    def _on_click(self):
        self.set_open(self.header.isChecked())
        if self.header.isChecked():
            self.toggled.emit(self)

    def set_open(self, open_: bool):
        self.header.setChecked(open_)
        self.header.setArrowType(Qt.DownArrow if open_ else Qt.RightArrow)
        self.content.setVisible(open_)


class CalibrationPanel(QWidget):
    scalebar_tool_requested = Signal()
    manual_um_per_px_applied = Signal(float)
    use_metadata_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self)

        self.current = QLabel("Not calibrated")
        self.current.setWordWrap(True)
        self.current.setStyleSheet("font-weight:600;")
        lay.addWidget(self.current)

        # --- Accordion: three calibration methods, one expanded at a time. ---
        self.sec_meta = CollapsibleSection("Embedded metadata")
        mlay = QVBoxLayout(self.sec_meta.content)
        self.meta_btn = QPushButton("Use embedded metadata calibration")
        self.meta_btn.setEnabled(False)
        self.meta_btn.clicked.connect(self.use_metadata_requested)
        mlay.addWidget(self.meta_btn)

        self.sec_bar = CollapsibleSection("Scale bar")
        form = QFormLayout(self.sec_bar.content)
        self.length = QDoubleSpinBox()
        self.length.setRange(0.0001, 1e6)
        self.length.setValue(10.0)
        self.length.setDecimals(4)
        self.unit = QComboBox()
        self.unit.addItems(list(SUPPORTED_UNITS))
        self.unit.setCurrentText("µm")
        form.addRow("Stated length", self.length)
        form.addRow("Unit", self.unit)
        self.draw_btn = QPushButton("Draw scale bar over image")
        self.draw_btn.clicked.connect(self.scalebar_tool_requested)
        form.addRow(self.draw_btn)

        self.sec_manual = CollapsibleSection("Manual pixel size")
        form2 = QFormLayout(self.sec_manual.content)
        self.manual = QDoubleSpinBox()
        self.manual.setRange(1e-6, 1e6)
        self.manual.setDecimals(6)
        self.manual.setValue(0.0193)
        apply_btn = QPushButton("Apply µm/px")
        apply_btn.clicked.connect(lambda: self.manual_um_per_px_applied.emit(self.manual.value()))
        form2.addRow("µm / pixel", self.manual)
        form2.addRow(apply_btn)

        self._sections = [self.sec_meta, self.sec_bar, self.sec_manual]
        for s in self._sections:
            s.toggled.connect(self._expand_only)
            lay.addWidget(s)
        self.sec_bar.set_open(True)     # sensible default before an image loads
        # No trailing stretch: this panel is stacked above ParamsPanel in the
        # Analyze tab, and the container owns the spacing.

    def _expand_only(self, section: CollapsibleSection):
        for s in self._sections:
            if s is not section:
                s.set_open(False)

    def scalebar_length(self) -> float:
        return self.length.value()

    def scalebar_unit(self) -> str:
        return self.unit.currentText()

    def set_metadata_available(self, available: bool, text: str = ""):
        self.meta_btn.setEnabled(available)
        self.meta_btn.setText(
            f"Use embedded metadata ({text})" if (available and text)
            else "Use embedded metadata calibration")
        # If the image carries a pixel size, surface that method by default.
        self._expand_only(self.sec_meta if available else self.sec_bar)
        (self.sec_meta if available else self.sec_bar).set_open(True)

    def show_calibration(self, cal: Calibration | None):
        if cal is None:
            self.current.setText("Not calibrated")
            return
        unc = f" ±{cal.rel_uncertainty*100:.1f}%" if cal.rel_uncertainty else ""
        self.current.setText(
            f"{cal.um_per_px:.5g} µm/px{unc}\nsource: {cal.source.value}")
        # Expand the method that produced the current calibration.
        target = {CalibrationSource.MANUAL_SCALEBAR: self.sec_bar,
                  CalibrationSource.MANUAL_ENTRY: self.sec_manual}.get(cal.source, self.sec_meta)
        self._expand_only(target)
        target.set_open(True)


class ParamsPanel(QWidget):
    analyze_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setSpacing(8)

        # --- Analysis mode (+ the model picker, shown only in model mode) ----
        self.sec_mode = CollapsibleSection("Mode of Analysis")
        mv = QVBoxLayout(self.sec_mode.content)
        mv.setContentsMargins(6, 8, 6, 4)
        self._mode_form = QFormLayout()
        self.strategy = QComboBox()
        # Display friendly labels; carry the schema value as item data.
        self.strategy.addItem("Classical", DetectionStrategyName.CLASSICAL.value)
        self.strategy.addItem("Model (trained)", DetectionStrategyName.MODEL.value)
        self.strategy.setToolTip(
            "Classical: explicit image processing, no training needed.\n"
            "Model: a trained network — pick which one below.")
        self.strategy.currentIndexChanged.connect(self._on_strategy_changed)
        self._mode_form.addRow("Mode", self.strategy)

        # Model selector: built-in (bundled) models + a "Browse…" entry.
        from ..paths import bundled_models
        self._model_path: str | None = None
        self._browse_label = "Browse for .onnx file…"
        self.model_combo = QComboBox()
        self._bundled = {m["name"]: m["path"] for m in bundled_models()}
        for name in self._bundled:
            self.model_combo.addItem(f"{name}  (built-in)", self._bundled[name])
        self.model_combo.addItem(self._browse_label, None)
        self.model_combo.currentIndexChanged.connect(self._on_model_changed)
        self._mode_form.addRow("Model", self.model_combo)
        self._model_row = self._mode_form.rowCount() - 1
        # Select the first built-in model by default, if any.
        if self._bundled:
            self._model_path = next(iter(self._bundled.values()))
        qss = _combo_qss()
        for combo in (self.strategy, self.model_combo):
            combo.setStyleSheet(qss)
            _fit_popup(combo)
        mv.addLayout(self._mode_form)
        lay.addWidget(self.sec_mode)
        self.sec_mode.set_open(True)         # the mode is worth seeing at a glance
        self._on_strategy_changed()          # hide the Model row until it applies

        # --- Pore selection conditions --------------------------------------
        self.sec_pores = CollapsibleSection("Pore selection conditions")
        pv = QVBoxLayout(self.sec_pores.content)
        pv.setContentsMargins(6, 8, 6, 4)
        pform = QFormLayout()

        self.min_area = QDoubleSpinBox()
        self.min_area.setRange(0.0, 1e6)
        self.min_area.setDecimals(4)
        self.min_area.setValue(0.02)
        self.min_area.setToolTip("Anything smaller is treated as noise, not a pore.")
        pform.addRow("Min pore area (µm²)", self.min_area)

        self.max_area = QDoubleSpinBox()
        self.max_area.setRange(0.01, 1e9)
        self.max_area.setDecimals(2)
        self.max_area.setValue(12.0)
        self.max_area.setToolTip("Anything larger is rejected; also sizes the detector.")
        pform.addRow("Max pore area (µm²)", self.max_area)

        # Discrimination controls for the two hard cases.
        self.min_depth = QDoubleSpinBox()
        self.min_depth.setRange(0.0, 255.0)
        self.min_depth.setDecimals(0)
        self.min_depth.setValue(14)
        self.min_depth.setToolTip("Higher = reject more shadows (but may drop faint pores)")
        pform.addRow("Pore depth threshold", self.min_depth)

        self.split_factor = QDoubleSpinBox()
        self.split_factor.setRange(1.0, 10.0)
        self.split_factor.setDecimals(1)
        self.split_factor.setSingleStep(0.1)
        self.split_factor.setValue(1.8)
        self.split_factor.setToolTip("Higher = less splitting of pores")
        pform.addRow("Split threshold (× typical)", self.split_factor)
        pv.addLayout(pform)

        self.exclude_edge = QCheckBox("Exclude edge-touching pores")
        self.exclude_edge.setChecked(True)
        self.exclude_edge.setToolTip(
            "Pores cut by the image edge have an unknown true size, so they are "
            "counted separately and left out of the statistics.")
        self.watershed = QCheckBox("Split touching pores (watershed)")
        self.watershed.setChecked(True)
        for cb in (self.exclude_edge, self.watershed):
            pv.addWidget(cb)
        lay.addWidget(self.sec_pores)

        # --- Image preprocessing --------------------------------------------
        self.sec_pre = CollapsibleSection("Image preprocessing")
        prev = QVBoxLayout(self.sec_pre.content)
        prev.setContentsMargins(6, 8, 6, 4)
        self.subtract_bg = QCheckBox("Subtract uneven background")
        self.subtract_bg.setChecked(True)
        self.clahe = QCheckBox("Local contrast (CLAHE)")
        self.clahe.setChecked(True)
        for cb in (self.subtract_bg, self.clahe):
            prev.addWidget(cb)
        lay.addWidget(self.sec_pre)

        # --- Sieve tube–specific conductivity (Mullendore et al. 2010) -------
        # l and lp cannot be measured face-on; the user supplies them per
        # species/sample from longitudinal sections.
        self.sec_k = CollapsibleSection("Sieve tube–specific conductivity (k)")
        kv = QVBoxLayout(self.sec_k.content)
        kv.setContentsMargins(6, 8, 6, 4)
        self.k_enabled = QCheckBox("Compute conductivity (k)")
        self.k_enabled.setToolTip(
            "k after Mullendore et al. (2010), summed over every measured pore.\n"
            "Needs sieve element length and plate thickness from longitudinal views.")
        self.k_enabled.toggled.connect(self._on_k_toggled)
        kv.addWidget(self.k_enabled)

        kform = QFormLayout()
        self.k_length = QDoubleSpinBox()
        self.k_length.setRange(0.0, 1e6)
        self.k_length.setDecimals(2)
        self.k_length.setSuffix(" µm")
        self.k_length.setToolTip("l — sieve element length, from longitudinal sections")
        kform.addRow("Sieve element length (l)", self.k_length)

        self.k_thickness = QDoubleSpinBox()
        self.k_thickness.setRange(0.0, 1e6)
        self.k_thickness.setDecimals(3)
        self.k_thickness.setSuffix(" µm")
        self.k_thickness.setToolTip("lp — sieve plate thickness, from longitudinal sections")
        kform.addRow("Sieve plate thickness (lp)", self.k_thickness)
        kv.addLayout(kform)
        lay.addWidget(self.sec_k)
        self._on_k_toggled(False)

        self.analyze_btn = QPushButton("Analyze")
        self.analyze_btn.setObjectName("PrimaryAnalyze")
        self.analyze_btn.setMinimumHeight(32)
        self.analyze_btn.clicked.connect(self.analyze_requested)
        lay.addWidget(self.analyze_btn)
        # No trailing stretch: the Analyze tab container owns the spacing.

    def _on_k_toggled(self, on: bool):
        for w in (self.k_length, self.k_thickness):
            w.setEnabled(on)

    def _current_strategy(self) -> str:
        return self.strategy.currentData() or DetectionStrategyName.CLASSICAL.value

    def _on_strategy_changed(self, _idx: int = 0):
        """The model picker only exists as a choice in model mode."""
        is_model = self._current_strategy() == DetectionStrategyName.MODEL.value
        self._mode_form.setRowVisible(self._model_row, is_model)

    def _on_model_changed(self, _idx: int):
        data = self.model_combo.currentData()
        if data is None and self.model_combo.currentText() == self._browse_label:
            from pathlib import Path
            from PySide6.QtWidgets import QFileDialog
            path, _ = QFileDialog.getOpenFileName(self, "Choose trained model", "",
                                                  "ONNX model (*.onnx)")
            if path:
                # Add (or reuse) an entry for the chosen file and select it.
                self.model_combo.insertItem(0, f"{Path(path).name}  (file)", path)
                _fit_popup(self.model_combo)     # a longer name may have arrived
                self.model_combo.setCurrentIndex(0)
            else:
                self.model_combo.setCurrentIndex(0)
            return
        self._model_path = data
        # The field is narrow, so surface the full name on hover as well.
        self.model_combo.setToolTip(self.model_combo.currentText().strip())

    def params(self) -> AnalysisParams:
        p = AnalysisParams()
        p.strategy = DetectionStrategyName(self._current_strategy())
        p.model_name = self._model_path
        p.pores.min_area_um2 = self.min_area.value()
        p.pores.max_area_um2 = self.max_area.value()
        p.pores.min_depth = self.min_depth.value()
        p.pores.split_merge_factor = self.split_factor.value()
        p.pores.exclude_edge = self.exclude_edge.isChecked()
        p.pores.watershed = self.watershed.isChecked()
        p.preprocessing.subtract_background = self.subtract_bg.isChecked()
        p.preprocessing.clahe = self.clahe.isChecked()
        p.conductivity.enabled = self.k_enabled.isChecked()
        p.conductivity.sieve_element_length_um = self.k_length.value()
        p.conductivity.plate_thickness_um = self.k_thickness.value()
        return p


class ResultsPanel(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self)
        self.summary = QLabel("No analysis yet.")
        self.summary.setWordWrap(True)
        lay.addWidget(self.summary)

        self.table = QTableWidget(0, 4)
        # Two-line headers so nothing is clipped in the narrow side panel. Each
        # label is short enough to hold one line per row: word-wrap on top of the
        # explicit break would split them again and overflow the header.
        self.table.setHorizontalHeaderLabels(
            ["Pore", "Area\n(µm²)", "Eq. diam.\n(µm)", "Excluded"])
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.Stretch)
        header.setDefaultAlignment(Qt.AlignCenter | Qt.TextWordWrap)
        header.setMinimumHeight(42)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        lay.addWidget(self.table)

    def set_result(self, result: ImageAnalysisResult | None):
        if result is None:
            self.summary.setText("No analysis yet.")
            self.table.setRowCount(0)
            return
        s = result.image_stats
        total_plate = sum(pl.area_um2 for pl in result.plates)
        porosity = (s.total_pore_area_um2 / total_plate) if total_plate else 0.0
        tube_area = result.tubes[0].area_um2 if result.tubes else 0.0
        tube_perim = result.tubes[0].perimeter_um if result.tubes else 0.0
        plate_area = result.plates[0].area_um2 if result.plates else 0.0
        # Conductivity is per plate; sum over plates. Shown only when computed
        # (it needs sieve element length and plate thickness from the user).
        ks = [pl.conductivity_k_um2 for pl in result.plates
              if getattr(pl, "conductivity_k_um2", None) is not None]
        k_line = ""
        if ks:
            cp = getattr(result.params, "conductivity", None)
            detail = ""
            if cp is not None:
                detail = (f"<br>&nbsp;&nbsp;<span style='color:#8A94A6;'>l = "
                          f"{cp.sieve_element_length_um:g} µm · lp = "
                          f"{cp.plate_thickness_um:g} µm</span>")
            k_line = (f"<b>Sieve tube–specific conductivity</b>: "
                      f"<b>{sum(ks):.3f} µm²</b>{detail}<br>")
        self.summary.setText(
            f"<b>Sieve tube</b> — cross-sectional area: <b>{tube_area:.2f} µm²</b><br>"
            f"&nbsp;&nbsp;perimeter: {tube_perim:.2f} µm<br>"
            f"<b>Sieve plate</b> — cross-sectional area: <b>{plate_area:.2f} µm²</b><br>"
            f"Porosity (pore area / plate area): <b>{porosity:.3f}</b><br>"
            f"{k_line}"
            f"<hr><b>{s.count}</b> pores ({s.excluded_count} excluded)<br>"
            f"Min pore area: {s.min_area_um2:.3f} µm²<br>"
            f"Max pore area: {s.max_area_um2:.3f} µm²<br>"
            f"Median pore area: {s.median_area_um2:.3f} µm²<br>"
            f"Mean pore area: {s.mean_area_um2:.3f} µm² "
            f"<span style='color:#8A94A6;'>(SD {s.sd_area_um2:.3f})</span><br>"
            f"Total pore area: {s.total_pore_area_um2:.3f} µm²")
        self.table.setRowCount(len(result.pores))
        for row, p in enumerate(result.pores):
            self.table.setItem(row, 0, QTableWidgetItem(str(p.id)))
            self.table.setItem(row, 1, QTableWidgetItem(f"{p.area_um2:.3f}"))
            self.table.setItem(row, 2, QTableWidgetItem(f"{p.equivalent_diameter_um:.3f}"))
            self.table.setItem(row, 3, QTableWidgetItem("yes" if p.excluded else ""))


class AnnotationQCPanel(QWidget):
    """Persistent list of the project's annotations with a reviewed marker.

    Shows every saved annotation with its pore/tube counts and whether it has been
    reviewed. Selecting a row opens that image for review.
    """

    open_requested = Signal(str)       # image_path
    refresh_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self)
        self.summary = QLabel("No project attached.")
        self.summary.setWordWrap(True)
        lay.addWidget(self.summary)

        self.list = QListWidget()
        self.list.itemDoubleClicked.connect(
            lambda it: self.open_requested.emit(it.data(Qt.UserRole)))
        lay.addWidget(self.list)

        row = QHBoxLayout()
        open_btn = QPushButton("Open selected")
        open_btn.clicked.connect(self._open_selected)
        refresh_btn = QPushButton("Refresh")
        refresh_btn.clicked.connect(self.refresh_requested)
        row.addWidget(open_btn)
        row.addWidget(refresh_btn)
        lay.addLayout(row)

    def _open_selected(self):
        it = self.list.currentItem()
        if it is not None:
            self.open_requested.emit(it.data(Qt.UserRole))

    def set_items(self, items: list[dict]):
        """items: dicts with keys path, name, n_pores, n_tubes, reviewed, missing.

        Preserves the scroll position and the selected item across refreshes (so
        saving an annotation doesn't jump the list back to the top).
        """
        scroll = self.list.verticalScrollBar().value()
        cur = self.list.currentItem()
        sel_path = cur.data(Qt.UserRole) if cur is not None else None
        self.list.clear()
        n_reviewed = sum(1 for i in items if i["reviewed"])
        self.summary.setText(
            f"<b>{n_reviewed}</b> reviewed / <b>{len(items)}</b> annotated. "
            "Double-click to open for review." if items
            else "No annotations yet. Use Projects → Analyze folder into project.")
        for i in sorted(items, key=lambda d: d["name"]):
            mark = "✓" if i["reviewed"] else "○"
            miss = "  [image missing]" if i.get("missing") else ""
            it = QListWidgetItem(
                f"{mark}  {i['name']}   —   {i['n_pores']} pores, {i['n_tubes']} tube{miss}")
            it.setData(Qt.UserRole, i["path"])
            it.setForeground(QColor("#4ADE80") if i["reviewed"] else QColor("#8A94A6"))
            self.list.addItem(it)
            if i["path"] == sel_path:
                self.list.setCurrentItem(it)
        # Restore the scroll position after the list is repopulated.
        self.list.verticalScrollBar().setValue(scroll)
