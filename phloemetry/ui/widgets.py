"""Docked side panels: calibration, analysis parameters, and results.

Panels are thin forms that emit intent via Qt signals; the main window performs
the work through :mod:`phloemetry.core`. This keeps all science in the core and
makes the panels trivially testable.
"""

from __future__ import annotations

from PySide6.QtGui import QColor
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGridLayout,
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
from ..core.overlay import DEFAULT_BAND_COLORS
from ..core.units import SUPPORTED_UNITS
from ..core import appconfig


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


#: How each calibration source reads in the panel: the enum values are
#: file-format names, not something to show a reviewer.
_CAL_SOURCE_TEXT = {
    CalibrationSource.MANUAL_SCALEBAR: "the drawn scale bar",
    CalibrationSource.MANUAL_ENTRY: "manual entry",
    CalibrationSource.FEI_METADATA: "FEI/Thermo metadata",
    CalibrationSource.OME_METADATA: "OME-TIFF metadata",
    CalibrationSource.IMAGEJ_METADATA: "ImageJ metadata",
    CalibrationSource.RESOLUTION_TAG: "the TIFF resolution tag",
}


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
        origin = _CAL_SOURCE_TEXT.get(cal.source, cal.source.value.replace("_", " "))
        self.current.setText(
            f"Calibration: {cal.um_per_px:.4g} µm/px{unc}\n"
            f"<span style='color:#8A94A6;font-weight:400;'>from {origin}</span>")
        self.current.setTextFormat(Qt.RichText)
        # Expand the method that produced the current calibration.
        target = {CalibrationSource.MANUAL_SCALEBAR: self.sec_bar,
                  CalibrationSource.MANUAL_ENTRY: self.sec_manual}.get(cal.source, self.sec_meta)
        self._expand_only(target)
        target.set_open(True)


class ParamsPanel(QWidget):
    analyze_requested = Signal()
    # Purely view changes: the main window re-renders overlays, no recompute.
    contribution_view_changed = Signal(bool)
    reconstruction_view_changed = Signal(bool)
    tilt_view_changed = Signal(bool)
    # Any conductivity setting changed. The main window recomputes the derived
    # quantities on the image already open; detection is not re-run.
    conductivity_changed = Signal()
    band_colors_changed = Signal(list)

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
        # One tube per image is the rule in this material, so that stays the
        # default; a frame with two plates side by side needs this ticked.
        self.all_tubes = QCheckBox("Detect every sieve tube in the frame")
        self.all_tubes.setChecked(False)
        self.all_tubes.setToolTip(
            "Off: one sieve tube per image, the one whose plate is largest and "
            "nearest the centre.\n"
            "On (model mode): every sieve tube that shows a sieve plate and lies "
            "wholly in the frame is outlined and measured separately. Works best "
            "with Desmond_unet_v3. Right-click inside a tube to delete it, and "
            "draw a tube with the Tube tool to add one.")
        mv.addWidget(self.all_tubes)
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
        self.split_factor.setToolTip("Classical detection only. Higher = less splitting of pores")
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
        self.k_enabled.toggled.connect(self._on_k_toggled)
        kv.addWidget(self.k_enabled)

        kform = QFormLayout()
        self.k_length = QDoubleSpinBox()
        self.k_length.setRange(0.0, 1e6)
        self.k_length.setDecimals(2)
        self.k_length.setSuffix(" µm")
        kform.addRow("Sieve element length (l)", self.k_length)

        self.k_thickness = QDoubleSpinBox()
        self.k_thickness.setRange(0.0, 1e6)
        self.k_thickness.setDecimals(3)
        self.k_thickness.setSuffix(" µm")
        # Default 0.19 um. Mullendore et al. (2010) measured 0.39 um in
        # Phyllostachys from longitudinal sections; the 1.0 um used for Ipomoea by
        # Knoblauch et al. (2016) is a fixed assumption in that paper, not a
        # measurement. lp drives k, the weighting of the entrance term, and how far
        # the angled-plate result can be trusted, so it is worth measuring.
        self.k_thickness.setValue(0.19)
        kform.addRow("Sieve plate thickness (lp)", self.k_thickness)
        kv.addLayout(kform)

        # No entrance-term switch: k is always reported both with and without
        # the Sampson term under Results, so there is nothing to choose here.

        # --- contribution display (view only; no effect on the numbers) ------
        self.k_show_contrib = QCheckBox("Show each pore's contribution to k")
        self.k_show_contrib.setToolTip("By pore count")
        self.k_show_contrib.toggled.connect(self.contribution_view_changed)
        kv.addWidget(self.k_show_contrib)

        # One row per band: the colour actually drawn on the image, the share of
        # pores in it, and what it is. That makes the control its own legend, so
        # the reader is not matching numbers to colours in their head. The bottom
        # band is whatever the first two leave over, so it is shown rather than
        # asked for. Colours are a user preference, never analysis parameters: a
        # colour choice must not read as something that affected a measurement.
        self._band_colors = [QColor(c) for c in appconfig.get_pref(
            "contribution_band_colors", list(DEFAULT_BAND_COLORS))]

        def _band_box(value: float, editable: bool) -> QDoubleSpinBox:
            sb = QDoubleSpinBox()
            sb.setRange(0.0, 100.0)
            sb.setDecimals(0)
            sb.setSuffix(" %")
            sb.setValue(value)
            # Wide enough for "100 %" plus the frame's own padding and the
            # themed arrows: at 88 px the "%" sat under the buttons.
            sb.setFixedWidth(104)
            sb.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            if not editable:
                sb.setReadOnly(True)
                sb.setButtonSymbols(QDoubleSpinBox.NoButtons)
                sb.setFocusPolicy(Qt.NoFocus)
            return sb

        self.k_band_top = _band_box(15.0, True)
        self.k_band_mid = _band_box(60.0, True)
        self.k_band_low = _band_box(25.0, False)
        self._band_boxes = (self.k_band_top, self.k_band_mid, self.k_band_low)
        self._k_band_rows = (self.k_band_top, self.k_band_mid)

        bgrid = QGridLayout()
        bgrid.setContentsMargins(0, 2, 0, 0)
        bgrid.setHorizontalSpacing(8)
        bgrid.setVerticalSpacing(4)
        self._band_swatches: list[QPushButton] = []
        for i, (box, caption) in enumerate(zip(
                self._band_boxes, ("Top band", "Middle band", "Bottom band"))):
            sw = QPushButton()
            sw.setFixedSize(26, 16)
            sw.setCursor(Qt.PointingHandCursor)
            sw.clicked.connect(lambda _c=False, idx=i: self._pick_band_color(idx))
            lab = QLabel(caption)
            lab.setStyleSheet("color:#8A94A6;")
            # What it is, then its share, then its colour: "Top band  15 %  [swatch]".
            bgrid.addWidget(lab, i, 0)
            bgrid.addWidget(box, i, 1)
            bgrid.addWidget(sw, i, 2)
            self._band_swatches.append(sw)
        bgrid.setColumnStretch(3, 1)
        kv.addLayout(bgrid)

        for sb in (self.k_band_top, self.k_band_mid):
            sb.valueChanged.connect(lambda _v: self._refresh_band_legend())
        self._refresh_band_legend()

        # --- partial-plate reconstruction ------------------------------------
        self.k_reconstruct = QCheckBox("Estimate plates cut through or occluded")
        kv.addWidget(self.k_reconstruct)

        self.k_show_reconstruction = QCheckBox("    Show the estimated intact plate")
        self.k_show_reconstruction.toggled.connect(self.reconstruction_view_changed)
        kv.addWidget(self.k_show_reconstruction)

        self.k_tilt = QCheckBox("Correct angled (foreshortened) plates")
        kv.addWidget(self.k_tilt)

        self.k_show_tilt = QCheckBox("    Show the plate inclination")
        self.k_show_tilt.toggled.connect(self.tilt_view_changed)
        kv.addWidget(self.k_show_tilt)

        # The pore axis ratio a flat plate of this material already shows. The
        # tilt fit cannot tell intrinsic elongation from foreshortening, so it
        # is divided out; 0.79 is from five reviewer-flat morning-glory plates.
        tform = QFormLayout()
        tform.setContentsMargins(24, 0, 0, 0)
        tform.setHorizontalSpacing(8)
        self.k_flat_ratio = QDoubleSpinBox()
        self.k_flat_ratio.setRange(0.30, 1.00)
        self.k_flat_ratio.setDecimals(2)
        self.k_flat_ratio.setSingleStep(0.01)
        self.k_flat_ratio.setValue(0.79)
        self.k_flat_ratio.setFixedWidth(104)
        tform.addRow("Flat-plate pore axis ratio", self.k_flat_ratio)
        kv.addLayout(tform)

        # Turning a computation on or off re-gates its view toggle.
        for cb in (self.k_reconstruct, self.k_tilt):
            cb.toggled.connect(
                lambda _on: self._on_k_toggled(self.k_enabled.isChecked()))

        # Applying a changed setting to the open image, debounced: a spin box
        # emits on every keystroke, and reconstruction costs ~100 ms per plate.
        self._k_debounce = QTimer(self)
        self._k_debounce.setSingleShot(True)
        self._k_debounce.setInterval(250)
        self._k_debounce.timeout.connect(self.conductivity_changed)
        for cb in (self.k_enabled, self.k_reconstruct, self.k_tilt):
            cb.toggled.connect(lambda _v: self._k_debounce.start())
        for sb in (self.k_length, self.k_thickness, self.k_band_top, self.k_band_mid,
                   self.k_flat_ratio):
            sb.valueChanged.connect(lambda _v: self._k_debounce.start())

        lay.addWidget(self.sec_k)
        self._on_k_toggled(False)

        self.analyze_btn = QPushButton("Analyze")
        self.analyze_btn.setObjectName("PrimaryAnalyze")
        self.analyze_btn.setMinimumHeight(32)
        self.analyze_btn.clicked.connect(self.analyze_requested)
        lay.addWidget(self.analyze_btn)
        # No trailing stretch: the Analyze tab container owns the spacing.

    def _on_k_toggled(self, on: bool):
        for w in (self.k_length, self.k_thickness,
                  self.k_show_contrib, self.k_band_top, self.k_band_mid,
                  self.k_band_low, self.k_reconstruct, self.k_tilt):
            w.setEnabled(on)
        for sw in self._band_swatches:
            sw.setEnabled(on)
        # A view toggle is only meaningful while the thing it draws is computed.
        self.k_show_reconstruction.setEnabled(on and self.k_reconstruct.isChecked())
        self.k_show_tilt.setEnabled(on and self.k_tilt.isChecked())
        self.k_flat_ratio.setEnabled(on and self.k_tilt.isChecked())
        # Turning something off must also drop its overlay, or a stale drawing
        # would sit on the canvas with nothing behind it.
        for cb, live in ((self.k_show_contrib, on),
                         (self.k_show_reconstruction, on and self.k_reconstruct.isChecked()),
                         (self.k_show_tilt, on and self.k_tilt.isChecked())):
            if not live and cb.isChecked():
                cb.setChecked(False)

    def load_conductivity(self, cp) -> None:
        """Show the conductivity settings a saved result was computed with.

        Without this, opening an image analysed at one sieve element length would
        display whatever the panel last held, and the first toggle would silently
        rewrite the record with those unrelated values. Signals are blocked so
        populating the form does not trigger a recompute of the result we are
        merely displaying.
        """
        if cp is None:
            return
        widgets = (self.k_enabled, self.k_length, self.k_thickness,
                   self.k_band_top, self.k_band_mid, self.k_reconstruct, self.k_tilt,
                   self.k_flat_ratio)
        blocked = [(w, w.blockSignals(True)) for w in widgets]
        try:
            self.k_enabled.setChecked(bool(cp.enabled))
            if cp.sieve_element_length_um > 0:
                self.k_length.setValue(cp.sieve_element_length_um)
            if cp.plate_thickness_um > 0:
                self.k_thickness.setValue(cp.plate_thickness_um)
            self.k_band_top.setValue(getattr(cp, "contribution_top_pct", 15.0))
            self.k_band_mid.setValue(getattr(cp, "contribution_mid_pct", 60.0))
            self.k_reconstruct.setChecked(bool(getattr(cp, "reconstruct_partial", False)))
            self.k_tilt.setChecked(bool(getattr(cp, "correct_tilt", False)))
            self.k_flat_ratio.setValue(float(getattr(cp, "intrinsic_pore_ratio", 0.79)))
        finally:
            for w, prev in blocked:
                w.blockSignals(prev)
        # Re-gate the view toggles by hand, since the signals that normally do it
        # were suppressed above.
        self._on_k_toggled(self.k_enabled.isChecked())
        self._refresh_band_legend()

    def band_colors(self) -> list[QColor]:
        """Colours for the contribution bands, highest first."""
        return list(self._band_colors)

    def _pick_band_color(self, index: int):
        chosen = QColorDialog.getColor(
            self._band_colors[index], self,
            f"Colour for the {('top', 'middle', 'bottom')[index]} contribution band")
        if not chosen.isValid():
            return
        self._band_colors[index] = chosen
        appconfig.set_pref("contribution_band_colors",
                           [c.name() for c in self._band_colors])
        self._refresh_band_legend()
        self.band_colors_changed.emit(self.band_colors())

    def _refresh_band_legend(self):
        """Keep the swatches and the auto-filled bottom band in step.

        The bottom band is the remainder, so entering a top and middle that sum
        past 100 would leave it negative; the middle is clamped instead, which
        keeps the three shares a partition of the pores by construction.
        """
        top = self.k_band_top.value()
        if top + self.k_band_mid.value() > 100.0:
            self.k_band_mid.blockSignals(True)
            self.k_band_mid.setValue(100.0 - top)
            self.k_band_mid.blockSignals(False)
        mid = self.k_band_mid.value()
        self.k_band_low.setValue(max(0.0, 100.0 - top - mid))
        for sw, col in zip(self._band_swatches, self._band_colors):
            sw.setStyleSheet(
                f"background:{col.name()};border:1px solid #2A323D;border-radius:3px;")

    def show_contributions(self) -> bool:
        """Whether the contribution overlay should be drawn right now."""
        return bool(self.k_enabled.isChecked() and self.k_show_contrib.isChecked())

    def show_reconstruction(self) -> bool:
        return bool(self.k_enabled.isChecked() and self.k_reconstruct.isChecked()
                    and self.k_show_reconstruction.isChecked())

    def show_tilt(self) -> bool:
        return bool(self.k_enabled.isChecked() and self.k_tilt.isChecked()
                    and self.k_show_tilt.isChecked())

    def _current_strategy(self) -> str:
        return self.strategy.currentData() or DetectionStrategyName.CLASSICAL.value

    def _on_strategy_changed(self, _idx: int = 0):
        """The model picker only exists as a choice in model mode."""
        is_model = self._current_strategy() == DetectionStrategyName.MODEL.value
        self._mode_form.setRowVisible(self._model_row, is_model)
        # Several tubes per frame is a model-mode feature; classical detection
        # stays one tube per image, so the box cannot promise what it won't do.
        box = getattr(self, "all_tubes", None)
        if box is not None:
            box.setEnabled(is_model)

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
        p.segmentation.single_tube = not (
            self.all_tubes.isChecked() and p.strategy == DetectionStrategyName.MODEL)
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
        p.conductivity.contribution_top_pct = self.k_band_top.value()
        p.conductivity.contribution_mid_pct = self.k_band_mid.value()
        p.conductivity.reconstruct_partial = self.k_reconstruct.isChecked()
        p.conductivity.correct_tilt = self.k_tilt.isChecked()
        p.conductivity.intrinsic_pore_ratio = self.k_flat_ratio.value()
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
        # The "Pore" column is the id, so the row-number gutter said the same
        # thing twice; rows read as rows, striped and selected whole.
        self.table.verticalHeader().setVisible(False)
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setShowGrid(False)
        lay.addWidget(self.table)

    # Fixed text colours for the conductivity figures and the estimates built
    # on them: the label in the default top-band orange, the value in the
    # default middle-band amber. Constants, not the user's band palette.
    K_LABEL = "#D66014"
    K_VALUE = "#F6BE64"
    MUTED = "#8A94A6"

    @classmethod
    def _row(cls, label: str, value: str, *, accent: bool = False, indent: int = 0) -> str:
        lab_col = cls.K_LABEL if accent else cls.MUTED
        val_col = cls.K_VALUE if accent else "#E6EBF2"
        pad = "&nbsp;" * (3 * indent)
        return (f"<tr><td style='color:{lab_col};'>{pad}{label}</td>"
                f"<td align='right' style='color:{val_col};'><b>{value}</b></td></tr>")

    @classmethod
    def _section(cls, title: str) -> str:
        return (f"<tr><td colspan='2' style='font-size:4px;'>&nbsp;</td></tr>"
                f"<tr><td colspan='2' style='color:{cls.MUTED};font-size:11px;'>"
                f"<b>{title.upper()}</b></td></tr>")

    @classmethod
    def _k_rows(cls, result) -> str:
        """The conductivity block as table rows, in the order asked for.

        The measured k is given in both forms, the Sampson entrance term
        included (the primary figure, which every estimate below uses) and
        omitted. Estimates that were switched on but declined show ``n/a``.
        """
        plates = result.plates
        ks = [pl.conductivity_k_um2 for pl in plates
              if getattr(pl, "conductivity_k_um2", None) is not None]
        if not ks:
            return ""
        kp = [pl.conductivity_k_plain_um2 for pl in plates
              if getattr(pl, "conductivity_k_plain_um2", None) is not None]
        cp = getattr(result.params, "conductivity", None)
        rows = [cls._section("Sieve-tube specific conductivity (k)"),
                cls._row("With Sampson Entrance", f"{sum(ks):.3f} µm²", accent=True, indent=1)]
        if kp:
            rows.append(cls._row("Without Sampson Entrance", f"{sum(kp):.3f} µm²",
                                 accent=True, indent=1))
        if cp is not None:
            rows.append(cls._row("Sieve Plate Thickness (lp)", f"{cp.plate_thickness_um:g} µm"))
            rows.append(cls._row("Sieve Element Length (l)", f"{cp.sieve_element_length_um:g} µm"))

        shares = [pl.contribution_band_shares for pl in plates
                  if len(getattr(pl, "contribution_band_shares", []) or []) == 3]
        if shares:
            n = len(shares)
            top, mid, low = (sum(x[k] for x in shares) / n for k in range(3))
            t = getattr(cp, "contribution_top_pct", 15.0) if cp else 15.0
            m = getattr(cp, "contribution_mid_pct", 60.0) if cp else 60.0
            rows.append(cls._row(f"Top {t:g}% Pore contribution to 'k'", f"{top * 100:.1f}%"))
            rows.append(cls._row(f"Middle {m:g}% Pore contribution to 'k'", f"{mid * 100:.1f}%"))
            rows.append(cls._row(f"Bottom {100 - t - m:g}% Pore contribution to 'k'", f"{low * 100:.1f}%"))

        recs = [pl.reconstruction for pl in plates
                if getattr(pl, "reconstruction", None) is not None]
        if recs:
            good = [r for r in recs if r.ok and r.conductivity_k_um2 is not None]
            goodp = [r for r in good if getattr(r, "conductivity_k_plain_um2", None) is not None]
            rows.append(cls._section("Estimated intact plate"))
            rows.append(cls._row("Estimated Plate Area",
                                 f"{sum(r.reconstructed_area_um2 for r in good):.2f} µm²" if good else "n/a",
                                 accent=True))
            rows.append(cls._row("Estimated intact k with Sampson Entrance",
                                 f"{sum(r.conductivity_k_um2 for r in good):.3f} µm²" if good else "n/a",
                                 accent=True))
            rows.append(cls._row("Estimated intact k without Sampson Entrance",
                                 f"{sum(r.conductivity_k_plain_um2 for r in goodp):.3f} µm²" if goodp else "n/a",
                                 accent=True))

        tilts = [pl.tilt for pl in plates if getattr(pl, "tilt", None) is not None]
        if tilts:
            good = [t for t in tilts if t.ok and t.conductivity_k_um2 is not None]
            goodp = [t for t in good if getattr(t, "conductivity_k_plain_um2", None) is not None]
            rows.append(cls._section("Tilt correction"))
            rows.append(cls._row("Tilt Angle",
                                 f"{sum(t.theta_deg for t in good) / len(good):.0f}°" if good else "n/a",
                                 accent=True))
            rows.append(cls._row("Tilt corrected plate area",
                                 f"{sum(t.corrected_plate_area_um2 for t in good):.2f} µm²" if good else "n/a",
                                 accent=True))
            rows.append(cls._row("Tilt corrected k with Sampson Entrance",
                                 f"{sum(t.conductivity_k_um2 for t in good):.3f} µm²" if good else "n/a",
                                 accent=True))
            rows.append(cls._row("Tilt corrected k without Sampson Entrance",
                                 f"{sum(t.conductivity_k_plain_um2 for t in goodp):.3f} µm²" if goodp else "n/a",
                                 accent=True))
        return "".join(rows)

    @classmethod
    def _tube_rows(cls, view, *, title_suffix: str = "") -> list[str]:
        """The tube, plate and conductivity rows for one sieve tube."""
        s = view.image_stats
        total_plate = sum(pl.area_um2 for pl in view.plates)
        porosity = (s.total_pore_area_um2 / total_plate) if total_plate else 0.0
        tube_area = view.tubes[0].area_um2 if view.tubes else 0.0
        tube_perim = view.tubes[0].perimeter_um if view.tubes else 0.0
        return [
            cls._section("Sieve tube" + title_suffix),
            cls._row("Cross-sectional area", f"{tube_area:.2f} µm²"),
            cls._row("Perimeter", f"{tube_perim:.2f} µm"),
            cls._section("Sieve plate" + title_suffix),
            cls._row("Cross-sectional area", f"{total_plate:.2f} µm²"),
            cls._row("Porosity (pore area / plate area)", f"{porosity:.3f}"),
            # Conductivity belongs to one tube, so it is shown per tube and
            # never added across tubes. Shown only when computed (it needs l
            # and lp from the user).
            cls._k_rows(view),
        ]

    @classmethod
    def _pore_rows(cls, s, *, title: str = "Pores") -> list[str]:
        return [
            cls._section(title),
            cls._row("Number of Pores", f"{s.count} ({s.excluded_count} excluded)"),
            cls._row("Min pore area", f"{s.min_area_um2:.3f} µm²"),
            cls._row("Max pore area", f"{s.max_area_um2:.3f} µm²"),
            cls._row("Median pore area", f"{s.median_area_um2:.3f} µm²"),
            cls._row("Mean pore area", f"{s.mean_area_um2:.3f} µm²"),
            cls._row("SD of pore area", f"{s.sd_area_um2:.3f} µm²"),
            cls._row("Total pore area", f"{s.total_pore_area_um2:.3f} µm²"),
        ]

    def set_result(self, result: ImageAnalysisResult | None):
        if result is None:
            self.summary.setText("No analysis yet.")
            self.table.setRowCount(0)
            return
        from ..core.tubes import tube_views, view_tube_id
        views = tube_views(result)
        # One label: value per row, sections as small muted headings, so a
        # heading, a label and a figure never read as one run of text.
        if len(views) == 1:
            rows = self._tube_rows(result) + self._pore_rows(result.image_stats)
        else:
            # Several tubes: the same block once per tube, numbered as on the
            # image, each with its own pores.
            rows = [self._row("Sieve tubes in this image", str(len(views)))]
            for v in views:
                tid = view_tube_id(v)
                tag = f" {tid}" if tid is not None else " (no tube outline)"
                rows += self._tube_rows(v, title_suffix=tag)
                rows += self._pore_rows(v.image_stats, title=f"Pores of tube{tag}")
        self.summary.setText(
            "<table width='100%' cellspacing='0' cellpadding='1'>" + "".join(rows) + "</table>")
        plate_tube = {pl.id: pl.tube_id for pl in result.plates}
        several = len(views) > 1
        self.table.setColumnCount(5 if several else 4)
        self.table.setHorizontalHeaderLabels(
            ["Pore", "Area\n(µm²)", "Eq. diam.\n(µm)", "Excluded"] + (["Tube"] if several else []))
        self.table.setRowCount(len(result.pores))
        for row, p in enumerate(result.pores):
            self.table.setItem(row, 0, QTableWidgetItem(str(p.id)))
            self.table.setItem(row, 1, QTableWidgetItem(f"{p.area_um2:.3f}"))
            self.table.setItem(row, 2, QTableWidgetItem(f"{p.equivalent_diameter_um:.3f}"))
            self.table.setItem(row, 3, QTableWidgetItem("yes" if p.excluded else ""))
            if several:
                tid = plate_tube.get(p.plate_id)
                self.table.setItem(row, 4, QTableWidgetItem("" if tid is None else str(tid)))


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
            else "No annotations yet. Use Projects → Add images or folders to project.")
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
