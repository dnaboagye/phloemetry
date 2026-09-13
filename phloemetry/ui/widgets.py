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
        # Default 0.19 um. Mullendore et al. (2010) measured 0.39 um in
        # Phyllostachys from longitudinal sections; the 1.0 um used for Ipomoea by
        # Knoblauch et al. (2016) is a fixed assumption in that paper, not a
        # measurement. lp drives k, the weighting of the entrance term, and how far
        # the angled-plate result can be trusted, so it is worth measuring.
        self.k_thickness.setValue(0.19)
        self.k_thickness.setToolTip(
            "lp — sieve plate thickness, from longitudinal sections.\n\n"
            "Sub-micron in every species where it has been measured "
            "(0.39 µm in Phyllostachys, Mullendore et al. 2010).\n\n"
            "This value matters three times over: it sets k, it decides how much "
            "the pore entrance term contributes, and it sets how far an "
            "angled-plate correction can be trusted. Measure it if you can.")
        kform.addRow("Sieve plate thickness (lp)", self.k_thickness)
        kv.addLayout(kform)

        # Sampson entrance/exit resistance. Changes k by roughly a third, so it
        # is a labelled choice rather than a hidden default.
        self.k_entrance = QCheckBox("Include pore entrance resistance (Sampson)")
        # On by default. At a sub-micron lp the entrance term is the larger part
        # of the per-pore denominator (71% at lp = 0.2 um for a typical pore), so
        # leaving it out overstates the plate term roughly 3.5-fold.
        self.k_entrance.setChecked(True)
        self.k_entrance.setToolTip(
            "Each pore contributes rp⁴/(8·lp + 3π·rp) instead of rp⁴/(8·lp).\n\n"
            "Off  — Mullendore et al. (2010) eq. 2, as printed.\n"
            "On   — Knoblauch et al. (2016) eq. A3, as used for Ipomoea.\n\n"
            "On returns a lower k. Values computed the two ways are not "
            "comparable, so the setting is recorded with every result.")
        kv.addWidget(self.k_entrance)

        # --- contribution display (view only; no effect on the numbers) ------
        self.k_show_contrib = QCheckBox("Show each pore's contribution to k")
        self.k_show_contrib.setToolTip(
            "Colour pores by their share of the plate's conductance.\n"
            "Because conductance goes as the fourth power of pore radius, a few "
            "pores usually carry most of it.")
        self.k_show_contrib.toggled.connect(self.contribution_view_changed)
        kv.addWidget(self.k_show_contrib)

        bform = QFormLayout()
        self.k_band_top = QDoubleSpinBox()
        self.k_band_top.setRange(0.0, 100.0)
        self.k_band_top.setDecimals(0)
        self.k_band_top.setSuffix(" %")
        self.k_band_top.setValue(15.0)
        self.k_band_top.setToolTip("Share of pores, by count, in the top band.")
        bform.addRow("Top band (by pore count)", self.k_band_top)

        self.k_band_mid = QDoubleSpinBox()
        self.k_band_mid.setRange(0.0, 100.0)
        self.k_band_mid.setDecimals(0)
        self.k_band_mid.setSuffix(" %")
        self.k_band_mid.setValue(60.0)
        self.k_band_mid.setToolTip(
            "Share of pores, by count, in the middle band. "
            "The bottom band is whatever remains.")
        bform.addRow("Middle band", self.k_band_mid)
        kv.addLayout(bform)
        self._k_band_rows = (self.k_band_top, self.k_band_mid)

        # Band colours, doubling as the legend: each row is the swatch actually
        # drawn on the image next to what it means, and clicking it changes the
        # colour. Stored as a user preference, not in the analysis parameters:
        # a colour choice must never read as something that affected a
        # measurement.
        self._band_colors = [QColor(c) for c in appconfig.get_pref(
            "contribution_band_colors", list(DEFAULT_BAND_COLORS))]
        self._band_swatches: list[QPushButton] = []
        self._band_labels: list[QLabel] = []
        for i in range(3):
            row = QHBoxLayout()
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(6)
            sw = QPushButton()
            sw.setFixedSize(26, 16)
            sw.setCursor(Qt.PointingHandCursor)
            sw.setToolTip("Click to choose this band's colour")
            sw.clicked.connect(lambda _c=False, idx=i: self._pick_band_color(idx))
            lab = QLabel()
            lab.setStyleSheet("color:#8A94A6;")
            row.addWidget(sw, 0)
            row.addWidget(lab, 1)
            kv.addLayout(row)
            self._band_swatches.append(sw)
            self._band_labels.append(lab)
        for sb in (self.k_band_top, self.k_band_mid):
            sb.valueChanged.connect(lambda _v: self._refresh_band_legend())
        self._refresh_band_legend()

        # --- partial-plate reconstruction ------------------------------------
        self.k_reconstruct = QCheckBox("Estimate plates cut through or occluded")
        self.k_reconstruct.setToolTip(
            "Plates are often cut during sectioning, or have their margin hidden "
            "by an overhanging sidewall.\n\n"
            "Where the plate spans the sieve tube, its intact area can be "
            "estimated from how closely it approaches the tube wall, and the "
            "conductance of the missing pores from the radial pore pattern that "
            "was measured.\n\n"
            "The estimate is reported beside the measured k, never instead of it, "
            "and is refused when less than 75% of the plate is visible or the "
            "plate does not span the tube.")
        kv.addWidget(self.k_reconstruct)

        self.k_show_reconstruction = QCheckBox("    Show the estimated intact plate")
        self.k_show_reconstruction.setToolTip(
            "Draw the estimated intact outline over the image and shade the part "
            "that was cut away or hidden, so you can see how much is being "
            "estimated and judge whether the extrapolation looks right.")
        self.k_show_reconstruction.toggled.connect(self.reconstruction_view_changed)
        kv.addWidget(self.k_show_reconstruction)

        self.k_tilt = QCheckBox("Correct angled (foreshortened) plates")
        self.k_tilt.setToolTip(
            "Larger tubes set their plates at an angle, which foreshortens the "
            "plate and every pore in the image and biases k downward.\n\n"
            "The angle is estimated from how pore outlines are compressed, then "
            "cross-checked against the plate outline; a plate square to the viewer "
            "is left alone.\n\n"
            "Where the plate is thick relative to its pores, part of each aperture "
            "is hidden before it is measured, so the corrected k is a lower bound "
            "and is labelled as one. Plate thickness (lp) drives how far that goes, "
            "so it is worth measuring rather than assuming.")
        kv.addWidget(self.k_tilt)

        self.k_show_tilt = QCheckBox("    Show the plate inclination")
        self.k_show_tilt.setToolTip(
            "Draw the hinge the plate is tipped about, the direction it is "
            "foreshortened along, the measured angle, and a dashed outline of how "
            "the plate would look face-on.")
        self.k_show_tilt.toggled.connect(self.tilt_view_changed)
        kv.addWidget(self.k_show_tilt)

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
        for cb in (self.k_enabled, self.k_entrance, self.k_reconstruct, self.k_tilt):
            cb.toggled.connect(lambda _v: self._k_debounce.start())
        for sb in (self.k_length, self.k_thickness, self.k_band_top, self.k_band_mid):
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
        for w in (self.k_length, self.k_thickness, self.k_entrance,
                  self.k_show_contrib, self.k_band_top, self.k_band_mid,
                  self.k_reconstruct, self.k_tilt):
            w.setEnabled(on)
        # A view toggle is only meaningful while the thing it draws is computed.
        self.k_show_reconstruction.setEnabled(on and self.k_reconstruct.isChecked())
        self.k_show_tilt.setEnabled(on and self.k_tilt.isChecked())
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
        widgets = (self.k_enabled, self.k_length, self.k_thickness, self.k_entrance,
                   self.k_band_top, self.k_band_mid, self.k_reconstruct, self.k_tilt)
        blocked = [(w, w.blockSignals(True)) for w in widgets]
        try:
            self.k_enabled.setChecked(bool(cp.enabled))
            if cp.sieve_element_length_um > 0:
                self.k_length.setValue(cp.sieve_element_length_um)
            if cp.plate_thickness_um > 0:
                self.k_thickness.setValue(cp.plate_thickness_um)
            self.k_entrance.setChecked(bool(getattr(cp, "entrance_correction", False)))
            self.k_band_top.setValue(getattr(cp, "contribution_top_pct", 15.0))
            self.k_band_mid.setValue(getattr(cp, "contribution_mid_pct", 60.0))
            self.k_reconstruct.setChecked(bool(getattr(cp, "reconstruct_partial", False)))
            self.k_tilt.setChecked(bool(getattr(cp, "correct_tilt", False)))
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
        """Keep the swatches and their captions in step with the band cut points."""
        top = self.k_band_top.value()
        mid = self.k_band_mid.value()
        low = max(0.0, 100.0 - top - mid)
        captions = (f"Top {top:g}% of pores", f"Middle {mid:g}%", f"Bottom {low:g}%")
        for sw, lab, col, cap in zip(self._band_swatches, self._band_labels,
                                     self._band_colors, captions):
            sw.setStyleSheet(
                f"background:{col.name()};border:1px solid #2A323D;border-radius:3px;")
            lab.setText(cap)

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
        p.conductivity.entrance_correction = self.k_entrance.isChecked()
        p.conductivity.contribution_top_pct = self.k_band_top.value()
        p.conductivity.contribution_mid_pct = self.k_band_mid.value()
        p.conductivity.reconstruct_partial = self.k_reconstruct.isChecked()
        p.conductivity.correct_tilt = self.k_tilt.isChecked()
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

    @staticmethod
    def _tilt_line(result) -> str:
        """Report an angled plate, or say plainly that none was found."""
        recs = [pl.tilt for pl in result.plates if getattr(pl, "tilt", None) is not None]
        if not recs:
            return ""
        good = [t for t in recs if t.ok and t.conductivity_k_um2 is not None]
        if not good:
            why = recs[0].notes[0] if recs[0].notes else "No tilt detected."
            return (f"<span style='color:#8A94A6;'><b>Angled-plate check:</b> no "
                    f"correction applied. {why}</span><br>")
        k_t = sum(t.conductivity_k_um2 for t in good)
        theta = sum(t.theta_deg for t in good) / len(good)
        bound = any(t.severe_bore_occlusion for t in good)
        line = (f"<span style='color:#C9A227;'><b>Tilt-corrected k</b>: "
                f"<b>{k_t:.3f} µm²</b></span>"
                f"<br>&nbsp;&nbsp;<span style='color:#8A94A6;'>plate angled "
                f"{theta:.0f}° from the viewing plane · areas divided by cos θ · "
                f"this is an estimate, not a measurement</span><br>")
        if bound:
            line += ("&nbsp;&nbsp;<span style='color:#D08770;'>At this angle the "
                     "plate thickness hides part of every pore before it is "
                     "measured, so the corrected k is a <b>lower bound</b>.</span><br>")
        return line

    @staticmethod
    def _reconstruction_line(result) -> str:
        """Report partial-plate estimates as estimates, visibly separated from k.

        Refusals are shown too: a plate that could not be estimated is more
        informative than a blank, and the reason matters.
        """
        recs = [pl.reconstruction for pl in result.plates
                if getattr(pl, "reconstruction", None) is not None]
        if not recs:
            return ""
        good = [r for r in recs if r.ok and r.conductivity_k_um2 is not None]
        if not good:
            why = recs[0].notes[0] if recs[0].notes else "Not enough of the plate is visible."
            return (f"<span style='color:#C9A227;'><b>Partial-plate estimate:</b> "
                    f"declined.</span> <span style='color:#8A94A6;'>{why}</span><br>")
        k_est = sum(r.conductivity_k_um2 for r in good)
        vis = sum(r.visible_fraction for r in good) / len(good)
        area = sum(r.reconstructed_area_um2 for r in good)
        note = ""
        if len(good) < len(recs):
            note = f" ({len(recs) - len(good)} plate(s) declined)"
        return (f"<span style='color:#C9A227;'><b>Estimated intact k</b>: "
                f"<b>{k_est:.3f} µm²</b></span>"
                f"<br>&nbsp;&nbsp;<span style='color:#8A94A6;'>"
                f"{vis * 100:.0f}% of the plate was visible · estimated intact plate "
                f"area {area:.1f} µm² · this is an estimate, not a "
                f"measurement{note}</span><br>")

    @staticmethod
    def _band_line(result) -> str:
        """One line naming what each contribution band carries.

        Bands are cut by pore count, so the conductance each carries varies from
        plate to plate; that spread is the reason the display exists.
        """
        shares = [pl.contribution_band_shares for pl in result.plates
                  if len(getattr(pl, "contribution_band_shares", []) or []) == 3]
        if not shares:
            return ""
        n = len(shares)
        top, mid, low = (sum(x[i] for x in shares) / n for i in range(3))
        cp = getattr(result.params, "conductivity", None)
        t = getattr(cp, "contribution_top_pct", 15.0) if cp else 15.0
        m = getattr(cp, "contribution_mid_pct", 60.0) if cp else 60.0
        return (f"&nbsp;&nbsp;<span style='color:#8A94A6;'>"
                f"top {t:g}% of pores carry <b>{top * 100:.1f}%</b> of k · "
                f"middle {m:g}% carry {mid * 100:.1f}% · "
                f"bottom {100 - t - m:g}% carry {low * 100:.1f}%</span><br>")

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
                # Name the formula: k with and without the entrance term differ
                # by roughly a third, so the bare number is ambiguous.
                form = ("Mullendore 2010 + Sampson entrance"
                        if getattr(cp, "entrance_correction", False)
                        else "Mullendore 2010 eq. 2")
                detail = (f"<br>&nbsp;&nbsp;<span style='color:#8A94A6;'>l = "
                          f"{cp.sieve_element_length_um:g} µm · lp = "
                          f"{cp.plate_thickness_um:g} µm · {form}</span>")
            k_line = (f"<b>Sieve tube–specific conductivity</b>: "
                      f"<b>{sum(ks):.3f} µm²</b>{detail}<br>")
            k_line += self._band_line(result)
        k_line += self._reconstruction_line(result)
        k_line += self._tilt_line(result)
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
