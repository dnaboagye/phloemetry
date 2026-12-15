"""Docked side panels: calibration, analysis parameters, and results.

Panels are thin forms that emit intent via Qt signals; the main window performs
the work through :mod:`phloemetry.core`. This keeps all science in the core and
makes the panels trivially testable.
"""

from __future__ import annotations

import math

from PySide6.QtGui import QColor
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDialog,
    QDialogButtonBox,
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
    QRadioButton,
    QSizePolicy,
    QSpinBox,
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

#: The pore-area limits (µm²) an analysis starts from, as in the schema.
DEFAULT_MIN_PORE_AREA = 0.02
DEFAULT_MAX_PORE_AREA = 12.0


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
        self.header.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        # An optional value at the right end of the header (the calibration in
        # force, say), readable with the section closed.
        self.value = QLabel("", self.header)
        self.value.setAttribute(Qt.WA_TransparentForMouseEvents)
        self._value_warn = False
        hl = QHBoxLayout(self.header)
        hl.setContentsMargins(10, 0, 10, 0)
        hl.addStretch(1)
        hl.addWidget(self.value)
        self._style_value()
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
        self._style_value()

    def set_value(self, text: str, *, warn: bool = False):
        """Text shown at the right end of the header; ``warn`` draws it amber."""
        self._value_warn = warn
        self.value.setText(text)
        self._style_value()

    def _style_value(self):
        # The open header is blue, so the value needs a colour that reads on it.
        if self.header.isChecked():
            col = "#FFFFFF"
        else:
            col = "#F6BE64" if self._value_warn else "#C9D3E3"
        self.value.setStyleSheet(f"color:{col};font-weight:600;background:transparent;")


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
    """Calibration as one collapsible section, like the others in the Analyze tab.

    The header carries the calibration in force (``0.036 µm/px``), so it reads
    at a glance with the section closed. Inside, one drop-down picks the method
    (embedded metadata, a drawn scale bar, or a typed pixel size) and only that
    method's controls are shown.
    """

    scalebar_tool_requested = Signal()
    manual_um_per_px_applied = Signal(float)
    use_metadata_requested = Signal()

    METHODS = ("Embedded metadata", "Scale bar", "Manual pixel size")
    META, BAR, MANUAL = 0, 1, 2

    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self)
        # Same side margins as the sections of ParamsPanel below, and no bottom
        # margin, so the five headers line up and are evenly spaced.
        m = lay.contentsMargins()
        lay.setContentsMargins(m.left(), m.top(), m.right(), 0)

        self.section = CollapsibleSection("Calibration")
        self.section.set_value("Not calibrated", warn=True)
        body = QVBoxLayout(self.section.content)
        body.setContentsMargins(6, 8, 6, 4)

        form = QFormLayout()
        self.method = QComboBox()
        self.method.addItems(list(self.METHODS))
        self.method.setStyleSheet(_combo_qss())
        _fit_popup(self.method)
        form.addRow("Method", self.method)
        body.addLayout(form)

        # One page per method; only the chosen one is shown, so the section is
        # as tall as that method needs and no taller.
        self.pages: list[QWidget] = []
        # --- embedded metadata ---
        meta = QWidget()
        mlay = QVBoxLayout(meta)
        mlay.setContentsMargins(0, 0, 0, 0)
        self.meta_btn = QPushButton("Use embedded metadata calibration")
        self.meta_btn.setEnabled(False)
        self.meta_btn.clicked.connect(self.use_metadata_requested)
        mlay.addWidget(self.meta_btn)
        self.meta_note = QLabel("This image carries no pixel size.")
        self.meta_note.setWordWrap(True)
        self.meta_note.setStyleSheet("color:#8A94A6;")
        mlay.addWidget(self.meta_note)
        self.pages.append(meta)
        # --- scale bar ---
        bar = QWidget()
        bform = QFormLayout(bar)
        bform.setContentsMargins(0, 0, 0, 0)
        self.length = QDoubleSpinBox()
        self.length.setRange(0.0001, 1e6)
        self.length.setValue(10.0)
        self.length.setDecimals(4)
        self.unit = QComboBox()
        self.unit.addItems(list(SUPPORTED_UNITS))
        self.unit.setCurrentText("µm")
        bform.addRow("Stated length", self.length)
        bform.addRow("Unit", self.unit)
        self.draw_btn = QPushButton("Draw scale bar over image")
        self.draw_btn.clicked.connect(self.scalebar_tool_requested)
        bform.addRow(self.draw_btn)
        self.pages.append(bar)
        # --- manual pixel size ---
        manual = QWidget()
        mform = QFormLayout(manual)
        mform.setContentsMargins(0, 0, 0, 0)
        self.manual = QDoubleSpinBox()
        self.manual.setRange(1e-6, 1e6)
        self.manual.setDecimals(6)
        self.manual.setValue(0.0193)
        apply_btn = QPushButton("Apply µm/px")
        apply_btn.clicked.connect(lambda: self.manual_um_per_px_applied.emit(self.manual.value()))
        mform.addRow("µm / pixel", self.manual)
        mform.addRow(apply_btn)
        self.pages.append(manual)
        for page in self.pages:
            body.addWidget(page)
        self.method.currentIndexChanged.connect(self._show_method)

        # Where the calibration in force came from, under the method's controls.
        self.current = QLabel("")
        self.current.setWordWrap(True)
        self.current.setStyleSheet("color:#8A94A6;")
        body.addWidget(self.current)

        lay.addWidget(self.section)
        self._show_method(self.BAR)
        self.method.setCurrentIndex(self.BAR)   # sensible default before an image loads
        self.section.set_open(True)             # nothing is calibrated yet: show the way in

    def _show_method(self, index: int):
        for i, page in enumerate(self.pages):
            page.setVisible(i == index)

    def scalebar_length(self) -> float:
        return self.length.value()

    def scalebar_unit(self) -> str:
        return self.unit.currentText()

    def set_metadata_available(self, available: bool, text: str = ""):
        self.meta_btn.setEnabled(available)
        self.meta_btn.setText(
            f"Use embedded metadata ({text})" if (available and text)
            else "Use embedded metadata calibration")
        self.meta_note.setVisible(not available)
        # If the image carries a pixel size, surface that method by default.
        self.method.setCurrentIndex(self.META if available else self.BAR)

    def show_calibration(self, cal: Calibration | None):
        if cal is None:
            self.section.set_value("Not calibrated", warn=True)
            self.current.setText("")
            self.section.set_open(True)
            return
        unc = f" ±{cal.rel_uncertainty*100:.1f}%" if cal.rel_uncertainty else ""
        origin = _CAL_SOURCE_TEXT.get(cal.source, cal.source.value.replace("_", " "))
        self.section.set_value(f"{cal.um_per_px:.4g} µm/px")
        # Calibrated: the header says it all, so the section folds away.
        self.section.set_open(False)
        self.current.setText(f"In use: {cal.um_per_px:.4g} µm/px{unc}, from {origin}.")
        # Show the method that produced the calibration in force.
        self.method.setCurrentIndex(
            {CalibrationSource.MANUAL_SCALEBAR: self.BAR,
             CalibrationSource.MANUAL_ENTRY: self.MANUAL}.get(cal.source, self.META))


#: The "Covered plate parts" choices of the Analyze tab: label, schema value.
OCCLUSION_CHOICES = (
    ("Ask me", "ask"),
    ("Leave it out", "exclude"),
    ("Leave it out, estimate the whole plate", "estimate"),
    ("Count it as plate", "complete"),
    ("Do not look for it", "off"),
)


class OcclusionDialog(QDialog):
    """Ask how a sieve plate part covered by other material is to be treated.

    Two uses. For one image (``batch=False``) the four answers are the three
    treatments and "this is not an occlusion". Before a batch (``batch=True``)
    nothing has been found yet, so the answers are the three treatments,
    "decide per image during review" and "do not look for it".
    ``choice()`` is the schema value picked, or None when cancelled.
    """

    _IMAGE = (
        ("exclude", "Leave the covered part out",
         "Plate area, pore count, porosity and k describe the plate that can be "
         "seen. A covered part inside the plate outline is taken out of the plate area."),
        ("estimate", "Include the whole plate, estimating the pores under the covered part",
         "The results describe the whole plate. A covered part the plate outline "
         "goes around is added to the plate area. One inside the outline is plate "
         "area already and adds none. Either way the pores under it are estimated "
         "from the pores seen at the same distance from the plate centre."),
        ("complete", "Treat the plate as complete",
         "The covered part is counted as plate without pores, which lowers the "
         "porosity. Area is added only for a covered part the outline goes around."),
        ("dismissed", "This is not an occlusion",
         "A false detection. The plate stays as it was found and the red mask "
         "is removed."),
    )
    _BATCH = _IMAGE[:3] + (
        ("ask", "Decide for each image when I review it",
         "Covered parts are marked and left out until you decide, image by image."),
        ("off", "Do not look for covered parts",
         "No red masks. Plates are measured as the model outlines them."),
    )

    def __init__(self, message: str, *, batch: bool = False, current: str | None = None,
                 parent=None):
        super().__init__(parent)
        self.setWindowTitle("Covered sieve plate" if not batch else "Covered sieve plates")
        self.setModal(True)
        lay = QVBoxLayout(self)
        lay.setSpacing(10)
        head = QLabel(message)
        head.setWordWrap(True)
        lay.addWidget(head)
        self._group = QButtonGroup(self)
        self._values: list[str] = []
        for i, (value, title, detail) in enumerate(self._BATCH if batch else self._IMAGE):
            rb = QRadioButton(title)
            rb.setStyleSheet("font-weight:600;")
            self._group.addButton(rb, i)
            self._values.append(value)
            lay.addWidget(rb)
            note = QLabel(detail)
            note.setWordWrap(True)
            note.setStyleSheet("color:#8A94A6;margin-left:24px;")
            lay.addWidget(note)
            if value == (current or "exclude"):
                rb.setChecked(True)
        if self._group.checkedId() < 0:
            self._group.button(0).setChecked(True)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)
        self.setMinimumWidth(520)

    def choice(self) -> str | None:
        if self.result() != QDialog.Accepted:
            return None
        return self._values[self._group.checkedId()]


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
    # Re-open the decision about covered plate parts for the image on screen.
    occlusion_review_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setSpacing(8)
        # The Calibration section sits directly above, 8 px away like the rest.
        m = lay.contentsMargins()
        lay.setContentsMargins(m.left(), 8, m.right(), m.bottom())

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
            "with Arya 1 or Builder V2. Right-click inside a tube to delete it, and "
            "draw a tube with the Tube tool to add one.")
        mv.addWidget(self.all_tubes)
        self.cut_edge = QCheckBox("Follow the edge of a cut plate")
        self.cut_edge.setChecked(True)
        self.cut_edge.setToolTip(
            "On (Arya 1, Builder V2): where a sieve plate was cut through and its outline "
            "borders open lumen, that stretch is marked as the cut end. It is "
            "drawn with the cut-through estimate and tells that estimate the "
            "plate is cut, so no 'cut away' mark is needed.\n"
            "Off: no cut end is looked for.\n"
            "Builder V1 and classical detection never look for one.")
        mv.addWidget(self.cut_edge)
        lay.addWidget(self.sec_mode)
        self.sec_mode.set_open(True)         # the mode is worth seeing at a glance
        self._on_strategy_changed()          # hide the Model row until it applies

        # --- Pore selection conditions --------------------------------------
        self.sec_pores = CollapsibleSection("Pore selection conditions")
        pv = QVBoxLayout(self.sec_pores.content)
        pv.setContentsMargins(6, 8, 6, 4)
        # Pore sizes differ by more than a hundredfold between species, so the
        # two area limits are set from the pores found in each image until the
        # user types a limit of their own.
        self.auto_area = QCheckBox("Set the area limits from the image")
        self.auto_area.setChecked(True)
        self.auto_area.setToolTip(
            "On: the smallest and largest pore area are set for each image from "
            "the pores found in it (0.02 and 12 times the typical pore), and the "
            "two boxes below show the limits that were used.\n"
            "Off: the limits in the two boxes are used as they are.\n"
            "Typing a limit switches this off.")
        pv.addWidget(self.auto_area)
        pform = QFormLayout()

        self.min_area = QDoubleSpinBox()
        self.min_area.setRange(0.0, 1e6)
        self.min_area.setDecimals(4)
        self.min_area.setValue(DEFAULT_MIN_PORE_AREA)
        self.min_area.setToolTip("Anything smaller is treated as noise, not a pore.")
        pform.addRow("Min pore area (µm²)", self.min_area)

        self.max_area = QDoubleSpinBox()
        self.max_area.setRange(0.01, 1e9)
        self.max_area.setDecimals(2)
        self.max_area.setValue(DEFAULT_MAX_PORE_AREA)
        self.max_area.setToolTip("Anything larger is rejected; also sizes the detector.")
        pform.addRow("Max pore area (µm²)", self.max_area)
        # A limit the user types is theirs: it is used as typed from then on.
        for sb in (self.min_area, self.max_area):
            sb.valueChanged.connect(lambda _v: self.auto_area.setChecked(False))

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

        # --- Image processing -----------------------------------------------
        # Contrast steps first, then the two plate corrections (cut-through and
        # angle), which are built with the conductivity controls further down
        # and added to this section's layout there.
        self.sec_pre = CollapsibleSection("Image Processing")
        prev = QVBoxLayout(self.sec_pre.content)
        prev.setContentsMargins(6, 8, 6, 4)
        self.subtract_bg = QCheckBox("Subtract uneven background")
        self.subtract_bg.setChecked(True)
        self.clahe = QCheckBox("Local contrast (CLAHE)")
        self.clahe.setChecked(True)
        for cb in (self.subtract_bg, self.clahe):
            prev.addWidget(cb)
        # Material lying over a sieve plate: what to do when some is found.
        oform = QFormLayout()
        oform.setContentsMargins(0, 4, 0, 4)
        self.occlusion = QComboBox()
        for label, value in OCCLUSION_CHOICES:
            self.occlusion.addItem(label, value)
        self.occlusion.setStyleSheet(_combo_qss())
        # The field stays as narrow as the side panel; the list shows the full text.
        self.occlusion.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.occlusion.setMinimumContentsLength(12)
        _fit_popup(self.occlusion)
        self.occlusion.setToolTip(
            "A flap of cell wall or a blob of cell content often lies over part "
            "of a sieve plate. Models with a learned plate outline (Arya 1, Builder V2) "
            "mark it with a red mask.\n"
            "Ask me: decide per image; a batch asks once before it starts.\n"
            "Leave it out: plate area, porosity and k describe the visible plate.\n"
            "Leave it out, estimate the whole plate: as above, with whole-plate "
            "totals reported beside the measured ones.\n"
            "Count it as plate: the plate outline is extended over the covered "
            "part, without pores.")
        oform.addRow("Covered plate parts", self.occlusion)
        prev.addLayout(oform)
        self.occlusion_btn = QPushButton("Covered parts on this image…")
        self.occlusion_btn.setToolTip("Change what was decided for the covered plate "
                                      "parts of the image on screen.")
        self.occlusion_btn.setEnabled(False)
        self.occlusion_btn.clicked.connect(self.occlusion_review_requested)
        prev.addWidget(self.occlusion_btn)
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

        # --- the two plate corrections ---------------------------------------
        # Under "Image Processing": they correct what the image shows of the
        # plate, and the results then describe the corrected plate. Neither
        # needs the conductivity inputs (only the corrected k does).
        self.k_reconstruct = QCheckBox("Estimate plates cut through")
        self.k_reconstruct.setToolTip(
            "Plate area, pore count, total pore area and porosity are reported "
            "for the estimated intact plate.")
        prev.addWidget(self.k_reconstruct)

        self.k_show_reconstruction = QCheckBox("    Show the estimated intact plate")
        self.k_show_reconstruction.toggled.connect(self.reconstruction_view_changed)
        prev.addWidget(self.k_show_reconstruction)

        self.k_tilt = QCheckBox("Correct angled (foreshortened) plates")
        self.k_tilt.setToolTip(
            "Plate and pore areas and radii are reported with the foreshortening "
            "undone. Porosity is a ratio of two areas, so it does not change.")
        prev.addWidget(self.k_tilt)

        self.k_show_tilt = QCheckBox("    Show the plate inclination")
        self.k_show_tilt.toggled.connect(self.tilt_view_changed)
        prev.addWidget(self.k_show_tilt)

        # The pore axis ratio a flat plate of this material already shows. The
        # tilt fit cannot tell intrinsic elongation from foreshortening, so it
        # is divided out; 0.79 was set on one species.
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
        prev.addLayout(tform)

        # Turning a correction on or off re-gates its view toggle.
        for cb in (self.k_reconstruct, self.k_tilt):
            cb.toggled.connect(lambda _on: self._gate_corrections())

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
                  self.k_band_low):
            w.setEnabled(on)
        for sw in self._band_swatches:
            sw.setEnabled(on)
        # Turning something off must also drop its overlay, or a stale drawing
        # would sit on the canvas with nothing behind it.
        if not on and self.k_show_contrib.isChecked():
            self.k_show_contrib.setChecked(False)
        self._gate_corrections()

    def _gate_corrections(self):
        """The two plate corrections stand on their own, whatever k is set to.

        A view toggle is only meaningful while the thing it draws is computed.
        """
        rec, tilt = self.k_reconstruct.isChecked(), self.k_tilt.isChecked()
        self.k_show_reconstruction.setEnabled(rec)
        self.k_show_tilt.setEnabled(tilt)
        self.k_flat_ratio.setEnabled(tilt)
        for cb, live in ((self.k_show_reconstruction, rec), (self.k_show_tilt, tilt)):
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
        return bool(self.k_reconstruct.isChecked()
                    and self.k_show_reconstruction.isChecked())

    def show_tilt(self) -> bool:
        return bool(self.k_tilt.isChecked() and self.k_show_tilt.isChecked())

    def _current_strategy(self) -> str:
        return self.strategy.currentData() or DetectionStrategyName.CLASSICAL.value

    def _on_strategy_changed(self, _idx: int = 0):
        """The model picker only exists as a choice in model mode."""
        is_model = self._current_strategy() == DetectionStrategyName.MODEL.value
        self._mode_form.setRowVisible(self._model_row, is_model)
        # Several tubes per frame is a model-mode feature; classical detection
        # stays one tube per image, so the box cannot promise what it won't do.
        for name in ("all_tubes", "cut_edge"):
            box = getattr(self, name, None)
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

    # ---- per-document state -------------------------------------------- #
    def _inputs(self) -> list:
        """Every input of the panel, in a fixed order."""
        kinds = (QCheckBox, QComboBox, QSpinBox, QDoubleSpinBox)
        return [w for w in self.findChildren(QWidget) if isinstance(w, kinds)]

    def state(self) -> list:
        """What every input holds, so a document tab can put it back later.

        Each open tab keeps its own analysis settings. They are read from the
        widgets rather than from :meth:`params` so that view switches and inputs
        that are greyed out at the moment are kept too.
        """
        out = []
        for w in self._inputs():
            if isinstance(w, QCheckBox):
                out.append(w.isChecked())
            elif isinstance(w, QComboBox):
                out.append(w.currentText())
            else:
                out.append(w.value())
        return out

    def set_state(self, state) -> None:
        """Put back what :meth:`state` returned. Nothing is recomputed."""
        inputs = self._inputs()
        if not state or len(state) != len(inputs):
            return
        for w, v in zip(inputs, state):
            prev = w.blockSignals(True)
            try:
                if isinstance(w, QCheckBox):
                    w.setChecked(bool(v))
                elif isinstance(w, QComboBox):
                    i = w.findText(v)
                    if i >= 0:
                        w.setCurrentIndex(i)
                else:
                    w.setValue(v)
            finally:
                w.blockSignals(prev)
        # The signals that normally keep the panel consistent were held back.
        self._on_strategy_changed()
        data = self.model_combo.currentData()
        if data is not None:
            self._model_path = data
            self.model_combo.setToolTip(self.model_combo.currentText().strip())
        for w in (self.k_length, self.k_thickness, self.k_show_contrib, self.k_band_top,
                  self.k_band_mid, self.k_band_low, *self._band_swatches):
            w.setEnabled(self.k_enabled.isChecked())
        rec, tilt = self.k_reconstruct.isChecked(), self.k_tilt.isChecked()
        self.k_show_reconstruction.setEnabled(rec)
        self.k_show_tilt.setEnabled(tilt)
        self.k_flat_ratio.setEnabled(tilt)
        self._refresh_band_legend()

    def show_area_limits(self, pores) -> None:
        """Show the pore-area limits an analysis ran with (``result.params.pores``).

        With automatic limits the boxes show what was found for the image on
        screen, and the tick stays on. A result made with fixed limits (or
        saved before automatic limits existed) shows those and unticks it.
        """
        if pores is None:
            return
        for w, v in ((self.auto_area, bool(getattr(pores, "auto_area", False))),
                     (self.min_area, float(pores.min_area_um2)),
                     (self.max_area, float(pores.max_area_um2))):
            prev = w.blockSignals(True)
            try:
                w.setChecked(v) if isinstance(w, QCheckBox) else w.setValue(v)
            finally:
                w.blockSignals(prev)

    def params(self) -> AnalysisParams:
        p = AnalysisParams()
        p.strategy = DetectionStrategyName(self._current_strategy())
        p.model_name = self._model_path
        p.segmentation.single_tube = not (
            self.all_tubes.isChecked() and p.strategy == DetectionStrategyName.MODEL)
        p.segmentation.follow_cut_edge = self.cut_edge.isChecked()
        p.pores.auto_area = self.auto_area.isChecked()
        if p.pores.auto_area:
            # The boxes then show the limits found for the last image. Each
            # image starts from the defaults, not from another image's limits.
            p.pores.min_area_um2 = DEFAULT_MIN_PORE_AREA
            p.pores.max_area_um2 = DEFAULT_MAX_PORE_AREA
        else:
            p.pores.min_area_um2 = self.min_area.value()
            p.pores.max_area_um2 = self.max_area.value()
        p.pores.min_depth = self.min_depth.value()
        p.pores.split_merge_factor = self.split_factor.value()
        p.pores.exclude_edge = self.exclude_edge.isChecked()
        p.pores.watershed = self.watershed.isChecked()
        p.segmentation.occlusion = self.occlusion.currentData() or "ask"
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
    def _note(cls, text: str) -> str:
        """A full-width line of small muted text under a row (a reason, a caveat)."""
        return (f"<tr><td colspan='2' style='color:{cls.MUTED};font-size:11px;'>"
                f"&nbsp;&nbsp;&nbsp;{text}</td></tr>")

    @classmethod
    def _k_rows(cls, result, fig=None) -> str:
        """The conductivity block as table rows.

        k is given in both forms, the Sampson entrance term included (the
        primary figure) and omitted. With a plate correction applied it is the
        k of the corrected plate, and the k of the plate as measured follows.
        """
        from ..core import corrected as corrected_ops
        fig = fig or corrected_ops.view_figures(result)
        if fig.k_um2 is None:
            return ""
        plates = result.plates
        cp = getattr(result.params, "conductivity", None)
        corrected = bool(fig.corrections) and fig.measured_k_um2 is not None
        title = "Sieve-tube specific conductivity (k)" + (" of the corrected plate" if corrected else "")
        rows = [cls._section(title),
                cls._row("With Sampson Entrance", f"{fig.k_um2:.3f} µm²", accent=True, indent=1)]
        if fig.k_plain_um2 is not None:
            rows.append(cls._row("Without Sampson Entrance", f"{fig.k_plain_um2:.3f} µm²",
                                 accent=True, indent=1))
        if corrected:
            rows.append(cls._row("Measured, with Sampson",
                                 f"{fig.measured_k_um2:.3f} µm²", indent=1))
            if fig.measured_k_plain_um2 is not None:
                rows.append(cls._row("Measured, without Sampson",
                                     f"{fig.measured_k_plain_um2:.3f} µm²", indent=1))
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
        return "".join(rows)

    @classmethod
    def _correction_rows(cls, view) -> str:
        """What each plate correction that is switched on did, or why it did nothing.

        A correction can be on and still not apply to a plate (the plate is
        whole, or square to the viewer, or the estimate was refused). Saying so
        here is what tells the reader why the figures above did not move.
        """
        rows = []
        for pl in view.plates:
            rc = getattr(pl, "reconstruction", None)
            if rc is not None:
                ok = bool(rc.ok and rc.reconstructed_area_um2)
                rows.append(cls._row("Cut-through estimate", "applied" if ok else "not applied",
                                     accent=True))
                if ok:
                    if rc.visible_fraction is not None:
                        rows.append(cls._row("Seen share of the intact plate",
                                             f"{rc.visible_fraction * 100:.0f}%", indent=1))
                elif rc.notes:
                    rows.append(cls._note(rc.notes[-1]))
            tl = getattr(pl, "tilt", None)
            if tl is not None:
                rows.append(cls._row("Angle correction", "applied" if tl.ok else "not applied",
                                     accent=True))
                if tl.ok:
                    from ..core import corrected as corrected_ops
                    rows.append(cls._row("Plate angle", f"{tl.theta_deg:.0f}°", indent=1))
                    rows.append(cls._row("Areas multiplied by",
                                         f"{corrected_ops.area_factor(pl):.3f}", indent=1))
                    if tl.severe_bore_occlusion:
                        rows.append(cls._note(
                            "At this angle the plate thickness may hide part of each pore, "
                            "so the corrected pore areas and k may be too small."))
                elif tl.notes:
                    rows.append(cls._note(tl.notes[-1]))
        return "".join(rows)

    @classmethod
    def _tube_rows(cls, view, *, title_suffix: str = "", fig=None) -> list[str]:
        """The tube, plate and conductivity rows for one sieve tube.

        The plate rows describe the corrected plate when a plate correction is
        applied (see core/corrected.py), with the measured figures under them.
        """
        from ..core import corrected as corrected_ops
        fig = fig or corrected_ops.view_figures(view)
        tube_area = view.tubes[0].area_um2 if view.tubes else 0.0
        tube_perim = view.tubes[0].perimeter_um if view.tubes else 0.0
        rows = [
            cls._section("Sieve tube" + title_suffix),
            cls._row("Cross-sectional area", f"{tube_area:.2f} µm²"),
            cls._row("Radius (equivalent circle)", f"{cls._radius(tube_area):.2f} µm"),
            cls._row("Perimeter", f"{tube_perim:.2f} µm"),
            cls._section("Sieve plate" + title_suffix),
        ]
        if fig.corrections:
            rows.append(cls._row("Corrections applied", fig.corrections_text, accent=True))
        rows += [
            cls._row("Cross-sectional area", f"{fig.plate_area_um2:.2f} µm²"),
            cls._row("Radius (equivalent circle)", f"{fig.plate_radius_um:.2f} µm"),
            cls._row("Porosity (pore area / plate area)", f"{fig.porosity:.3f}"),
        ]
        if fig.corrections:
            rows += [
                cls._row("Area as measured", f"{fig.measured_plate_area_um2:.2f} µm²", indent=1),
                cls._row("Porosity as measured", f"{fig.measured_porosity:.3f}", indent=1),
            ]
        rows += [
            cls._occlusion_rows(view),
            cls._correction_rows(view),
            # Conductivity belongs to one tube, so it is shown per tube and
            # never added across tubes. Shown only when computed (it needs l
            # and lp from the user).
            cls._k_rows(view, fig),
        ]
        return rows

    #: How each treatment of a covered plate part reads beside its area.
    OCCLUSION_TEXT = {"ask": "not decided, left out", "exclude": "left out",
                      "estimate": "included, pores estimated",
                      "complete": "counted as plate without pores"}
    #: Where a covered part lies against the plate outline as found.
    POSITION_TEXT = {"inside": "inside the plate outline",
                     "outside": "outside the plate outline",
                     "partly": "partly inside the plate outline"}

    @classmethod
    def _occlusion_rows(cls, view) -> str:
        """Rows for the plate parts covered by other material, if any."""
        from ..core import occlusion as occlusion_ops
        rows = []
        for pl in view.plates:
            occ = [o for o in getattr(pl, "occlusions", []) or [] if o.treatment != "dismissed"]
            if not occ:
                continue
            how = ", ".join(dict.fromkeys(cls.OCCLUSION_TEXT[o.treatment] for o in occ))
            where = ", ".join(dict.fromkeys(cls.POSITION_TEXT[o.position] for o in occ))
            rows.append(cls._row("Covered by other material",
                                 f"{sum(o.area_um2 for o in occ):.2f} µm²"))
            rows.append(cls._row("Position", where, indent=1))
            rows.append(cls._row("Treatment", how, indent=1))
            # What the treatment does to the plate area. A part inside the
            # outline is plate area already: it can be taken out, never added.
            taken = sum(float(o.inside_area_um2 or 0.0) for o in occ
                        if o.treatment in occlusion_ops.LEFT_OUT and o.treatment != "estimate")
            if taken > 0.005:
                rows.append(cls._row("Area taken out of the plate", f"{taken:.2f} µm²", indent=1))
            counted = [o for o in occ if o.treatment in ("estimate", "complete")]
            if counted:
                added = sum(o.outside_area_um2 for o in counted)
                rows.append(cls._row("Area added to the plate", f"{added:.2f} µm²", indent=1))
                inside = sum(float(o.inside_area_um2 or 0.0) for o in counted)
                if inside > 0.005:
                    rows.append(cls._note(
                        f"{inside:.2f} µm² of the covered part lies inside the plate outline. "
                        "It is plate area already and is not added again."))
            whole = occlusion_ops.whole_plate(pl)
            if whole is not None:
                from ..core import corrected as corrected_ops
                rows.append(cls._row("Pores estimated under it",
                                     f"{whole['estimated_pores']:.1f}", indent=1))
                rows.append(cls._row("Their estimated area",
                                     f"{whole['estimated_pore_area_um2']:.2f} µm²", indent=1))
                if corrected_ops.CUT_THROUGH in corrected_ops.applied(pl):
                    rows.append(cls._note(
                        "The cut-through estimate is applied to this plate. Its intact plate "
                        "holds the covered part as plate that was not seen, so the figures "
                        "above come from that estimate and the covered part is not added on top."))
        return "".join(rows)

    @staticmethod
    def _radius(area_um2: float) -> float:
        """Radius of the circle with the same area (µm)."""
        return math.sqrt(max(0.0, area_um2) / math.pi)

    @classmethod
    def _pore_rows(cls, s, pores=(), *, title: str = "Pores", fig=None) -> list[str]:
        """The pore rows. With ``fig`` (core/corrected.py) they describe the
        corrected plate: areas and radii with the angle factor applied, and the
        count and total with the pores estimated in a cut-away part added."""
        # The mean of the pores' own radii, not the radius of the mean area:
        # the two differ, and it is the per-pore radius that enters k.
        radii = [cls._radius(p.area_um2) for p in pores if not p.excluded]
        mean_r = (sum(radii) / len(radii)) if radii else None
        count = f"{s.count} ({s.excluded_count} excluded)"
        total = s.total_pore_area_um2
        note = split = ""
        if fig is not None:
            s, mean_r, total = fig.stats, fig.mean_pore_radius_um, fig.total_pore_area_um2
            count = f"{s.count} ({s.excluded_count} excluded)"
            if fig.missing_pores > 0:
                # Seen plus estimated, each on its own row under the total.
                count = f"{fig.pore_count:.0f} ({s.excluded_count} excluded)"
                under_cover = "covered part" in fig.corrections and "cut-through" not in fig.corrections
                split = (cls._row("Seen", str(s.count), indent=1)
                         + cls._row("Estimated under the covered part" if under_cover
                                    else "Estimated in the missing part",
                                    f"{fig.missing_pores:.1f}", indent=1))
                note = cls._note("Radius, min, max, median, mean and SD are of the pores that were seen.")
        return [
            cls._section(title),
            cls._row("Number of Pores", count),
            split,
            cls._row("Mean pore radius (equivalent circle)",
                     f"{mean_r:.3f} µm" if mean_r is not None else "n/a"),
            cls._row("Min pore area", f"{s.min_area_um2:.3f} µm²"),
            cls._row("Max pore area", f"{s.max_area_um2:.3f} µm²"),
            cls._row("Median pore area", f"{s.median_area_um2:.3f} µm²"),
            cls._row("Mean pore area", f"{s.mean_area_um2:.3f} µm²"),
            cls._row("SD of pore area", f"{s.sd_area_um2:.3f} µm²"),
            cls._row("Total pore area", f"{total:.3f} µm²"),
            note,
        ]

    def set_result(self, result: ImageAnalysisResult | None):
        if result is None:
            self.summary.setText("No analysis yet.")
            self.table.setRowCount(0)
            return
        from ..core import corrected as corrected_ops
        from ..core.tubes import tube_views, view_tube_id
        views = tube_views(result)
        # One label: value per row, sections as small muted headings, so a
        # heading, a label and a figure never read as one run of text.
        if len(views) == 1:
            fig = corrected_ops.view_figures(result)
            rows = (self._tube_rows(result, fig=fig)
                    + self._pore_rows(result.image_stats, result.pores, fig=fig))
        else:
            # Several tubes: the same block once per tube, numbered as on the
            # image, each with its own pores.
            rows = [self._row("Sieve tubes in this image", str(len(views)))]
            for v in views:
                tid = view_tube_id(v)
                tag = f" {tid}" if tid is not None else " (no tube outline)"
                fig = corrected_ops.view_figures(v)
                rows += self._tube_rows(v, title_suffix=tag, fig=fig)
                rows += self._pore_rows(v.image_stats, v.pores, title=f"Pores of tube{tag}", fig=fig)
        self.summary.setText(
            "<table width='100%' cellspacing='0' cellpadding='1'>" + "".join(rows) + "</table>")
        plate_tube = {pl.id: pl.tube_id for pl in result.plates}
        several = len(views) > 1
        # The table lists each pore at its reported area: the measured area
        # times the angle factor of its plate (1 when that correction is off).
        factors = corrected_ops.pore_factors(result)
        self.table.setColumnCount(5 if several else 4)
        self.table.setHorizontalHeaderLabels(
            ["Pore", "Area\n(µm²)", "Eq. diam.\n(µm)", "Excluded"] + (["Tube"] if several else []))
        self.table.setRowCount(len(result.pores))
        for row, p in enumerate(result.pores):
            f = factors.get(p.id, 1.0)
            self.table.setItem(row, 0, QTableWidgetItem(str(p.id)))
            self.table.setItem(row, 1, QTableWidgetItem(f"{p.area_um2 * f:.3f}"))
            self.table.setItem(row, 2, QTableWidgetItem(
                f"{p.equivalent_diameter_um * math.sqrt(f):.3f}"))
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
