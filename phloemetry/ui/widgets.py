"""Docked side panels: calibration, analysis parameters, and results.

Panels are thin forms that emit intent via Qt signals; the main window performs
the work through :mod:`phloemetry.core`. This keeps all science in the core and
makes the panels trivially testable.
"""

from __future__ import annotations

from PySide6.QtCore import Signal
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
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..core.schema import (
    AnalysisParams,
    Calibration,
    DetectionStrategyName,
    ImageAnalysisResult,
)
from ..core.units import SUPPORTED_UNITS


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

        box = QGroupBox("Scale bar")
        form = QFormLayout(box)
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
        lay.addWidget(box)

        box2 = QGroupBox("Manual pixel size")
        form2 = QFormLayout(box2)
        self.manual = QDoubleSpinBox()
        self.manual.setRange(1e-6, 1e6)
        self.manual.setDecimals(6)
        self.manual.setValue(0.0193)
        apply_btn = QPushButton("Apply µm/px")
        apply_btn.clicked.connect(lambda: self.manual_um_per_px_applied.emit(self.manual.value()))
        form2.addRow("µm / pixel", self.manual)
        form2.addRow(apply_btn)
        lay.addWidget(box2)

        self.meta_btn = QPushButton("Use embedded metadata calibration")
        self.meta_btn.setEnabled(False)
        self.meta_btn.clicked.connect(self.use_metadata_requested)
        lay.addWidget(self.meta_btn)
        lay.addStretch(1)

    def scalebar_length(self) -> float:
        return self.length.value()

    def scalebar_unit(self) -> str:
        return self.unit.currentText()

    def set_metadata_available(self, available: bool, text: str = ""):
        self.meta_btn.setEnabled(available)
        if available and text:
            self.meta_btn.setText(f"Use embedded metadata ({text})")

    def show_calibration(self, cal: Calibration | None):
        if cal is None:
            self.current.setText("Not calibrated")
            return
        unc = f" ±{cal.rel_uncertainty*100:.1f}%" if cal.rel_uncertainty else ""
        self.current.setText(
            f"{cal.um_per_px:.5g} µm/px{unc}\nsource: {cal.source.value}")


class ParamsPanel(QWidget):
    analyze_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self)

        form = QFormLayout()
        self.strategy = QComboBox()
        self.strategy.addItems([s.value for s in DetectionStrategyName])
        form.addRow("Strategy", self.strategy)

        self.min_area = QDoubleSpinBox()
        self.min_area.setRange(0.0, 1e6)
        self.min_area.setDecimals(4)
        self.min_area.setValue(0.02)
        form.addRow("Min pore area (µm²)", self.min_area)

        self.max_diam = QDoubleSpinBox()
        self.max_diam.setRange(0.1, 100.0)
        self.max_diam.setDecimals(2)
        self.max_diam.setValue(3.0)
        form.addRow("Max pore diameter (µm)", self.max_diam)

        self.max_area = QDoubleSpinBox()
        self.max_area.setRange(0.0, 1e9)
        self.max_area.setDecimals(2)
        self.max_area.setValue(0.0)
        self.max_area.setSpecialValueText("none")
        form.addRow("Max pore area (µm²)", self.max_area)

        self.exclude_edge = QCheckBox("Exclude edge-touching pores")
        self.exclude_edge.setChecked(True)
        self.watershed = QCheckBox("Split touching pores (watershed)")
        self.watershed.setChecked(True)
        self.subtract_bg = QCheckBox("Subtract uneven background")
        self.subtract_bg.setChecked(True)
        self.clahe = QCheckBox("Local contrast (CLAHE)")
        self.clahe.setChecked(True)
        lay.addLayout(form)
        for cb in (self.exclude_edge, self.watershed, self.subtract_bg, self.clahe):
            lay.addWidget(cb)

        self.analyze_btn = QPushButton("Analyze")
        self.analyze_btn.clicked.connect(self.analyze_requested)
        lay.addWidget(self.analyze_btn)
        lay.addStretch(1)

    def params(self) -> AnalysisParams:
        p = AnalysisParams()
        p.strategy = DetectionStrategyName(self.strategy.currentText())
        p.pores.min_area_um2 = self.min_area.value()
        p.pores.max_area_um2 = self.max_area.value() or None
        p.pores.max_diameter_um = self.max_diam.value()
        p.pores.exclude_edge = self.exclude_edge.isChecked()
        p.pores.watershed = self.watershed.isChecked()
        p.preprocessing.subtract_background = self.subtract_bg.isChecked()
        p.preprocessing.clahe = self.clahe.isChecked()
        return p


class ResultsPanel(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self)
        self.summary = QLabel("No analysis yet.")
        self.summary.setWordWrap(True)
        lay.addWidget(self.summary)

        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Pore", "Area µm²", "EqDiam µm", "Excl."])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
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
        self.summary.setText(
            f"<b>Sieve tube</b> — cross-sectional area: <b>{tube_area:.2f} µm²</b><br>"
            f"&nbsp;&nbsp;perimeter: {tube_perim:.2f} µm<br>"
            f"<b>Sieve plate</b> — cross-sectional area: <b>{plate_area:.2f} µm²</b><br>"
            f"<hr><b>{s.count}</b> pores ({s.excluded_count} excluded)<br>"
            f"Mean pore area: {s.mean_area_um2:.3f} µm² · median {s.median_area_um2:.3f} · "
            f"SD {s.sd_area_um2:.3f}<br>"
            f"Total pore area: {s.total_pore_area_um2:.3f} µm²<br>"
            f"Porosity (pore area / plate area): <b>{porosity:.3f}</b>")
        self.table.setRowCount(len(result.pores))
        for row, p in enumerate(result.pores):
            self.table.setItem(row, 0, QTableWidgetItem(str(p.id)))
            self.table.setItem(row, 1, QTableWidgetItem(f"{p.area_um2:.3f}"))
            self.table.setItem(row, 2, QTableWidgetItem(f"{p.equivalent_diameter_um:.3f}"))
            self.table.setItem(row, 3, QTableWidgetItem("yes" if p.excluded else ""))
