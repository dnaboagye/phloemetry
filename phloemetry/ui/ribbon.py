"""A floating, draggable tool ribbon overlaid on the image canvas.

Holds the analysis-editing tools (delete / exclude / add pore, adjust tube /
plate) that only make sense after an analysis exists. It appears at the top-right
of the canvas once analysis runs and can be dragged anywhere within the window.
"""

from __future__ import annotations

from PySide6.QtCore import QPoint, QSize, Qt, Signal
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QToolButton,
)


class FloatingToolRibbon(QFrame):
    def __init__(self, parent):
        super().__init__(parent)
        self.setObjectName("Ribbon")
        self.setStyleSheet(
            "#Ribbon{background:#171C24;border:1px solid #2A323D;border-radius:10px;}")
        self.setCursor(Qt.OpenHandCursor)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(6, 4, 10, 4)
        lay.setSpacing(2)

        self._handle = QLabel("⠿")
        self._handle.setStyleSheet("color:#8A94A6;font-size:16px;")
        self._handle.setToolTip("Drag to move")
        lay.addWidget(self._handle)

        title = QLabel("Edit")
        title.setStyleSheet("color:#8A94A6;font-weight:600;margin-right:4px;")
        lay.addWidget(title)
        self._lay = lay
        self._drag_offset: QPoint | None = None

    def add_action(self, action: QAction) -> QToolButton:
        btn = QToolButton()
        btn.setDefaultAction(action)
        btn.setIconSize(QSize(22, 22))
        btn.setAutoRaise(True)
        self._lay.addWidget(btn)
        return btn

    def place_top_right(self, margin: int = 14):
        self.adjustSize()
        p = self.parent()
        self.move(max(margin, p.width() - self.width() - margin), margin)

    # ---- dragging (anywhere on the frame that isn't a button) ---- #
    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self._drag_offset = event.position().toPoint()
            self.setCursor(Qt.ClosedHandCursor)

    def mouseMoveEvent(self, event):
        if self._drag_offset is not None:
            new = self.mapToParent(event.position().toPoint() - self._drag_offset)
            p = self.parent()
            nx = min(max(0, new.x()), max(0, p.width() - self.width()))
            ny = min(max(0, new.y()), max(0, p.height() - self.height()))
            self.move(nx, ny)

    def mouseReleaseEvent(self, event):
        self._drag_offset = None
        self.setCursor(Qt.OpenHandCursor)


class NavRibbon(QFrame):
    """Fixed bottom-right ribbon for annotation save/navigation.

    A single open image gets just **Save**. When a project is active the ribbon
    also offers **Previous / Next / Save and next**, so the user can work down the
    QC list. Saving marks the annotation reviewed in the QC panel.
    """

    save_requested = Signal()
    save_next_requested = Signal()
    prev_requested = Signal()
    next_requested = Signal()

    def __init__(self, parent):
        super().__init__(parent)
        self.setObjectName("NavRibbon")
        self.setStyleSheet(
            "#NavRibbon{background:#171C24;border:1px solid #2A323D;border-radius:10px;}"
            "QPushButton{background:#1E2530;border:1px solid #2A323D;border-radius:6px;"
            "padding:6px 10px;font-weight:600;}"
            "QPushButton:hover{border-color:#2563EB;}"
            "QPushButton#Primary{background:#2563EB;border-color:#2563EB;color:white;}")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(8, 6, 8, 6)
        lay.setSpacing(6)

        from .icons import tool_icon
        self.btn_prev = QPushButton(tool_icon("prev"), " Previous")
        self.btn_prev.clicked.connect(self.prev_requested)
        self.btn_next = QPushButton(tool_icon("next"), " Next")
        self.btn_next.clicked.connect(self.next_requested)
        self.btn_save = QPushButton(tool_icon("save", "#FFFFFF"), " Save")
        self.btn_save.setObjectName("Primary")
        self.btn_save.clicked.connect(self.save_requested)
        self.btn_save_next = QPushButton(tool_icon("next", "#FFFFFF"), " Save and next")
        self.btn_save_next.setObjectName("Primary")
        self.btn_save_next.clicked.connect(self.save_next_requested)
        for b in (self.btn_prev, self.btn_next, self.btn_save, self.btn_save_next):
            b.setIconSize(QSize(16, 16))
        for b in (self.btn_prev, self.btn_next, self.btn_save, self.btn_save_next):
            lay.addWidget(b)
        self.set_project_mode(False)

    def set_project_mode(self, in_project: bool):
        """Project: Previous/Next/Save/Save-and-next. Single image: Save only."""
        for b in (self.btn_prev, self.btn_next, self.btn_save_next):
            b.setVisible(in_project)
        self.adjustSize()

    def place_bottom_right(self, margin: int = 14):
        self.adjustSize()
        p = self.parent()
        self.move(max(margin, p.width() - self.width() - margin),
                  max(margin, p.height() - self.height() - margin))


class ProgressRibbon(QFrame):
    """Fixed bottom-centre ribbon shown while an analysis runs.

    Displays which strategy is running (``"Classic Analysis"`` or
    ``"Model <name> is analyzing"``), the current phase, and a connected 0–100%
    bar. Hidden when idle; :meth:`start` shows it, :meth:`set_progress` advances
    it, :meth:`stop` hides it.
    """

    def __init__(self, parent):
        super().__init__(parent)
        self.setObjectName("ProgressRibbon")
        self.setStyleSheet(
            "#ProgressRibbon{background:#171C24;border:1px solid #2A323D;border-radius:10px;}"
            "QLabel{color:#E4E9F0;}"
            "QLabel#Strategy{color:#8AB4F8;font-weight:600;}"
            "QLabel#Phase{color:#8A94A6;}"
            "QProgressBar{background:#0E1218;border:1px solid #2A323D;border-radius:6px;"
            "height:14px;text-align:center;color:#E4E9F0;}"
            "QProgressBar::chunk{background:#2563EB;border-radius:5px;}")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(14, 8, 14, 8)
        lay.setSpacing(10)

        self._strategy = QLabel("Analyzing")
        self._strategy.setObjectName("Strategy")
        self._phase = QLabel("")
        self._phase.setObjectName("Phase")
        self._bar = QProgressBar()
        self._bar.setRange(0, 100)
        self._bar.setValue(0)
        self._bar.setFixedWidth(240)
        lay.addWidget(self._strategy)
        lay.addWidget(self._phase)
        lay.addWidget(self._bar)
        self.hide()

    def start(self, strategy_text: str):
        self._strategy.setText(strategy_text)
        self._phase.setText("")
        self._bar.setValue(0)
        self.adjustSize()
        self.place_bottom_center()
        self.show()
        self.raise_()

    def set_progress(self, percent: int, phase: str = ""):
        self._bar.setValue(max(0, min(100, int(percent))))
        if phase:
            self._phase.setText(phase)

    def stop(self):
        self.hide()

    def place_bottom_center(self, margin: int = 20):
        self.adjustSize()
        p = self.parent()
        x = max(margin, (p.width() - self.width()) // 2)
        y = max(margin, p.height() - self.height() - margin)
        self.move(x, y)
