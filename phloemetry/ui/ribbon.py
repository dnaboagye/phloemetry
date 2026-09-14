"""A floating, draggable tool ribbon overlaid on the image canvas.

Holds the analysis-editing tools (delete / exclude / add pore, adjust tube /
plate) that only make sense after an analysis exists. It appears at the top-right
of the canvas once analysis runs and can be dragged anywhere within the window.
"""

from __future__ import annotations

from PySide6.QtCore import QEvent, QPoint, QSize, Qt, Signal
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QLayout,
    QProgressBar,
    QPushButton,
    QToolButton,
    QVBoxLayout,
)


class _FloatingFrame(QFrame):
    """A panel that floats over the canvas and can be dragged out of the way.

    Both ribbons share this. Dragging happens on the frame itself (the grip,
    the title, the padding); the buttons keep their clicks. The ribbon is a
    separate widget over the canvas, so moving it never reaches the canvas:
    a polygon being traced or a scale bar being drawn stays exactly where it
    was, and the tool continues once the pointer is back on the image.

    A ribbon the user has moved stays where it was put; only one that has
    never been moved is auto-placed, and either is kept inside the canvas
    when the canvas resizes.
    """

    def __init__(self, parent):
        super().__init__(parent)
        self.setCursor(Qt.OpenHandCursor)
        self._drag_offset: QPoint | None = None
        self._user_moved = False
        parent.installEventFilter(self)

    def _grip(self) -> QLabel:
        handle = QLabel("⠿")
        handle.setStyleSheet("color:#8A94A6;font-size:16px;")
        handle.setToolTip("Drag to move this ribbon")
        return handle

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
            self._user_moved = True

    def mouseReleaseEvent(self, event):
        self._drag_offset = None
        self.setCursor(Qt.OpenHandCursor)

    # ---- staying on the canvas ---- #
    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._keep_inside()

    def eventFilter(self, obj, event):
        # The canvas narrows when the side panel takes its width, after the
        # ribbon was placed against the old edge.
        if obj is self.parent() and event.type() == QEvent.Resize:
            self._keep_inside()
        return super().eventFilter(obj, event)

    def _keep_inside(self, margin: int = 14):
        """Stay within the canvas: grown after placement, or the canvas shrank."""
        p = self.parent()
        if p is None or p.width() <= 0:
            return
        x = min(self.x(), p.width() - self.width() - margin)
        y = min(self.y(), max(0, p.height() - self.height() - margin))
        if (x, y) != (self.x(), self.y()):
            self.move(max(0, x), max(0, y))


class FloatingToolRibbon(_FloatingFrame):
    def __init__(self, parent):
        super().__init__(parent)
        self.setObjectName("Ribbon")
        self.setStyleSheet(
            "#Ribbon{background:#171C24;border:1px solid #2A323D;border-radius:10px;}")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(6, 4, 10, 4)
        lay.setSpacing(2)
        # Always exactly as wide as its tools: the labels under the glyphs take
        # their width from the app stylesheet, which lands after construction,
        # and a frame sized before that clipped the last tool.
        lay.setSizeConstraint(QLayout.SetFixedSize)

        lay.addWidget(self._grip())
        title = QLabel("Edit")
        title.setStyleSheet("color:#8A94A6;font-weight:600;margin-right:4px;")
        lay.addWidget(title)
        self._lay = lay

    def add_action(self, action: QAction, label: str | None = None) -> QToolButton:
        """Add a tool: its glyph with its name underneath.

        A row of bare glyphs made the region tools (tube, plate, intact plate)
        indistinguishable at a glance; the word under each settles it. ``label``
        is the short name shown; the action's own text stays the tooltip.
        """
        btn = QToolButton()
        btn.setDefaultAction(action)
        if label:
            action.setIconText(label)
        btn.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
        btn.setIconSize(QSize(22, 22))
        btn.setAutoRaise(True)
        btn.setStyleSheet("QToolButton{font-size:10px;padding:2px 4px;min-width:44px;}")
        self._lay.addWidget(btn)
        self.adjustSize()
        return btn

    def place_top_right(self, margin: int = 14):
        if self._user_moved:
            self._keep_inside(margin)
            return
        self._lay.activate()
        self.adjustSize()
        p = self.parent()
        self.move(max(margin, p.width() - self.width() - margin), margin)


class NavRibbon(_FloatingFrame):
    """Fixed bottom-right ribbon for annotation save/navigation.

    A single open image gets just **Save**. When a project is active the ribbon
    also offers **Previous / Next / Save and next**, so the user can work down the
    QC list. Saving marks the annotation reviewed in the QC panel.
    """

    save_requested = Signal()
    save_next_requested = Signal()
    prev_requested = Signal()
    next_requested = Signal()
    export_requested = Signal()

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
        lay.setSizeConstraint(QLayout.SetFixedSize)
        lay.addWidget(self._grip())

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
        self.btn_save_next.clicked.connect(self._on_advance)
        for b in (self.btn_prev, self.btn_next, self.btn_save, self.btn_save_next):
            b.setIconSize(QSize(16, 16))
        for b in (self.btn_prev, self.btn_next, self.btn_save, self.btn_save_next):
            lay.addWidget(b)
        self._advance_mode = "next"
        self.set_project_mode(False)

    def _on_advance(self):
        """The rightmost button changes job at the end of the review list."""
        if self._advance_mode == "export":
            self.export_requested.emit()
        else:
            self.save_next_requested.emit()

    def set_advance_mode(self, mode: str):
        """Set what the rightmost button does: ``next``, ``save_export`` or ``export``.

        Reviewing runs down a list, so the last image has nowhere to go next.
        There the button becomes the obvious next action instead of a dead end:
        *Save and export results* while the image is still unreviewed, and plain
        *Export results* once everything is reviewed, since Save already exists
        beside it and would be the only thing left to repeat.
        """
        from .icons import tool_icon
        self._advance_mode = mode
        if mode == "export":
            self.btn_save_next.setIcon(tool_icon("save", "#FFFFFF"))
            self.btn_save_next.setText(" Export results")
            self.btn_save_next.setToolTip("Every image is reviewed. Export the project results.")
        elif mode == "save_export":
            self.btn_save_next.setIcon(tool_icon("save", "#FFFFFF"))
            self.btn_save_next.setText(" Save and export results")
            self.btn_save_next.setToolTip(
                "Last image in the list: save this one, then export the project results.")
        else:
            self.btn_save_next.setIcon(tool_icon("next", "#FFFFFF"))
            self.btn_save_next.setText(" Save and next")
            self.btn_save_next.setToolTip("Save this image and move to the next.")
        self.adjustSize()
        if self.parent() is not None:
            self.place_bottom_right()

    def set_project_mode(self, in_project: bool):
        """Project: Previous/Next/Save/Save-and-next. Single image: Save only."""
        for b in (self.btn_prev, self.btn_next, self.btn_save_next):
            b.setVisible(in_project)
        self.adjustSize()

    def place_bottom_right(self, margin: int = 14):
        if self._user_moved:
            self._keep_inside(margin)
            return
        self.adjustSize()
        p = self.parent()
        self.move(max(margin, p.width() - self.width() - margin),
                  max(margin, p.height() - self.height() - margin))


class ProgressRibbon(QFrame):
    """Panel shown while an analysis runs, laid out like a file-transfer dialog.

    A description of the job sits on top ("Re-analysing 8 images — Trial 1"),
    then the completion figure with the current phase beside it, then a full-width
    bar. Hidden when idle; :meth:`start` shows it, :meth:`set_progress` advances
    it, :meth:`stop` hides it.
    """

    WIDTH = 430
    cancel_requested = Signal()

    def __init__(self, parent):
        super().__init__(parent)
        self.setObjectName("ProgressRibbon")
        self.setStyleSheet(
            "#ProgressRibbon{background:#171C24;border:1px solid #2A323D;border-radius:10px;}"
            "QLabel{color:#E4E9F0;}"
            # Same palette as the rest of the app: page ground behind the bar,
            # panel line for the border, accent blue for the fill.
            "QLabel#Task{font-size:13px;}"
            "QLabel#Pct{font-size:15px;font-weight:600;color:#8AB4F8;}"
            "QLabel#Phase{color:#8A94A6;font-size:11.5px;}"
            "QProgressBar{background:#0E1218;border:1px solid #2A323D;border-radius:4px;"
            "height:16px;text-align:center;color:transparent;}"
            "QProgressBar::chunk{background:#2563EB;border-radius:3px;}"
            "QPushButton#Cancel{background:#1E2530;border:1px solid #2A323D;"
            "border-radius:6px;padding:3px 10px;color:#E4E9F0;}"
            "QPushButton#Cancel:hover{border-color:#D08770;color:#D08770;}"
            "QPushButton#Cancel:disabled{color:#8A94A6;border-color:#2A323D;}")
        self.setFixedWidth(self.WIDTH)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 12, 16, 13)
        lay.setSpacing(6)

        # Line 1: what is being done.
        self._task = QLabel("Analyzing")
        self._task.setObjectName("Task")
        self._task.setWordWrap(True)
        lay.addWidget(self._task)

        # Line 2: "N% complete" on the left, the current phase on the right.
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        self._pct = QLabel("0% complete")
        self._pct.setObjectName("Pct")
        self._phase = QLabel("")
        self._phase.setObjectName("Phase")
        row.addWidget(self._pct, 0)
        row.addStretch(1)
        row.addWidget(self._phase, 0, Qt.AlignRight | Qt.AlignVCenter)
        lay.addLayout(row)

        # Line 3: the bar, with Cancel beside it. Cancel is cooperative: the job
        # stops at its next checkpoint, so the button reads "Cancelling…" until
        # it does rather than pretending the stop was instant.
        bar_row = QHBoxLayout()
        bar_row.setContentsMargins(0, 0, 0, 0)
        bar_row.setSpacing(8)
        self._bar = QProgressBar()
        self._bar.setRange(0, 100)
        self._bar.setValue(0)
        bar_row.addWidget(self._bar, 1)
        self._cancel = QPushButton("Cancel")
        self._cancel.setObjectName("Cancel")
        self._cancel.setCursor(Qt.PointingHandCursor)
        self._cancel.clicked.connect(self._on_cancel)
        bar_row.addWidget(self._cancel, 0)
        lay.addLayout(bar_row)
        self.hide()

    def start(self, task_text: str, *, cancellable: bool = True):
        self._task.setText(task_text)
        self._phase.setText("")
        self._pct.setText("0% complete")
        self._bar.setValue(0)
        self._cancel.setVisible(cancellable)
        self._cancel.setEnabled(True)
        self._cancel.setText("Cancel")
        self._fit_height()
        self.place_bottom_center()
        self.show()
        self.raise_()

    def _on_cancel(self):
        self._cancel.setEnabled(False)
        self._cancel.setText("Cancelling…")
        self._phase.setText("Stopping after the current image")
        self.cancel_requested.emit()

    def _fit_height(self):
        """Grow to fit a description that wrapped to more than one line.

        The width is fixed, so ``adjustSize`` alone leaves the panel at its
        pre-wrap height and the first line paints outside the rounded background.
        Activating the layout first makes the wrapped height available.
        """
        lay = self.layout()
        if lay is not None:
            lay.activate()
        self.setFixedHeight(self.sizeHint().height())

    def set_progress(self, percent: int, phase: str = ""):
        pct = max(0, min(100, int(percent)))
        self._bar.setValue(pct)
        self._pct.setText(f"{pct}% complete")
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
