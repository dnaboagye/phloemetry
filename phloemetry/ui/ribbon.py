"""A floating, draggable tool ribbon overlaid on the image canvas.

Holds the analysis-editing tools (delete / exclude / add pore, adjust tube /
plate) that only make sense after an analysis exists. It appears at the top-right
of the canvas once analysis runs and can be dragged anywhere within the window.
"""

from __future__ import annotations

from PySide6.QtCore import QPoint, QSize, Qt
from PySide6.QtGui import QAction
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QToolButton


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
