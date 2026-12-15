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

import sys

import cv2
import numpy as np
from PySide6.QtCore import QSize, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import (QAction, QActionGroup, QColor, QCursor, QDesktopServices,
                           QPainter, QPen)
from PySide6.QtWidgets import (
    QAbstractButton,
    QApplication,
    QDockWidget,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QFrame,
    QInputDialog,
    QMainWindow,
    QMenu,
    QMessageBox,
    QScrollArea,
    QSizePolicy,
    QStackedWidget,
    QTabBar,
    QTabWidget,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from PySide6.QtCore import QEvent

from ..core import appconfig
from ..core import (
    Project,
    UncalibratedError,
    analyze_array,
    calibration_from_scalebar,
    calibration_from_um_per_px,
    detect_pores_in_region,
    export_all,
    export_batch,
    export_project_csv,
    export_project_excel,
    export_project_pdf,
    export_single_image_csv,
    export_single_image_excel,
    export_single_image_pdf,
    load_image,
    rebuild_plate_stats,
)
from ..core import edits as edit_ops
from ..core import measure as measure_ops
from ..core import occlusion as occlusion_ops
from ..core import stats as stats_ops
from ..core import tubes as tube_ops
from ..core import updates as update_ops
from ..core.imageio import SUPPORTED_SUFFIXES, LoadedImage, probe_calibration
from ..core.project import resolve_source_images
from ..core.regions import plate_is_hull
from ..core.pipeline import (
    analyze_file,
    assign_pore_contributions,
    set_plate_conductivity,
    compute_plate_cover_estimate,
    compute_plate_reconstruction,
    compute_plate_tilt,
    find_plate_cut_edges,
    looks_for_cut_ends,
)
from ..core.schema import (
    Calibration,
    CalibrationSource,
    DetectionStrategyName,
    ImageAnalysisResult,
    MeasurementSource,
    PlateMeasurement,
    PoreMeasurement,
    TubeMeasurement,
)
from .canvas import MicrographCanvas, Tool
from .icons import tool_icon
from .ribbon import FloatingToolRibbon, NavRibbon, ProgressRibbon
from .sources import CalibrationPromptDialog, SourcePickerDialog
from .welcome import ProjectsView, WelcomeView
from .worker import AnalysisWorker
from .widgets import (AnnotationQCPanel, CalibrationPanel, OcclusionDialog, ParamsPanel,
                      ResultsPanel)

# Dark chrome for the tool rail and action bar, matching the ribbons and the
# start/Projects pages. The icons are painted in a light stroke, so the bars they
# sit on have to be dark or the glyphs wash out on a light system palette.
_CHROME_QSS = """
QToolBar#ToolRail, QToolBar#ActionBar {
    background: #171C24; border: 0px; padding: 4px; spacing: 3px;
}
QToolBar#ToolRail QToolButton, QToolBar#ActionBar QToolButton {
    color: #D7DEE8; border: 1px solid transparent; border-radius: 7px; padding: 5px 8px;
}
QToolBar#ToolRail QToolButton:hover, QToolBar#ActionBar QToolButton:hover {
    background: #232B36; border-color: #2A323D;
}
QToolBar#ToolRail QToolButton:checked, QToolBar#ActionBar QToolButton:checked {
    background: #2563EB; border-color: #2563EB; color: #FFFFFF;
}
QToolBar#ToolRail QToolButton:disabled, QToolBar#ActionBar QToolButton:disabled {
    color: #5A626F;
}
QToolBar#ToolRail::separator, QToolBar#ActionBar::separator {
    background: #2A323D; height: 1px; width: 1px; margin: 5px 3px;
}
"""

_IMAGE_FILTER = "Micrographs (*.tif *.tiff *.png *.jpg *.jpeg *.bmp)"
_RESULT_FILTER = "Excel workbook (*.xlsx);;CSV file (*.csv);;PDF report (*.pdf)"


def _busy(on: bool) -> None:
    """Show or clear the wait cursor while the window is blocked for a moment.

    Not on macOS. Qt draws its wait cursor from an image there, and building
    that image has crashed the app inside macOS (QImage::toCGImage under
    QGuiApplication::setOverrideCursor, PySide6 6.11 on macOS 27). The status bar says what is
    running, so nothing is lost by leaving the cursor alone.
    """
    if sys.platform == "darwin":
        return
    if on:
        QApplication.setOverrideCursor(Qt.WaitCursor)
    else:
        QApplication.restoreOverrideCursor()


def _ensure_ext(path: str, selected_filter: str) -> str:
    """Append the extension implied by the chosen file-dialog filter if missing."""
    import re
    m = re.search(r"\*(\.\w+)", selected_filter or "")
    ext = m.group(1) if m else ""
    if ext and not path.lower().endswith(ext):
        path += ext
    return path


class _TabCloseButton(QAbstractButton):
    """The close button of a document tab.

    A stylesheet close button can only be an image at its natural size, pushed
    against the edge of the tab. This one is a real button: an 18 px target with
    a rounded background on hover, a cross drawn at the pixel density of the
    screen, and a gap between it and the end of the tab.
    """

    SIDE, GAP = 18, 6           # the target, and the space to the right of it

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(self.SIDE + self.GAP, self.SIDE)
        self.setCursor(Qt.PointingHandCursor)
        self.setFocusPolicy(Qt.NoFocus)
        self.setToolTip("Close")
        self.setAttribute(Qt.WA_Hover, True)

    def sizeHint(self):
        return QSize(self.SIDE + self.GAP, self.SIDE)

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        hot = self.underMouse() and self.isEnabled()
        if hot:
            p.setPen(Qt.NoPen)
            p.setBrush(QColor("#3A4452" if self.isDown() else "#2A323D"))
            p.drawRoundedRect(0, 0, self.SIDE, self.SIDE, 5, 5)
        pen = QPen(QColor("#E4E9F0" if hot else "#8A94A6"), 1.6)
        pen.setCapStyle(Qt.RoundCap)
        p.setPen(pen)
        a, b = 5.5, self.SIDE - 5.5
        p.drawLine(a, a, b, b)
        p.drawLine(b, a, a, b)
        p.end()


class _SidePanelDock(QDockWidget):
    """A dock that reports its width changes (Qt has no signal for them)."""

    resized = Signal(int)
    shown = Signal()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        if e.oldSize().width() != e.size().width():
            self.resized.emit(e.size().width())

    def showEvent(self, e):
        super().showEvent(e)
        self.shown.emit()


class _SidePanelHost(QWidget):
    """Holds the side tabs at a fixed minimum width, whatever they contain.

    A dock takes its minimum width from its content, so a long label or a wide
    row would widen the panel by itself. The host answers with a constant
    instead; the content inside wraps or scrolls to the width it is given.
    """

    def __init__(self, inner: QWidget, min_width: int):
        super().__init__()
        self._min_width = int(min_width)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(inner)

    def minimumSizeHint(self):
        return QSize(self._min_width, 0)

    def sizeHint(self):
        return QSize(self._min_width, super().sizeHint().height())


class MainWindow(QMainWindow):
    # Result of an update check, delivered from its thread: (UpdateCheck, manual).
    update_checked = Signal(object, bool)

    def __init__(self):
        super().__init__()
        self._update_check_running = False
        self._update_fetch = update_ops.fetch_latest     # replaced in tests
        self.update_checked.connect(self._on_update_checked)
        self.setWindowTitle("Phloemetry — SEM sieve tube / plate morphometry")
        self.resize(1400, 900)

        self.loaded: LoadedImage | None = None
        self.calibration: Calibration | None = None
        self.result: ImageAnalysisResult | None = None
        self.project: Project | None = None

        # Undo/redo history of result snapshots.
        self._undo_stack: list = []
        self._redo_stack: list = []
        self._region_role: str | None = None   # set by Adjust Tube/Plate tools
        # With several tubes in an image, the one the last edit or right-click
        # touched. The ribbon's per-plate controls act on it.
        self._active_tube_id: int | None = None

        # Central area is a stack: welcome screen → canvas → projects tiles.
        self.canvas = MicrographCanvas(self)
        self.welcome_view = WelcomeView(self)
        self.projects_view = ProjectsView(self)
        self.stack = QStackedWidget(self)
        self.PAGE_WELCOME = self.stack.addWidget(self.welcome_view)
        self.PAGE_CANVAS = self.stack.addWidget(self.canvas)
        self.PAGE_PROJECTS = self.stack.addWidget(self.projects_view)
        # Central column = [top action bar, page stack]. Keeping the action bar
        # here rather than in the QMainWindow toolbar area lets the right-hand
        # side panel run the full height of the window.
        self._central = QWidget(self)
        cl = QVBoxLayout(self._central)
        cl.setContentsMargins(0, 0, 0, 0)
        cl.setSpacing(0)
        self._central_layout = cl
        # Open documents, Photoshop-style: one tab per open project and per
        # single image, so moving between them is a click instead of reopening.
        self.doc_tabs = QTabBar(self)
        self.doc_tabs.setObjectName("DocTabs")
        # Each tab gets its own close button (_TabCloseButton) when it is added.
        self.doc_tabs.setTabsClosable(False)
        self.doc_tabs.setMovable(True)
        self.doc_tabs.setExpanding(False)
        self.doc_tabs.setDrawBase(False)
        self.doc_tabs.setElideMode(Qt.ElideMiddle)
        self.doc_tabs.setUsesScrollButtons(True)
        # The platform style centres a bare QTabBar's tabs. Photoshop-style tabs
        # start at the left and grow rightward, so the bar sits in a strip with a
        # stretch after it: the bar takes only its natural width and the strip
        # carries the full-width bottom rule.
        self._doc_tab_strip = QWidget(self)
        self._doc_tab_strip.setObjectName("DocTabStrip")
        self._doc_tab_strip.setAttribute(Qt.WA_StyledBackground, True)
        self._doc_tab_strip.setStyleSheet(
            "#DocTabStrip{background:#11151C;border-bottom:1px solid #2A323D;}")
        strip_lay = QHBoxLayout(self._doc_tab_strip)
        strip_lay.setContentsMargins(6, 4, 6, 0)
        strip_lay.setSpacing(0)
        strip_lay.addWidget(self.doc_tabs, 0, Qt.AlignLeft | Qt.AlignBottom)
        strip_lay.addStretch(1)
        self._doc_tab_strip.hide()               # nothing open yet
        self.doc_tabs.setStyleSheet(
            "#DocTabs{background:transparent;}"
            "#DocTabs::tab{background:#171C24;color:#8A94A6;border:1px solid #2A323D;"
            "border-bottom:none;border-top-left-radius:6px;border-top-right-radius:6px;"
            "padding:6px 8px 6px 12px;margin-right:2px;max-width:280px;}"
            "#DocTabs::tab:selected{background:#1E2530;color:#E4E9F0;}"
            "#DocTabs::tab:hover{color:#E4E9F0;}"
        )
        self.doc_tabs.currentChanged.connect(self._on_doc_tab_changed)
        # What each tab that is not on screen holds: see _stash_doc.
        self._doc_states: dict[str, dict] = {}
        # Set while a tab switch is loading, so the load does not re-enter and
        # create or reselect tabs underneath itself.
        self._switching_doc = False
        cl.addWidget(self._doc_tab_strip, 0)
        cl.addWidget(self.stack, 1)
        self.setCentralWidget(self._central)
        # Right dock column spans the full height (starts at the very top).
        self.setCorner(Qt.TopRightCorner, Qt.RightDockWidgetArea)
        self.setCorner(Qt.BottomRightCorner, Qt.RightDockWidgetArea)

        self.cal_panel = CalibrationPanel()
        self.params_panel = ParamsPanel()
        self.results_panel = ResultsPanel()
        self.qc_panel = AnnotationQCPanel()
        self._build_docks()
        self._build_menu_and_toolbars()
        # The action bar is built by _build_menu_and_toolbars; seat it above the pages.
        self._central_layout.insertWidget(0, self._top_bar)
        self._build_edit_ribbon()
        self._connect_signals()
        self._connect_views()
        self._update_undo_actions()
        self._set_analyze_enabled(False)                 # enabled once an image loads
        self.show_welcome()

    # ------------------------------------------------------------------ #
    # Central-area navigation (welcome / canvas / projects)
    # ------------------------------------------------------------------ #
    def _connect_views(self):
        w, p = self.welcome_view, self.projects_view
        w.new_project.connect(self.start_project)
        w.open_project.connect(self.open_project)
        w.open_image.connect(self.open_image)
        w.analyze_folder.connect(self.annotate_into_project)
        w.project_action.connect(self._project_action)
        w.show_all_projects.connect(self.show_projects)
        p.new_project.connect(self.start_project)
        p.open_project.connect(self.open_project)
        p.project_action.connect(self._project_action)
        p.back.connect(self._leave_projects)

    # ------------------------------------------------------------------ #
    # Open-document tabs
    # ------------------------------------------------------------------ #
    # A tab is a document that stays open. The one on screen lives in the
    # window's own fields (loaded, result, calibration, undo history, the
    # analysis panel). When another tab comes forward the window puts that
    # document away under its tab key (_stash_doc) and brings the other one back
    # exactly as it was left (_restore_doc), so nothing is reloaded from disk
    # and unsaved work stays where it is. A tab that has never been shown opens
    # through the normal open path.
    def _doc_index(self, key: str) -> int:
        for i in range(self.doc_tabs.count()):
            if self.doc_tabs.tabData(i) and self.doc_tabs.tabData(i).get("key") == key:
                return i
        return -1

    def _open_doc_tab(self, kind: str, key: str, title: str):
        """Select the tab for this document, adding one if it is not open yet."""
        if self._switching_doc:
            return
        i = self._doc_index(key)
        if i < 0:
            i = self.doc_tabs.addTab(title)
            self.doc_tabs.setTabData(i, {"kind": kind, "key": key})
            self.doc_tabs.setTabToolTip(i, key)
            button = _TabCloseButton(self.doc_tabs)
            button.clicked.connect(lambda _c=False, b=button: self._close_tab_of(b))
            self.doc_tabs.setTabButton(i, QTabBar.ButtonPosition.RightSide, button)
        else:
            self.doc_tabs.setTabText(i, title)
        self._doc_tab_strip.setVisible(self.doc_tabs.count() > 0)
        self._current_doc_key = key
        if self.doc_tabs.currentIndex() != i:
            self._switching_doc = True          # already in the right context
            try:
                self.doc_tabs.setCurrentIndex(i)
            finally:
                self._switching_doc = False

    def _close_tab_of(self, button) -> None:
        """Close the tab a close button sits on (tabs can be dragged around)."""
        for i in range(self.doc_tabs.count()):
            if self.doc_tabs.tabButton(i, QTabBar.ButtonPosition.RightSide) is button:
                self._on_doc_tab_closed(i)
                return

    def _job_running(self) -> bool:
        """Whether an analysis is under way."""
        return self._worker is not None and self._worker.isRunning()

    def _select_tab_quietly(self, index: int) -> None:
        self._switching_doc = True
        try:
            self.doc_tabs.setCurrentIndex(index)
        finally:
            self._switching_doc = False

    def _stash_doc(self) -> None:
        """Put the document on screen away under its tab, exactly as it stands."""
        key = self._current_doc_key
        if key is None or self._doc_index(key) < 0:
            return
        self._doc_states[key] = {
            "project": self.project,
            "loaded": self.loaded,
            "calibration": self.calibration,
            "result": self.result,
            "dirty": self._dirty,
            "undo": list(self._undo_stack),
            "redo": list(self._redo_stack),
            "params": self.params_panel.state(),
            "annotations": self.canvas.take_annotations(),
            "view": self.canvas.view_state() if self.loaded is not None else None,
            "tool": self.canvas.tool,
            "page": self.stack.currentIndex(),
            "side_tab": self.side_tabs.currentIndex(),
            "pending_batch": self._pending_batch,
            "title": self.windowTitle(),
        }

    def _clear_document(self) -> None:
        """Nothing on screen: what a tab starts from before it opens anything."""
        self._disarm_batch()
        self.loaded = None
        self.result = None
        self.calibration = None
        self._dirty = False
        self._undo_stack.clear()
        self._redo_stack.clear()
        self._update_undo_actions()
        self.canvas.clear_image()
        self.canvas.calibration = None
        self.cal_panel.show_calibration(None)
        self.results_panel.set_result(None)
        self.ribbon.hide()
        self._set_analyze_enabled(False)
        self._sync_occlusion_button()

    def _restore_doc(self, key: str) -> bool:
        """Bring a document that was put away back on screen. False if none was."""
        st = self._doc_states.pop(key, None)
        if st is None:
            return False
        self._clear_document()
        self.project = st["project"]
        self.projects_view.set_active(self.project.root if self.project else None)
        self.loaded, self.calibration, self.result = (
            st["loaded"], st["calibration"], st["result"])
        self._dirty = st["dirty"]
        self._undo_stack[:] = st["undo"]
        self._redo_stack[:] = st["redo"]
        self.params_panel.set_state(st["params"])
        self.canvas.show_contributions = self.params_panel.show_contributions()
        self.canvas.show_reconstruction = self.params_panel.show_reconstruction()
        self.canvas.show_tilt = self.params_panel.show_tilt()
        if self.loaded is not None:
            base = self.loaded.rgb if self.loaded.rgb is not None else self.loaded.gray
            self.canvas.set_image(base, gray_for_livewire=self.loaded.analysis_gray())
            self.canvas.calibration = self.calibration
            self.canvas.put_annotations(st["annotations"])
            self.canvas.render_overlays(self.result)
            meta = self.loaded.suggested_calibration
            self.cal_panel.set_metadata_available(
                meta is not None, f"{meta.um_per_px:.5g} µm/px" if meta else "")
        self.cal_panel.show_calibration(self.calibration)
        self.results_panel.set_result(self.result)
        self._refresh_qc()
        self._set_analyze_enabled(self.loaded is not None)
        self._update_undo_actions()
        self._sync_occlusion_button()
        if self.loaded is None or st["page"] == self.PAGE_PROJECTS:
            self.show_projects()
        else:
            self.show_canvas()                  # brings the edit ribbon back too
            # After the page is shown: showing it can refit the image.
            self.canvas.set_view_state(st["view"])
        self._update_nav_ribbon()
        self.side_tabs.setCurrentIndex(st["side_tab"])
        if st["tool"] in self._tool_actions:
            self._activate_tool(st["tool"])
        if st["pending_batch"] is not None:
            self._arm_batch(*st["pending_batch"])
        self.setWindowTitle(st["title"])
        if self.loaded is not None:
            name = Path(self.loaded.path).name
            self.statusBar().showMessage(
                f"{name}: {self.result.image_stats.count} pore(s)." if self.result is not None
                else f"{name}: not analyzed yet.")
        return True

    def _confirm_leave_current(self, verb: str) -> bool:
        """Ask before unsaved edits on the open image would be lost.

        Asked when a tab is closed, not when another tab comes forward: a tab
        that is put away keeps its work (_stash_doc). Inside a project the offer
        is to save to it; for a single image, which has no project, it is to
        export. Returns False when the user cancels, and the caller leaves
        everything as it was.
        """
        if not self._dirty or self.result is None or self.loaded is None:
            return True
        name = Path(self.loaded.path).name
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Warning)
        box.setWindowTitle("Unsaved changes")
        if self.project is not None:
            box.setText(f"<b>{name}</b> has unsaved corrections.<br><br>"
                        f"Save them to the project before you {verb}?")
            save = box.addButton("Save to project", QMessageBox.AcceptRole)
        else:
            box.setText(f"<b>{name}</b> has an analysis that has not been exported."
                        f"<br><br>Export the results before you {verb}?")
            save = box.addButton("Export results…", QMessageBox.AcceptRole)
        discard = box.addButton("Don't save", QMessageBox.DestructiveRole)
        box.addButton("Cancel", QMessageBox.RejectRole)
        box.setDefaultButton(save)
        box.exec()
        clicked = box.clickedButton()
        if clicked is save:
            if self.project is not None:
                self.save_to_project()
            else:
                self.export_results()
            return not self._dirty              # still dirty means it did not happen
        if clicked is discard:
            self._dirty = False
            return True
        return False

    def _on_doc_tab_changed(self, index: int):
        if self._switching_doc or index < 0:
            return
        data = self.doc_tabs.tabData(index)
        if not data or data["key"] == self._current_doc_key:
            return
        if self._job_running():
            # The job writes into the document on screen when it ends.
            prev = self._doc_index(self._current_doc_key) if self._current_doc_key else -1
            if prev >= 0:
                self._select_tab_quietly(prev)
            self.statusBar().showMessage(
                "Wait for the analysis to finish, or cancel it, before changing tabs.")
            return
        self._stash_doc()
        self._switching_doc = True
        try:
            if not self._restore_doc(data["key"]):
                # A tab that has not been shown yet: open it the normal way.
                self._clear_document()
                if data["kind"] == "project":
                    self._open_project_path(data["key"])
                    target = self._resume_path()
                    if target:
                        self._load_path(target)
                    else:
                        self.show_projects()
                else:
                    self._detach_project()
                    self._load_path(data["key"])
            self._current_doc_key = data["key"]
        finally:
            self._switching_doc = False

    def _on_doc_tab_closed(self, index: int):
        if self._job_running():
            self.statusBar().showMessage(
                "Wait for the analysis to finish, or cancel it, before closing a tab.")
            return
        data = self.doc_tabs.tabData(index) or {}
        key = data.get("key")
        if index != self.doc_tabs.currentIndex():
            held = self._doc_states.get(key)
            if held and held["dirty"] and held["result"] is not None:
                # Unsaved work in a tab that is not on screen: show it, then ask.
                self.doc_tabs.setCurrentIndex(index)
                if self._current_doc_key != key:
                    return
        is_current = index == self.doc_tabs.currentIndex()
        if is_current and not self._confirm_leave_current("close it"):
            return
        # Remove quietly: removing the current tab makes Qt select a neighbour
        # and emit currentChanged, which would load it before this method has
        # decided what to show.
        self._switching_doc = True
        try:
            self.doc_tabs.removeTab(index)
        finally:
            self._switching_doc = False
        self._doc_states.pop(key, None)
        if self.doc_tabs.count() == 0:
            self._doc_tab_strip.hide()
            self._detach_project()
            self._clear_document()
            self._current_doc_key = None
            self.show_welcome()
            return
        self._doc_tab_strip.setVisible(True)
        if is_current:
            self._current_doc_key = None        # nothing to put away now
            self._on_doc_tab_changed(self.doc_tabs.currentIndex())

    def _detach_project(self):
        """Leave the current project without touching anything on disk.

        A single image is its own document. If the project stayed attached, the
        resume point written on load would lead it to an unrelated image.
        """
        self._disarm_batch()
        self.project = None
        self.qc_panel.set_items([])
        self.projects_view.set_active(None)
        self._update_nav_ribbon()

    def show_welcome(self):
        self.welcome_view.refresh()
        self.stack.setCurrentIndex(self.PAGE_WELCOME)
        self._set_work_ui_visible(False)
        self.statusBar().showMessage("Start or open a project, or analyze a single image.")

    def show_canvas(self):
        self.stack.setCurrentIndex(self.PAGE_CANVAS)
        self._set_work_ui_visible(True)
        # The edit ribbon is hidden while off-canvas; bring it back whenever there
        # is a result to correct, so returning from Projects restores the tools.
        if self.result is not None:
            self._show_edit_ribbon()

    def _show_edit_ribbon(self):
        """Reveal the floating correction tools over the image."""
        self._sync_partial_action()
        self.ribbon.show()
        self.ribbon.place_top_right()
        self.ribbon.raise_()

    def show_projects(self):
        self.projects_view.set_active(self.project.root if self.project else None)
        self.projects_view.refresh()
        self.stack.setCurrentIndex(self.PAGE_PROJECTS)
        # Keep the side panel: Annotations is how you pick an image to review.
        self._set_work_ui_visible(False, side_panel=True)

    def _leave_projects(self):
        """Close the Projects tab: back to the image if one is open, else welcome."""
        if self.loaded is not None:
            self.show_canvas()
        else:
            self.show_welcome()

    def _set_work_ui_visible(self, on: bool, side_panel: bool | None = None):
        """Hide image-editing chrome off the canvas page.

        ``side_panel`` defaults to ``on``; the Projects page keeps the panel so the
        Annotations tab (the project navigator) stays reachable there.
        """
        for bar in (getattr(self, "_tool_rail", None), getattr(self, "_top_bar", None)):
            if bar is not None:
                bar.setVisible(on)
        dock = getattr(self, "_side_dock", None)
        if dock is not None:
            dock.setVisible(on if side_panel is None else side_panel)
        if not on:
            for r in (getattr(self, "ribbon", None), getattr(self, "nav_ribbon", None),
                      getattr(self, "progress_ribbon", None)):
                if r is not None:
                    r.hide()

    # ------------------------------------------------------------------ #
    # Side-panel tab order. Analyze is always first: it is where every run starts.
    TAB_ANALYZE, TAB_RESULTS, TAB_QC = 0, 1, 2

    def _build_docks(self):
        """One side panel with three tabs, instead of three docks that collide."""
        # --- Analyze tab: calibration first, then the analysis parameters. ---
        analyze_body = QWidget()
        abl = QVBoxLayout(analyze_body)
        abl.setContentsMargins(0, 0, 0, 0)
        abl.setSpacing(0)
        # Calibration is one collapsible section like the four below it.
        abl.addWidget(self.cal_panel)
        abl.addWidget(self.params_panel)
        abl.addStretch(1)

        analyze_scroll = QScrollArea()
        analyze_scroll.setWidgetResizable(True)
        analyze_scroll.setFrameShape(QFrame.NoFrame)
        # Scroll vertically only: the controls should fit the panel width.
        analyze_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        analyze_scroll.setWidget(analyze_body)

        self.side_tabs = QTabWidget()
        self.side_tabs.addTab(analyze_scroll, "Analyze")
        self.side_tabs.addTab(self.results_panel, "Results")
        self.side_tabs.addTab(self.qc_panel, "Annotations")
        self.side_tabs.setTabToolTip(
            self.TAB_QC, "Review a project's images — available when a project is open.")

        dock = self._side_dock = _SidePanelDock(self)
        # The host keeps the panel's content from dictating its width: a long
        # results line or a wide row would push the whole dock wider (and
        # back) as the text changed. The width is the user's: the default until
        # they drag the splitter, then whatever they set, remembered in prefs.
        host = _SidePanelHost(self.side_tabs, self.SIDE_PANEL_MIN_WIDTH)
        dock.setWidget(host)
        dock.setMinimumWidth(self.SIDE_PANEL_MIN_WIDTH)
        dock.setAllowedAreas(Qt.RightDockWidgetArea | Qt.LeftDockWidgetArea)
        # No title bar: the tabs label themselves, it cannot be dragged into the
        # way of anything, and the panel reaches the very top of the window.
        dock.setTitleBarWidget(QWidget())
        dock.setFeatures(QDockWidget.NoDockWidgetFeatures)
        self.addDockWidget(Qt.RightDockWidgetArea, dock)
        self._side_width = self._stored_side_width()
        self._side_width_tried: tuple | None = None
        dock.resized.connect(self._on_side_dock_resized)
        dock.shown.connect(self._on_side_dock_shown)

        self.qc_panel.open_requested.connect(self._qc_open)
        self.qc_panel.refresh_requested.connect(self._refresh_qc)
        self._update_qc_tab_enabled()

    # ---- side panel width ------------------------------------------------
    SIDE_PANEL_MIN_WIDTH = 340
    SIDE_PANEL_DEFAULT_WIDTH = 380

    def _stored_side_width(self) -> int:
        try:
            w = int(appconfig.get_pref("side_panel_width", self.SIDE_PANEL_DEFAULT_WIDTH))
        except (TypeError, ValueError):
            w = self.SIDE_PANEL_DEFAULT_WIDTH
        return max(self.SIDE_PANEL_MIN_WIDTH, w)

    def _apply_side_width(self):
        """Ask the layout for the wanted width, once per (width, window size).

        ``resizeDocks`` is a request: if the window is too narrow the layout
        keeps what fits, and asking again on the resize that follows would loop.
        """
        key = (self._side_width, self.width(), self.height())
        if self._side_width_tried == key:
            return
        self._side_width_tried = key
        self._side_width_settled = None
        self.resizeDocks([self._side_dock], [self._side_width], Qt.Horizontal)

    def _on_side_dock_resized(self, width: int):
        """Content changes may not move the panel; only the user's drag may."""
        if width == self._side_width:
            self._side_width_settled = width
            return
        if QApplication.mouseButtons() & Qt.LeftButton:
            return                      # a splitter drag in progress: theirs
        if width == getattr(self, "_side_width_settled", None):
            return                      # what the layout could give last time
        if self._side_width_tried is not None:
            # This resize was not our doing (the last request already had its
            # answer), so the request is worth making again.
            self._side_width_tried = None
        self._side_width_settled = width
        QTimer.singleShot(0, self._apply_side_width)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        # A window that was too narrow for the panel and has grown again gives
        # it its width back; the dock itself does not resize until asked.
        dock = getattr(self, "_side_dock", None)
        if (dock is not None and dock.isVisible() and dock.width() != self._side_width
                and not (QApplication.mouseButtons() & Qt.LeftButton)):
            QTimer.singleShot(0, self._apply_side_width)

    def event(self, e):
        handled = super().event(e)
        # QMainWindow moves its dock separators itself, so the end of a drag is
        # a mouse release on the window with the dock at a new width.
        if e.type() == QEvent.MouseButtonRelease and getattr(self, "_side_dock", None) is not None:
            w = self._side_dock.width()
            if w != self._side_width and w >= self.SIDE_PANEL_MIN_WIDTH:
                self._side_width = w
                self._side_width_tried = None
                try:
                    appconfig.set_pref("side_panel_width", int(w))
                except OSError:
                    pass
        return handled

    def _on_side_dock_shown(self):
        # The panel is hidden on the welcome and projects pages, and a hidden
        # dock cannot be sized; size it each time it comes back.
        self._side_width_tried = None
        QTimer.singleShot(0, self._apply_side_width)

    def _update_qc_tab_enabled(self):
        """Annotations only makes sense across several images, i.e. in a project."""
        on = self.project is not None and bool(self._nav_paths())
        self.side_tabs.setTabEnabled(self.TAB_QC, on)
        if not on and self.side_tabs.currentIndex() == self.TAB_QC:
            self.side_tabs.setCurrentIndex(self.TAB_ANALYZE)

    def _show_tab(self, index: int):
        if self.side_tabs.isTabEnabled(index):
            self.side_tabs.setCurrentIndex(index)

    def _build_menu_and_toolbars(self):
        m = self.menuBar()
        # Persistent Review action (created before the menus reference it) so its
        # Ctrl+R shortcut isn't duplicated when the Projects menu is rebuilt.
        self.act_review = QAction("Review annotations", self)
        self.act_review.setShortcut("Ctrl+R")
        self.act_review.triggered.connect(self.review_annotations)
        self.addAction(self.act_review)

        filemenu = m.addMenu("&File")
        self._act("Open image…", filemenu, self.open_image, "Ctrl+O")
        filemenu.addSeparator()
        self._act("Start new project…", filemenu, self.start_project)
        self._act("Open project…", filemenu, self.open_project)
        self._act("Analyze images into project…", filemenu, self.annotate_into_project)
        self._act("Add images or folders to project…", filemenu, self.add_to_project)
        self._act("Batch analyze folder…", filemenu, self.batch_analyze, "Ctrl+B")
        filemenu.addSeparator()
        self._act("Save to project", filemenu, self.save_to_project, "Ctrl+S")
        self._act("Export results…", filemenu, self.export_results, "Ctrl+E")
        self._act("Export project results…", filemenu, self.export_project_results)
        filemenu.addSeparator()
        self._act("Quit", filemenu, self.close, "Ctrl+Q")

        # Projects menu — the returnable list of projects (+ quick actions).
        # Populated now (so it's visible in the native macOS menu bar) and
        # refreshed each time it opens.
        self._projects_menu = m.addMenu("&Projects")
        self._projects_menu.aboutToShow.connect(self._build_projects_menu)
        self._build_projects_menu()

        helpmenu = m.addMenu("&Help")
        about = helpmenu.addAction(f"Phloemetry {update_ops.__version__}")
        about.setEnabled(False)
        about.setMenuRole(QAction.NoRole)        # keep it here, not in the macOS app menu
        helpmenu.addSeparator()
        self.act_check_updates = self._act("Check for updates…", helpmenu,
                                           lambda: self.check_for_updates(manual=True))
        self.act_check_updates.setMenuRole(QAction.NoRole)
        self.act_auto_updates = QAction("Check for updates automatically", self, checkable=True)
        self.act_auto_updates.setMenuRole(QAction.NoRole)
        self.act_auto_updates.setChecked(update_ops.auto_check_enabled())
        self.act_auto_updates.setToolTip(
            "Once a day at start-up, ask GitHub whether a newer Phloemetry has been "
            "released. Nothing about you or your images is sent.")
        self.act_auto_updates.toggled.connect(update_ops.set_auto_check_enabled)
        helpmenu.addAction(self.act_auto_updates)

        # Left vertical tool rail (Photoshop-style). All tools live here.
        rail = self._tool_rail = QToolBar("Tools", self)
        rail.setObjectName("ToolRail")
        rail.setMovable(False)
        rail.setStyleSheet(_CHROME_QSS)
        rail.setOrientation(Qt.Vertical)
        rail.setIconSize(QSize(24, 24))
        self.addToolBar(Qt.LeftToolBarArea, rail)
        self._tool_group = QActionGroup(self)
        self._tool_group.setExclusive(True)
        self._tool_actions: dict[Tool, QAction] = {}

        groups = [
            [("Hand — pan / scroll", Tool.VIEW, "hand"),
             ("Magnifier — zoom", Tool.ZOOM, "zoom")],
            [("Scale bar — calibrate", Tool.SCALEBAR, "scalebar")],
            [("Straight line — measure", Tool.MEASURE_LINE, "line"),
             ("Segmented line — measure", Tool.MEASURE_POLYLINE, "polyline"),
             ("Angle — measure", Tool.MEASURE_ANGLE, "angle")],
            [("Magnetic lasso", Tool.DRAW_MAGNETIC, "lasso"),
             ("Paintbrush — freehand region", Tool.DRAW_FREEHAND, "freehand"),
             ("Polygon region", Tool.DRAW_POLYGON, "polygon"),
             ("Ellipse region", Tool.DRAW_ELLIPSE, "ellipse")],
            [("Text annotation", Tool.TEXT, "text"),
             ("Arrow annotation", Tool.ARROW, "arrow")],
        ]
        for gi, group in enumerate(groups):
            if gi:
                rail.addSeparator()
            for tip, tool, icon in group:
                act = QAction(tool_icon(icon), tip, self, checkable=True)
                act.setToolTip(tip)
                act.triggered.connect(lambda _=False, t=tool: self.canvas.set_tool(t))
                self._tool_group.addAction(act)
                rail.addAction(act)
                self._tool_actions[tool] = act
        self._tool_actions[Tool.VIEW].setChecked(True)

        # Top action bar: Home/Projects + Undo/Redo + layer toggles. It lives inside
        # the central column (not in the QMainWindow top toolbar area) so it spans
        # only the canvas and the side panel can reach the very top of the window.
        top = self._top_bar = QToolBar("Actions", self)
        top.setObjectName("ActionBar")
        top.setMovable(False)
        top.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        top.setIconSize(QSize(18, 18))
        top.setStyleSheet(_CHROME_QSS)
        home = self._act("Home", top, self.show_welcome)
        home.setIcon(tool_icon("home"))
        self.act_projects = QAction(tool_icon("projects"), "Projects", self)
        self.act_projects.setToolTip("Browse all projects (Ctrl+P)")
        self.act_projects.setShortcut("Ctrl+P")
        self.act_projects.triggered.connect(self.show_projects)
        top.addAction(self.act_projects)
        top.addSeparator()
        self.act_undo = self._act("Undo", top, self.undo, "Ctrl+Z")
        self.act_undo.setIcon(tool_icon("undo"))
        self.act_redo = self._act("Redo", top, self.redo, "Ctrl+Shift+Z")
        self.act_redo.setIcon(tool_icon("redo"))
        # Also accept Ctrl+Y for redo (common on Windows).
        redo_alt = QAction(self); redo_alt.setShortcut("Ctrl+Y")
        redo_alt.triggered.connect(self.redo); self.addAction(redo_alt)
        top.addSeparator()
        for label, attr in [("Tubes", "show_tubes"), ("Plates", "show_plates"),
                            ("Pores", "show_pores"), ("Labels", "show_labels")]:
            a = QAction(label, self, checkable=True)
            a.setChecked(True)
            a.triggered.connect(lambda checked, at=attr: self._toggle_layer(at, checked))
            top.addAction(a)
        # No Analyze action here: the Analyze tab's button is the single entry point.

    def _set_analyze_enabled(self, on: bool):
        """Analyze lives only in the Analyze tab now."""
        self.params_panel.analyze_btn.setEnabled(on)

    def _build_edit_ribbon(self):
        """Floating, draggable ribbon of analysis-editing tools (shown after analysis)."""
        self.ribbon = FloatingToolRibbon(self.canvas)
        specs = [
            ("Delete", "Delete pore — click a pore to remove it", Tool.DELETE_PORE, "delete"),
            ("Exclude", "Exclude pore — click a pore to leave it out of the statistics, "
             "click again to include it", Tool.EXCLUDE_PORE, "exclude"),
            ("Wand", "Add pore (magic wand) — click a dark hole", Tool.ADD_PORE_WAND, "brush"),
            ("Outline", "Add pore (polygon) — click around a pore, double-click to close",
             Tool.ADD_PORE_POLYGON, "add_pore_poly"),
            ("Tube", "Adjust tube — click around the tube, double-click to close; "
             "the plate and pores are re-detected inside it", Tool.ADJUST_TUBE, "tube_adj"),
            ("Plate", "Adjust plate — click around the plate, double-click to close; "
             "the pores are re-detected inside it", Tool.ADJUST_PLATE, "plate_adj"),
            ("Intact", "Trace intact plate — outline the whole plate as it would be without "
             "the cut or overhang; the reconstruction uses it and it becomes training data",
             Tool.ADJUST_INTACT, "intact_adj"),
            ("Covered", "Draw covered part: click around material lying over the plate, "
             "double-click to close. It is left out of the plate and pores under it are "
             "not counted; right-click it to change that or remove it",
             Tool.DRAW_OCCLUSION, "occlusion"),
        ]
        for label, tip, tool, icon in specs:
            act = QAction(tool_icon(icon), tip, self, checkable=True)
            act.setToolTip(tip)
            act.triggered.connect(lambda _=False, t=tool: self._activate_tool(t))
            self._tool_group.addAction(act)
            self._tool_actions[tool] = act
            self.ribbon.add_action(act, label)
        # Not a tool: a judgement about the plate. Geometry alone cannot tell a
        # large cutaway from a small plate in an oblique tube, so the reviewer
        # says which, and the reconstruction gates yield to that.
        self.act_partial = QAction(tool_icon("cutaway"), "Plate is cut away or occluded",
                                   self, checkable=True)
        self.act_partial.setToolTip(
            "Mark this plate as cut through or hidden. Reconstruction then runs even "
            "where its own checks would refuse; tracing the intact outline is better.")
        self.act_partial.toggled.connect(self._toggle_partial)
        self.ribbon.add_action(self.act_partial, "Cut away")
        self.ribbon.hide()

        # Fixed bottom-right ribbon: save / navigate annotations.
        self.nav_ribbon = NavRibbon(self.canvas)
        self.nav_ribbon.save_requested.connect(self._nav_save)
        self.nav_ribbon.save_next_requested.connect(self._nav_save_next)
        self.nav_ribbon.prev_requested.connect(lambda: self._nav_go(-1))
        self.nav_ribbon.next_requested.connect(lambda: self._nav_go(+1))
        self.nav_ribbon.export_requested.connect(self.export_project_results)
        self.canvas.resized.connect(self.nav_ribbon.place_bottom_right)
        self.nav_ribbon.hide()

        # Progress ribbon (bottom-centre), shown only while an analysis runs.
        # Parented to the page stack rather than the canvas, so it shows on the
        # welcome and Projects pages too. As a child of the canvas it was simply
        # off-screen whenever a batch was started from those pages, which read as
        # the analysis having stalled.
        self.progress_ribbon = ProgressRibbon(self.stack)
        self.progress_ribbon.cancel_requested.connect(self._cancel_worker)
        self.stack.installEventFilter(self)
        self._worker = None            # keep a ref so the QThread isn't GC'd mid-run
        self._pending_batch = None     # a batch waiting for the user to press Analyze
        self._dirty = False            # unsaved edits on the image on screen
        self._current_doc_key = None   # tab key of the document on screen

    # ------------------------------------------------------------------ #
    # Annotation save / navigation (bottom-right ribbon, keyed to the QC list)
    # ------------------------------------------------------------------ #
    def _nav_paths(self) -> list[str]:
        """Project image paths in the same order the QC panel lists them.

        Reads the index rather than parsing every annotation JSON: this runs on
        each project activation and on every step through the review list.
        """
        if self.project is None:
            return []
        return [i["path"] for i in self.project.qc_items()]

    def _update_nav_ribbon(self):
        paths = self._nav_paths()
        in_project = len(paths) > 1
        self.nav_ribbon.set_project_mode(in_project)
        if in_project:
            self.nav_ribbon.set_advance_mode(self._advance_mode(paths))
        if self.loaded is not None:
            self.nav_ribbon.show()
            self.nav_ribbon.place_bottom_right()
        else:
            self.nav_ribbon.hide()

    def _advance_mode(self, paths: list[str]) -> str:
        """What the rightmost nav button should do from where we are now.

        Only the last image in the review list changes it: there is nothing to
        advance to, so the button becomes the export that would otherwise be
        hunted for in a menu. Once every image is reviewed the Save half is
        redundant, since Save sits right beside it.
        """
        if self.loaded is None or not paths:
            return "next"
        cur = str(Path(self.loaded.path).resolve())
        last = str(Path(paths[-1]).resolve())
        if cur != last:
            return "next"
        items = self.project.qc_items() if self.project is not None else []
        present = [i for i in items if not i["missing"]]
        all_reviewed = bool(present) and all(i["reviewed"] for i in present)
        return "export" if all_reviewed else "save_export"

    def _nav_save(self):
        """Save the current annotation and mark it reviewed in the QC list."""
        if self.result is None or self.loaded is None:
            QMessageBox.information(self, "Nothing to save", "Analyze an image first.")
            return
        self.result.reviewed = True      # pressing Save = "I have reviewed this"
        self.save_to_project()           # persists + refreshes the QC panel
        self._update_nav_ribbon()        # last image may now read "Export results"

    def _nav_save_next(self):
        self._nav_save()
        # On the last image the button is "Save and export results", so there is
        # nowhere to advance to; export instead of reporting "end of the list".
        if self._advance_mode(self._nav_paths()) in ("save_export", "export"):
            self.export_project_results()
            return
        self._nav_go(+1)

    def _nav_go(self, delta: int):
        paths = self._nav_paths()
        if not paths or self.loaded is None:
            return
        cur = str(Path(self.loaded.path).resolve())
        idx = next((i for i, p in enumerate(paths)
                    if str(Path(p).resolve()) == cur), None)
        if idx is None:
            idx = 0 if delta > 0 else len(paths) - 1
            j = idx
        else:
            j = idx + delta
        if not (0 <= j < len(paths)):
            self.statusBar().showMessage(
                "Start of the list." if delta < 0 else "End of the list.")
            return
        if not Path(paths[j]).exists():
            self.statusBar().showMessage(f"Image missing: {Path(paths[j]).name}")
            return
        self._load_path(paths[j])

    # ------------------------------------------------------------------ #
    # Updates (core/updates.py does the asking; nothing is installed here)
    # ------------------------------------------------------------------ #
    def schedule_update_check(self, delay_ms: int = 4000):
        """Run the once-a-day automatic check shortly after start-up.

        Called by the application entry point, not by ``__init__``, so a window
        built in a test or a script never goes to the network by itself.
        """
        if update_ops.auto_check_due():
            QTimer.singleShot(delay_ms, lambda: self.check_for_updates(manual=False))

    def check_for_updates(self, manual: bool = True):
        """Ask GitHub for the latest release without blocking the window.

        An automatic check stays silent unless there is something new; a check
        the user asked for always reports what it found.
        """
        if self._update_check_running:
            return
        self._update_check_running = True
        if manual:
            self.statusBar().showMessage("Checking GitHub for a newer version…")
        fetch = self._update_fetch

        def run():
            result = update_ops.check(fetch=fetch)
            try:
                self.update_checked.emit(result, manual)
            except RuntimeError:            # the window closed while we were asking
                pass

        import threading
        # A daemon thread: quitting the app never waits for a slow network.
        threading.Thread(target=run, name="phloemetry-update-check", daemon=True).start()

    def _on_update_checked(self, result, manual: bool):
        self._update_check_running = False
        if result.status != "error":
            update_ops.record_checked()
        if result.available:
            if not manual and update_ops.is_skipped(result.release):
                return
            self.statusBar().showMessage(result.message)
            self._offer_update(result)
        elif manual:
            self.statusBar().showMessage(result.message)
            if result.status == "error":
                self._tell("Could not check for updates",
                           f"{result.message}\n\nReleases are listed at {update_ops.RELEASES_PAGE}",
                           warning=True)
            else:
                self._tell("No update available", result.message)

    def _offer_update(self, result):
        """Say what is new and act on the answer: download, read, skip or leave."""
        rel, asset = result.release, result.installer
        choice = self._ask_update(result)
        if choice == "download":
            self._open_url(asset.url if asset is not None else rel.url)
            if asset is None:
                msg = ("The release page is open in your browser; this release has no "
                       "installer for this computer.")
            elif asset.name.lower().endswith(".dmg"):
                msg = (f"Your browser is downloading {asset.name}. Quit Phloemetry, open "
                       "the disk image and drag Phloemetry onto Applications to replace it.")
            else:
                msg = (f"Your browser is downloading {asset.name}. Quit Phloemetry, unzip "
                       "it and use the new folder in place of the old one.")
            self.statusBar().showMessage(msg)
            self._tell(f"Downloading Phloemetry {rel.label}", msg +
                       "\n\nProjects and annotations are kept in their own folders and "
                       "are not touched by replacing the app.")
        elif choice == "notes":
            self._open_url(rel.url)
        elif choice == "skip":
            update_ops.skip_version(rel)
            self.statusBar().showMessage(
                f"Phloemetry {rel.label} will not be announced again. "
                "Help > Check for updates still shows it.")

    def _ask_update(self, result) -> str:
        """The update dialog. Returns "download", "notes", "skip" or "later"."""
        rel, asset = result.release, result.installer
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Information)
        box.setWindowTitle("Update available")
        box.setTextFormat(Qt.PlainText)             # release notes are text, never markup
        box.setText(f"Phloemetry {rel.label} is available. You have {result.current}.")
        info = []
        if rel.published:
            info.append(f"Released {rel.published[:10]}.")
        if asset is not None:
            mb = f" ({asset.size / 1e6:.0f} MB)" if asset.size else ""
            info.append(f"Installer for this computer: {asset.name}{mb}.")
        else:
            info.append("This release has no installer for this computer; "
                        "the release page lists what there is.")
        info.append("Phloemetry does not install anything itself: the download opens in "
                    "your web browser.")
        box.setInformativeText("\n".join(info))
        if rel.notes:
            box.setDetailedText(rel.notes[:6000])
        download = box.addButton("Download" if asset is not None else "Open release page",
                                 QMessageBox.AcceptRole)
        notes = box.addButton("What's new", QMessageBox.HelpRole)
        skip = box.addButton("Skip this version", QMessageBox.DestructiveRole)
        box.addButton("Later", QMessageBox.RejectRole)
        box.setDefaultButton(download)
        box.exec()
        clicked = box.clickedButton()
        return {download: "download", notes: "notes", skip: "skip"}.get(clicked, "later")

    def _tell(self, title: str, text: str, *, warning: bool = False):
        (QMessageBox.warning if warning else QMessageBox.information)(self, title, text)

    def _open_url(self, url: str):
        """Hand an address to the web browser (GitHub release pages and files only)."""
        if str(url).startswith("https://github.com/"):
            QDesktopServices.openUrl(QUrl(url))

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
        self.params_panel.contribution_view_changed.connect(self._on_contribution_view)
        self.params_panel.reconstruction_view_changed.connect(self._on_reconstruction_view)
        self.params_panel.tilt_view_changed.connect(self._on_tilt_view)
        self.params_panel.conductivity_changed.connect(self._on_conductivity_changed)
        self.params_panel.occlusion_review_requested.connect(
            lambda: self._ask_occlusions(only_pending=False))
        self.params_panel.band_colors_changed.connect(self._on_band_colors)
        # Apply whatever the user chose last session.
        self._on_band_colors(self.params_panel.band_colors())

        self.canvas.scalebar_drawn.connect(self._on_scalebar_drawn)
        self.canvas.pore_delete_requested.connect(self._delete_pore)
        self.canvas.pore_toggle_requested.connect(self._toggle_pore)
        self.canvas.pore_wand_requested.connect(self._wand_add_pore)
        self.canvas.region_completed.connect(self._on_region_completed)
        self.canvas.context_requested.connect(self._on_canvas_context)
        self.canvas.status.connect(lambda s: self.statusBar().showMessage(s))

    def _activate_tool(self, tool: Tool):
        # Adjust Tube/Plate reuse the magnetic-lasso interaction but pre-set the role
        # so completing the trace applies directly (no popup).
        self._region_role = {Tool.ADJUST_TUBE: "tube",
                             Tool.ADJUST_PLATE: "plate",
                             Tool.ADJUST_INTACT: "intact",
                             Tool.DRAW_OCCLUSION: "occlusion",
                             Tool.ADD_PORE_POLYGON: "pore"}.get(tool)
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
        i = self._doc_index(path)
        if i >= 0:
            self.doc_tabs.setCurrentIndex(i)     # already open: bring its tab forward
            return
        if self._job_running():
            self.statusBar().showMessage(
                "Wait for the analysis to finish, or cancel it, before opening an image.")
            return
        # The document on screen keeps its tab and its work.
        previous = self._current_doc_key
        self._stash_doc()
        # A single image is its own document. Leaving the project attached wrote
        # this image as the project's resume point, so reopening the project
        # landed on an image that was never part of it.
        self._detach_project()
        before = self.loaded
        self._load_path(path)
        if self.loaded is before:               # it did not load: stay where we were
            if previous is not None:
                self._switching_doc = True
                try:
                    self._restore_doc(previous)
                finally:
                    self._switching_doc = False
            return
        self._open_doc_tab("image", path, Path(path).name)

    def _load_path(self, path: str):
        self._disarm_batch()                       # opening an image is a different job
        try:
            self.loaded = load_image(path)
        except Exception as e:
            QMessageBox.critical(self, "Load failed", f"{type(e).__name__}: {e}")
            return
        self.result = None
        self.calibration = None
        self._dirty = False                        # a fresh document, nothing to lose
        self._undo_stack.clear()
        self._redo_stack.clear()
        self._update_undo_actions()
        self.show_canvas()                         # leave welcome/projects page
        self.ribbon.hide()
        if self.project is not None:
            # Remember the resume point so "Continue" returns to this image.
            appconfig.set_last_image(self.project.root, path)
        self._set_analyze_enabled(True)            # image loaded → analysis available
        self._update_nav_ribbon()
        if self.project is not None:
            # Show which image of the project is open, the way an editor shows the
            # open file rather than just the folder.
            i = self._doc_index(str(self.project.root))
            if i >= 0:
                self.doc_tabs.setTabText(
                    i, f"{Path(self.project.root).name} — {Path(path).name}")
        base = self.loaded.rgb if self.loaded.rgb is not None else self.loaded.gray
        # Feed the databar-free grayscale to the magnetic lasso's edge engine.
        self.canvas.set_image(base, gray_for_livewire=self.loaded.analysis_gray())
        self.results_panel.set_result(None)

        # Prefer a previously saved project calibration, else embedded metadata.
        cal = None
        if self.project is not None:
            cal = self.project.get_calibration(self.loaded.sha1)
        if cal is None:
            cal = self.loaded.suggested_calibration
        if cal is not None:
            self.calibration = cal
        self.canvas.calibration = self.calibration
        self.cal_panel.show_calibration(self.calibration)
        meta = self.loaded.suggested_calibration
        self.cal_panel.set_metadata_available(
            meta is not None, f"{meta.um_per_px:.5g} µm/px" if meta else "")
        self.setWindowTitle(f"Phloemetry — {Path(path).name}")

        # If this image already has a saved annotation in the project, load it for
        # review instead of a blank canvas.
        saved = self.project.load_result(Path(path).stem) if self.project is not None else None
        if saved is not None:
            self.result = saved
            self.calibration = saved.calibration
            self.canvas.calibration = self.calibration
            self.cal_panel.show_calibration(self.calibration)
            # Show the conductivity settings this image was analysed with, so the
            # panel describes what is on screen rather than the previous image.
            self.params_panel.load_conductivity(
                getattr(saved.params, "conductivity", None))
            # And the pore-area limits that were found for it, if they were.
            if getattr(saved.params.pores, "auto_area", False):
                self.params_panel.show_area_limits(saved.params.pores)
            self.canvas.render_overlays(self.result)
            self.results_panel.set_result(self.result)
            self._show_edit_ribbon()
            self._sync_occlusion_button()
            # A batch run on "decide per image" left the question for now.
            QTimer.singleShot(0, self._ask_occlusions)
            self.statusBar().showMessage(
                f"Loaded saved annotation — {self.result.image_stats.count} pore(s). "
                "Review and correct, then Save to project.")
            return
        msg = "; ".join(self.loaded.warnings) or "Image loaded."
        self.statusBar().showMessage(msg)

    def _apply_manual_calibration(self, um_per_px: float):
        self.calibration = calibration_from_um_per_px(um_per_px)
        self.canvas.calibration = self.calibration
        self.cal_panel.show_calibration(self.calibration)

    def _apply_metadata_calibration(self):
        if self.loaded and self.loaded.suggested_calibration:
            self.calibration = self.loaded.suggested_calibration
            self.canvas.calibration = self.calibration
            self.cal_panel.show_calibration(self.calibration)

    # ------------------------------------------------------------------ #
    # Analysis
    # ------------------------------------------------------------------ #
    def _strategy_label(self, params) -> str:
        """Human label for the progress ribbon: which engine is running."""
        if params.strategy == DetectionStrategyName.MODEL and params.model_name:
            # The model's folder name (e.g. Arya 1) rather than the file's.
            from ..paths import model_label
            return f"Model {model_label(params.model_name)} is analyzing"
        return "Classic Analysis"

    def _ask_reanalysis_scope(self) -> str | None:
        """Ask whether a re-run applies to this image or the whole project.

        Returns ``"one"``, ``"all"``, or ``None`` when cancelled. Only asks when
        re-analysing inside a project that has other analysed images: settings
        are usually changed because the first pass used the wrong ones (the wrong
        strategy, say), and silently fixing only the open image leaves the
        project half analysed one way and half the other.
        """
        if self.project is None or self.result is None:
            return "one"
        items = [i for i in self.project.qc_items() if not i["missing"]]
        n = len(items)
        if n <= 1:
            return "one"
        reviewed = sum(1 for i in items if i["reviewed"])
        name = Path(self.project.root).name
        this_name = Path(self.loaded.path).name

        box = QMessageBox(self)
        box.setIcon(QMessageBox.Question)
        box.setWindowTitle("Re-analyse")
        text = (f"Re-analyse with the current settings "
                f"({self._strategy_label(self.params_panel.params())})?"
                f"<br><br>“{name}” has <b>{n} analysed image(s)</b>. Applying the "
                f"settings to all of them keeps the project consistent.")
        if reviewed:
            text += (f"<br><br>Re-analysing all replaces every saved annotation. "
                     f"<b>{reviewed} reviewed image(s) would lose their manual "
                     f"corrections</b>, which are also your training ground truth. "
                     f"A copy is saved alongside the project first.")
        box.setText(text)
        one = box.addButton(f"This image only ({this_name})", QMessageBox.AcceptRole)
        allb = box.addButton(f"All {n} images", QMessageBox.DestructiveRole)
        box.addButton("Cancel", QMessageBox.RejectRole)
        box.setDefaultButton(one)            # the non-destructive choice
        box.exec()
        clicked = box.clickedButton()
        if clicked is one:
            return "one"
        if clicked is allb:
            return "all"
        return None

    def _on_contribution_view(self, on: bool):
        """Toggle the k-contribution overlay. View only: nothing is recomputed.

        If k has not been computed for the loaded result, the pores carry no
        contribution figures and the layer would draw nothing, so say so rather
        than leaving the user staring at an unchanged image.
        """
        self.canvas.show_contributions = bool(on)
        self.canvas.render_overlays()
        if on and self.result is not None:
            has = any(getattr(p, "k_contribution_band", None) is not None
                      for p in self.result.pores)
            if not has:
                self.statusBar().showMessage(
                    "Contributions appear after an analysis with conductivity enabled.")

    def _on_reconstruction_view(self, on: bool):
        """Toggle the estimated-plate overlay. View only; nothing is recomputed."""
        self.canvas.show_reconstruction = bool(on)
        self.canvas.render_overlays()
        if on and self.result is not None and not any(
                getattr(pl, "reconstruction", None) is not None
                and pl.reconstruction.ok for pl in self.result.plates):
            self.statusBar().showMessage(
                "No plate here has an accepted reconstruction to draw.")

    def _on_tilt_view(self, on: bool):
        """Toggle the inclination readout. View only; nothing is recomputed."""
        self.canvas.show_tilt = bool(on)
        self.canvas.render_overlays()
        if on and self.result is not None and not any(
                getattr(pl, "tilt", None) is not None and pl.tilt.ok
                for pl in self.result.plates):
            self.statusBar().showMessage("No plate here was found to be tilted.")

    def _conductivity_inputs_ok(self) -> bool:
        """Catch "Compute conductivity" ticked with no sieve element length.

        With l at 0 the calculation is silently skipped, so a whole batch would
        come back without k and without saying why. Ask before starting rather
        than after.
        """
        cp = self.params_panel.params().conductivity
        if not cp.enabled or cp.is_usable():
            return True
        missing = []
        if cp.sieve_element_length_um <= 0:
            missing.append("sieve element length (l)")
        if cp.plate_thickness_um <= 0:
            missing.append("sieve plate thickness (lp)")
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Warning)
        box.setWindowTitle("Conductivity needs a value")
        box.setText(
            "Compute conductivity is on, but " + " and ".join(missing) + " is 0, so k "
            "would not be computed for any image.<br><br>Enter the value under "
            "<b>Sieve tube-specific conductivity (k)</b>, or continue without k.")
        fix = box.addButton("Go back and enter it", QMessageBox.AcceptRole)
        box.addButton("Continue without k", QMessageBox.DestructiveRole)
        box.setDefaultButton(fix)
        box.exec()
        if box.clickedButton() is fix:
            self._show_tab(self.TAB_ANALYZE)
            self.params_panel.sec_k.set_open(True)
            self.params_panel.k_length.setFocus()
            return False
        return True

    def run_analysis(self):
        if not self._conductivity_inputs_ok():
            return
        if self._pending_batch is not None:
            project, files = self._pending_batch
            self._disarm_batch()
            self._run_project_batch(project, files)
            return
        if self.loaded is None:
            QMessageBox.information(self, "No image", "Open a micrograph first.")
            return
        if self.calibration is None:
            QMessageBox.information(
                self, "Not calibrated",
                "Calibrate first: draw the scale bar, enter µm/px, or use metadata.")
            return
        if self._worker is not None and self._worker.isRunning():
            return                           # ignore re-clicks while one is running

        scope = self._ask_reanalysis_scope()
        if scope is None:
            return                           # cancelled
        if scope == "all":
            items = [i for i in self.project.qc_items() if not i["missing"]]
            self._run_project_reanalysis(self.project, items)
            return

        loaded, cal, params = self.loaded, self.calibration, self.params_panel.params()
        self._set_analyze_enabled(False)
        self.progress_ribbon.start(
            f"Analyzing {Path(loaded.path).name} · {self._strategy_label(params)}")

        def job(emit):
            return analyze_array(loaded, cal, params, progress=emit)

        self._start_worker(job, self._on_analysis_done)

    def _on_analysis_done(self, new_result):
        self._push_undo()                    # allow undoing the analysis
        self.result = new_result
        # With automatic limits, show the ones found for this image.
        if getattr(new_result.params.pores, "auto_area", False):
            self.params_panel.show_area_limits(new_result.params.pores)
        self.canvas.render_overlays(self.result)
        self.results_panel.set_result(self.result)
        # Reveal the floating edit ribbon at the top-right of the image.
        self._show_edit_ribbon()
        self._show_tab(self.TAB_RESULTS)      # the numbers are what you want next
        self.statusBar().showMessage(
            f"Analyzed: {self.result.image_stats.count} pores across "
            f"{len(self.result.plates)} plate(s).")
        self._sync_occlusion_button()
        # The red mask is on screen now; ask what to do about it.
        QTimer.singleShot(0, self._ask_occlusions)

    # ---- plate parts covered by other material ---- #
    #: Set False to keep the question from opening (headless runs and tests).
    prompt_occlusions = True

    def _sync_occlusion_button(self):
        has = self.result is not None and any(
            getattr(pl, "occlusions", None) for pl in self.result.plates)
        self.params_panel.occlusion_btn.setEnabled(bool(has))

    def _occluded_plates(self, *, only_pending: bool) -> list:
        if self.result is None:
            return []
        if only_pending:
            return occlusion_ops.pending(self.result)
        return [pl for pl in self.result.plates if getattr(pl, "occlusions", None)]

    def _ask_occlusions(self, *, only_pending: bool = True):
        """Ask how the covered plate parts of the image on screen are treated.

        Runs after an analysis and when an image with an undecided occlusion is
        opened; ``only_pending=False`` re-opens the question for parts already
        decided (the button under Image Processing).
        """
        plates = self._occluded_plates(only_pending=only_pending)
        if not plates or not self.prompt_occlusions or not self.isVisible():
            return
        occ = [o for pl in plates for o in pl.occlusions
               if not only_pending or o.treatment == "ask"]
        covered = sum(o.area_um2 for o in occ)
        visible = sum(pl.area_um2 for pl in plates) or 1.0
        current = occ[0].treatment if occ and occ[0].treatment != "ask" else None
        drawn = bool(occ) and all(o.source == MeasurementSource.MANUAL for o in occ)
        lead = ("You marked part of the sieve plate as covered by other material" if drawn
                else "Part of the sieve plate looks covered by other material")
        inside = sum(float(o.inside_area_um2 or 0.0) for o in occ)
        if covered > 0 and inside >= 0.9 * covered:
            where = ("It lies inside the plate outline, so it is plate area already: "
                     "what is missing there is the pores. ")
        elif inside <= 0.1 * covered:
            where = ("The plate outline goes around it, so it is not part of the plate "
                     "area as measured. ")
        else:
            where = (f"{inside:.1f} µm² of it lies inside the plate outline and is plate "
                     "area already; the rest is outside the outline. ")
        dlg = OcclusionDialog(
            f"<b>{lead}</b> "
            f"({covered:.1f} µm², {100 * covered / visible:.0f}% of the visible plate). " + where +
            "It is shown as a red mask on the image. How should it be treated?",
            current=current, parent=self)
        dlg.exec()
        choice = dlg.choice()
        if choice is None:
            return                           # left undecided: measured as left out
        self._push_undo()
        for pl in plates:
            for o in pl.occlusions:
                if not only_pending or o.treatment == "ask":
                    o.treatment = choice
        self._apply_occlusions(plates)
        self._recompute_derived()
        self._sync_occlusion_button()
        self.statusBar().showMessage(
            "Covered plate part: " + ResultsPanel.OCCLUSION_TEXT.get(choice, "not an occlusion")
            + ". Save to keep the decision.")

    def _apply_occlusions(self, plates) -> None:
        """Bring the given plates in line with their covered parts.

        The plate outline and area follow the treatments, and the pores under
        a cover that stands are excluded (and brought back when it goes). A
        drawn cover the reviewer dismissed is removed outright: there is no
        detection to remember as false. The caller recomputes the statistics.
        """
        shape = (self.result.image_height, self.result.image_width)
        for pl in plates:
            pl.occlusions = [o for o in pl.occlusions
                             if not (o.source == MeasurementSource.MANUAL
                                     and o.treatment == "dismissed")]
            occlusion_ops.apply_treatments(pl, shape, self.result.calibration)
            occlusion_ops.sync_pores(
                pl, [p for p in self.result.pores if p.plate_id == pl.id])

    def _add_occlusion(self, polygon, treatment: str | None = None):
        """Record material the reviewer outlined as lying over a sieve plate.

        For a cover the app did not find, and above all for one in the middle
        of a plate: no plate outline can go around that. The drawn region is
        kept to the sieve tube and must reach the plate. It is treated as the
        Analyze tab says ("Covered plate parts"); on "Ask me" it is left out
        and the question is put for it straight away.
        """
        if not self.result.plates:
            self.statusBar().showMessage("Set the sieve plate first.")
            return
        tube_id = self._tube_for_region(polygon)
        mine = tube_ops.plates_of(self.result, tube_id)
        if len(self.result.tubes) > 1 and not mine:
            self.statusBar().showMessage(f"Sieve tube{self._tube_tag(tube_id)} has no plate yet.")
            return
        pl = mine[0] if mine else self.result.plates[0]
        shape = self._shape()
        drawn = measure_ops.polygon_to_mask(polygon, shape)
        tube = next((t for t in self.result.tubes if t.id == pl.tube_id), None)
        if tube is not None and len(tube.polygon) >= 3:
            drawn = drawn & measure_ops.polygon_to_mask(tube.polygon, shape)
        from ..core.segmentation import convex_hull_mask
        plate_mask = measure_ops.polygon_to_mask(pl.visible_polygon or pl.polygon, shape)
        if not (drawn & convex_hull_mask(plate_mask)).any():
            self.statusBar().showMessage(
                "A covered part must lie on the sieve plate, inside its sieve tube.")
            return
        # Covered parts never overlap, so that no area is counted twice: what
        # is already marked is cut out of the new one.
        drawn = drawn & ~occlusion_ops.standing_mask(pl, shape)
        if not drawn.any():
            self.statusBar().showMessage("That part is already marked as covered.")
            return
        mode = treatment or self.params_panel.params().segmentation.occlusion
        if mode not in ("exclude", "estimate", "complete"):
            mode = "ask"                     # "ask" and "off": left out until decided
        self._push_undo()
        rec = occlusion_ops.drawn_record(pl, drawn, self.calibration, mode)
        if rec is None:
            return
        if tube_id is not None:
            self._active_tube_id = tube_id
        self._apply_occlusions([pl])
        self._recompute_and_refresh()
        self._sync_occlusion_button()
        hidden = sum(1 for p in self.result.pores if p.plate_id == pl.id
                     and p.exclude_reason == occlusion_ops.COVERED_REASON)
        self.statusBar().showMessage(
            f"Covered part added ({rec.area_um2:.1f} µm²): "
            + ResultsPanel.OCCLUSION_TEXT.get(mode, "left out")
            + (f"; {hidden} pore(s) under covered parts not counted" if hidden else "") + ".")
        if mode == "ask":
            QTimer.singleShot(0, self._ask_occlusions)

    def _occlusion_menu(self, pl, occ):
        """Right-click on a covered part: change how it is treated, or remove it."""
        drawn = occ.source == MeasurementSource.MANUAL
        menu = QMenu(self)
        title = menu.addAction(
            f"Covered plate part, {'drawn' if drawn else 'found'} ({occ.area_um2:.1f} µm²), "
            + ResultsPanel.POSITION_TEXT[occ.position])
        title.setEnabled(False)
        menu.addSeparator()
        choices = {}
        for value, text in (("exclude", "Leave it out"),
                            ("estimate", "Include it and estimate the pores under it"),
                            ("complete", "Count it as plate without pores")):
            act = menu.addAction(text)
            act.setCheckable(True)
            act.setChecked(occ.treatment == value)
            choices[act] = value
        menu.addSeparator()
        act_gone = menu.addAction("Remove this covered part" if drawn
                                  else "This is not an occlusion")
        chosen = self._exec_menu(menu)
        if chosen is act_gone:
            new = "dismissed"                # a drawn one is then removed outright
        elif chosen in choices:
            new = choices[chosen]
        else:
            return
        if new == occ.treatment:
            return
        self._push_undo()
        # The record to change is the one in the result now, which the undo
        # snapshot may have replaced with a copy.
        for plate in self.result.plates:
            if plate.id == pl.id:
                occlusion_ops.set_treatment(plate, new, occ.id)
                self._apply_occlusions([plate])
        self._recompute_and_refresh()
        self._sync_occlusion_button()
        self.statusBar().showMessage(
            "Covered plate part: "
            + ("removed" if drawn and new == "dismissed"
               else ResultsPanel.OCCLUSION_TEXT.get(new, "not an occlusion")) + ".")

    def _batch_params(self):
        """The analysis parameters for a batch, or None when the user cancels.

        A batch cannot stop to ask about each covered plate, so with the panel
        on "Ask me" the treatment is asked once, before anything runs.
        """
        params = self.params_panel.params()
        if (params.strategy == DetectionStrategyName.MODEL
                and params.segmentation.occlusion == "ask" and self.prompt_occlusions):
            from ..core.strategy import model_profile
            if model_profile(params.model_name).get("plate") in ("learned", "refined"):
                dlg = OcclusionDialog(
                    "<b>Some sieve plates are partly covered by other material.</b> "
                    "This model marks such parts with a red mask. How should they be "
                    "treated in this run?", batch=True, current="exclude", parent=self)
                dlg.exec()
                choice = dlg.choice()
                if choice is None:
                    return None
                params.segmentation.occlusion = choice
        return params

    def _start_worker(self, job, on_ok, *, partial=None):
        """Run ``job`` on the analysis thread with the ribbon and Cancel wired up.

        ``partial`` is a dict the job keeps its running tally in, handed back on
        cancel so the user is told how much finished. Callers start the ribbon
        with the task description first.
        """
        worker = AnalysisWorker(job, self, partial=partial)
        self._worker = worker
        worker.progress.connect(self.progress_ribbon.set_progress)
        worker.finished_ok.connect(on_ok)
        worker.failed.connect(self._on_analysis_failed)
        worker.cancelled.connect(self._on_analysis_cancelled)
        worker.finished.connect(self._on_analysis_cleanup)
        worker.start()

    def _cancel_worker(self):
        if self._worker is not None and self._worker.isRunning():
            self._worker.cancel()

    def _on_analysis_cancelled(self, partial):
        """The job stopped at a checkpoint. Whatever it saved before that stands."""
        tally = partial if isinstance(partial, dict) else {}
        n, total = tally.get("n"), tally.get("n_files")
        if n is not None and total is not None:
            msg = (f"Stopped after {n} of {total} image(s). Results already saved "
                   "are kept; run the analysis again to do the rest.")
        else:
            msg = "Analysis stopped."
        if tally.get("failures"):
            msg += "\n\nFailed before the stop:\n" + "\n".join(tally["failures"][:10])
        self._refresh_qc()
        self.statusBar().showMessage(msg.splitlines()[0])
        QMessageBox.information(self, "Analysis stopped", msg)

    def eventFilter(self, obj, event):
        if obj is self.stack and event.type() == QEvent.Resize \
                and self.progress_ribbon.isVisible():
            self.progress_ribbon.place_bottom_center()
        return super().eventFilter(obj, event)

    def _on_analysis_failed(self, message: str):
        if message.startswith("UncalibratedError"):
            QMessageBox.information(self, "Not calibrated", message.split(":", 1)[-1].strip())
        else:
            QMessageBox.critical(self, "Analysis failed", message)

    def _on_analysis_cleanup(self):
        self.progress_ribbon.stop()
        self._set_analyze_enabled(True)
        self._worker = None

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
        self._push_undo()
        gone = next((p for p in self.result.pores if p.id == pore_id), None)
        # Remember a detected pore the reviewer deleted, so that a later tube or
        # plate redraw does not bring it back. Deleting a pore of one's own is
        # taking an addition back and needs no memory.
        if gone is not None and gone.source != MeasurementSource.MANUAL and len(gone.polygon) >= 3:
            self.result.removed_pores.append([tuple(pt) for pt in gone.polygon])
        self.result.pores = [p for p in self.result.pores if p.id != pore_id]
        for pl in self.result.plates:
            if pore_id in pl.pore_ids:
                pl.pore_ids.remove(pore_id)
        self._recompute_and_refresh()

    def _toggle_pore(self, pore_id: int):
        if not self._require_result():
            return
        self._push_undo()
        for p in self.result.pores:
            if p.id == pore_id:
                p.excluded = not p.excluded
                p.exclude_reason = "manually excluded" if p.excluded else ""
                if p.source == MeasurementSource.AUTO:
                    p.source = MeasurementSource.CORRECTED
                break
        self._recompute_and_refresh()

    def _ensure_result(self) -> bool:
        """Make sure a result exists so regions can be drawn before 'Analyze'.

        Requires an image and calibration; creates an empty result if needed so
        the user can start by drawing the tube (the preferred workflow).
        """
        if self.loaded is None:
            QMessageBox.information(self, "No image", "Open a micrograph first.")
            return False
        if self.calibration is None:
            QMessageBox.information(self, "Not calibrated",
                                   "Calibrate before drawing (scale bar / µm/px / metadata).")
            return False
        if self.result is None:
            self.result = ImageAnalysisResult(
                image_path=self.loaded.path, image_sha1=self.loaded.sha1,
                image_width=self.loaded.width, image_height=self.loaded.height,
                analysis_roi=self.loaded.analysis_roi,
                calibration=self.calibration, params=self.params_panel.params())
        return True

    def _on_region_completed(self, polygon):
        """Apply a completed trace. Adjust-Tube/Plate apply directly; other draw
        tools ask what the region represents. The active tool stays selected."""
        if not self._ensure_result() or len(polygon) < 3:
            return
        if self._region_role == "tube":
            self._set_tube(polygon, redetect=True)
            return
        if self._region_role == "plate":
            self._set_plate(polygon)
            return
        if self._region_role == "intact":
            self._set_intact(polygon)
            return
        if self._region_role == "pore":
            self._add_pore_from_polygon(polygon)
            return
        if self._region_role == "occlusion":
            self._add_occlusion(polygon)
            return
        menu = QMenu(self)
        act_tube = menu.addAction("Set as sieve tube  (detect pores inside)")
        act_plate = menu.addAction("Set as sieve plate  (re-detect pores inside)")
        act_pore = menu.addAction("Add as pore")
        act_excl = menu.addAction("Exclude pores inside this region")
        act_cover = menu.addAction("Mark as covered plate part")
        menu.addSeparator()
        menu.addAction("Cancel")
        chosen = menu.exec(QCursor.pos())
        if chosen == act_tube:
            self._set_tube(polygon, redetect=True)
        elif chosen == act_plate:
            self._set_plate(polygon)
        elif chosen == act_pore:
            self._add_pore_from_polygon(polygon)
        elif chosen == act_excl:
            self._exclude_inside(polygon)
        elif chosen == act_cover:
            self._add_occlusion(polygon)

    def _measure_polygon(self, polygon):
        h, w = self.loaded.analysis_gray().shape
        mask = measure_ops.polygon_to_mask(polygon, (h, w))
        return measure_ops.measure_mask(mask, self.calibration)

    # ---- several tubes: which one an edit is about ---------------------- #
    def _shape(self) -> tuple[int, int]:
        return self.loaded.analysis_gray().shape

    def _allows_several_tubes(self) -> bool:
        """Whether a tube drawn clear of the existing ones is added beside them.

        True once the image already holds several, or when "Detect every sieve
        tube in the frame" is ticked. Otherwise a drawn tube replaces the one
        there is, as it always has.
        """
        return (len(self.result.tubes) > 1
                or not self.params_panel.params().segmentation.single_tube)

    def _current_tube_id(self) -> int | None:
        """The active tube if it still exists, else the first tube."""
        ids = [t.id for t in self.result.tubes] if self.result is not None else []
        if self._active_tube_id in ids:
            return self._active_tube_id
        return ids[0] if ids else None

    def _tube_for_region(self, polygon) -> int | None:
        """The tube a drawn plate or intact outline belongs to."""
        if len(self.result.tubes) > 1:
            hit = tube_ops.tube_overlapping(self.result, polygon, self._shape(), min_share=0.0)
            if hit is not None:
                return hit
        return self._current_tube_id()

    def _active_plate(self):
        """The plate the ribbon's per-plate controls act on."""
        if self.result is None or not self.result.plates:
            return None
        mine = tube_ops.plates_of(self.result, self._current_tube_id())
        return mine[0] if mine else self.result.plates[0]

    def _tube_tag(self, tube_id) -> str:
        """" 2" when the image holds several tubes, so messages say which one."""
        return f" {tube_id}" if len(self.result.tubes) > 1 and tube_id is not None else ""

    def _set_tube(self, polygon, *, redetect: bool):
        """Replace a sieve tube, or add one; optionally detect the pores inside it.

        Adjusting a region re-runs everything nested inside it, because the
        containment hierarchy makes the inner measurements meaningless otherwise:
        a new **tube** re-detects the plate and the pores, and a new **plate**
        re-detects the pores (see :meth:`_set_plate`).

        With one tube per image the drawn outline replaces the tube. Where
        several are allowed (:meth:`_allows_several_tubes`) it replaces the
        tube it overlaps and is added as a new tube if it overlaps none. Tubes
        never overlap: the part of the outline inside another tube is cut off.
        """
        shape = self._shape()
        several = self._allows_several_tubes()
        target = None
        if self.result.tubes:
            target = (tube_ops.tube_overlapping(self.result, polygon, shape) if several
                      else self.result.tubes[0].id)
        mask = measure_ops.polygon_to_mask(polygon, shape)
        if several:
            mask &= ~tube_ops.other_tubes_mask(self.result, target, shape)
        meas = measure_ops.measure_mask(mask, self.calibration) if mask.any() else None
        if meas is None:
            if several and len(polygon) >= 3:
                self.statusBar().showMessage("That outline lies inside another sieve tube.")
            return
        self._push_undo()
        tube_id = target if target is not None else tube_ops.next_id(self.result.tubes)
        tube = TubeMeasurement(
            id=tube_id, area_um2=meas.area_um2, perimeter_um=meas.perimeter_um,
            equivalent_diameter_um=meas.equivalent_diameter_um,
            centroid_px=meas.centroid_px, edge_touching=meas.edge_touching,
            source=MeasurementSource.MANUAL, polygon=meas.polygon)
        if not several:
            self.result.tubes = [tube]
        elif target is None:
            self.result.tubes.append(tube)
        else:
            self.result.tubes = [tube if t.id == tube_id else t for t in self.result.tubes]
        self._active_tube_id = tube_id
        added = several and target is None
        if redetect:
            # A redraw re-runs the detector (a second or two): say so, since a
            # silent pause after the double-click reads as nothing happening.
            self.statusBar().showMessage(
                f"Tube{self._tube_tag(tube_id)} set; re-detecting the plate and pores inside it…")
            QApplication.processEvents()
            if several:
                # Only this tube's plate and pores go; the other tubes keep theirs.
                old_plates = tube_ops.plates_of(self.result, tube_id)
                mine = {pl.id for pl in old_plates}
                previous = [p for p in self.result.pores if p.plate_id in mine]
                old = tube_ops.drop_plates_of(self.result, tube_id)
                plate_id = old[0] if old else tube_ops.next_id(self.result.plates)
            else:
                old_plates, previous = list(self.result.plates), list(self.result.pores)
                self.result.plates, self.result.pores, plate_id = [], [], 1
            # A plate the reviewer drew stays the plate: cut back to the new tube
            # where it reaches beyond it, and found afresh only when most of it
            # lies outside (the tube was drawn somewhere else).
            new_plate, plate_unchanged = None, False
            drawn = next((pl for pl in old_plates if pl.source == MeasurementSource.MANUAL), None)
            if drawn is not None:
                found = edit_ops.drawn_plate_in(
                    drawn.visible_polygon or drawn.polygon, meas.polygon, shape)
                if found is not None and found[1]:
                    plate_unchanged = True
                    new_plate = drawn.model_copy(deep=True)
                    new_plate.id, new_plate.tube_id = plate_id, tube_id
                elif found is not None:
                    km = measure_ops.measure_mask(found[0], self.calibration)
                    if km is not None:
                        new_plate = PlateMeasurement(
                            id=plate_id, area_um2=km.area_um2, perimeter_um=km.perimeter_um,
                            centroid_px=km.centroid_px, source=MeasurementSource.MANUAL,
                            tube_id=tube_id, polygon=km.polygon)
            kept_plate = new_plate is not None
            region = new_plate.polygon if kept_plate else meas.polygon
            _busy(True)
            try:
                pores, plate_poly = detect_pores_in_region(
                    self.loaded.analysis_gray(), region, self.calibration,
                    self.params_panel.params(),
                    start_pore_id=tube_ops.next_id(self.result.pores), plate_id=plate_id,
                    find_plate=not kept_plate)
            finally:
                _busy(False)
            # The reviewer's pore edits outlive the redraw: pores they added or
            # switched on or off are kept, pores they deleted stay deleted.
            carried = edit_ops.carry_pore_edits(
                pores, previous, self.result.removed_pores, region, shape,
                start_id=tube_ops.next_id(self.result.pores), plate_id=plate_id)
            self.result.pores.extend(carried.pores)
            if not kept_plate:
                plate_meas = self._measure_polygon(plate_poly) or meas
                if carried.kept and plate_is_hull(self.params_panel.params()):
                    # A hull plate is the hull of the pores, the kept ones included.
                    grown = edit_ops.hull_with(plate_meas.polygon, carried.kept, meas.polygon, shape)
                    plate_meas = (measure_ops.measure_mask(grown, self.calibration)
                                  if grown.any() else None) or plate_meas
                new_plate = PlateMeasurement(
                    id=plate_id, area_um2=plate_meas.area_um2, perimeter_um=plate_meas.perimeter_um,
                    centroid_px=plate_meas.centroid_px, source=MeasurementSource.AUTO,
                    tube_id=tube_id, polygon=plate_meas.polygon)
            self.result.plates.append(new_plate)
            if not plate_unchanged:
                # A plate left as it was keeps everything it carried. A new or
                # cut-back one takes over what the reviewer drew or decided:
                # the covered parts that still lie on it, the cut-away mark
                # and the intact outline.
                on_plate = edit_ops.footprint_mask([new_plate.polygon], shape).astype(bool)
                covers = [o for o in self._drawn_covers(old_plates)
                          if (edit_ops.footprint_mask([o.polygon], shape).astype(bool) & on_plate).any()]
                for i, o in enumerate(covers, start=1):
                    o.id = i
                new_plate.occlusions = covers
                self._carry_plate_judgement(old_plates, new_plate, meas.polygon)
            if new_plate.occlusions:
                self._apply_occlusions([new_plate])
            n_new = len(carried.pores) - len(carried.kept)
            where = "kept the plate you drew; detected" if kept_plate else "detected"
            self.statusBar().showMessage(
                f"Tube{self._tube_tag(tube_id)} {'added' if added else 'set'}; "
                f"{where} {n_new} pore(s) inside. {carried.summary()}".rstrip())
        self._sync_partial_action()
        self._sync_occlusion_button()
        message = self.statusBar().currentMessage()
        self._recompute_and_refresh()
        if redetect:
            self.statusBar().showMessage(message)

    def _carry_plate_judgement(self, old_plates, new_plate, tube_polygon) -> None:
        """Give a redrawn plate the reviewer's cut-away mark and intact outline.

        Both are judgements about the plate of this tube, not about one outline
        of it, so they outlive a redraw of the plate or of the tube. The intact
        outline is cut back to the tube where it now reaches beyond it.
        """
        old = next((pl for pl in old_plates if pl.partial or len(pl.intact_polygon) >= 3), None)
        if old is None:
            return
        new_plate.partial = old.partial
        if len(old.intact_polygon) < 3:
            return
        shape = self._shape()
        intact = edit_ops.footprint_mask([old.intact_polygon], shape).astype(bool)
        inside = intact & edit_ops.footprint_mask([tube_polygon], shape).astype(bool) \
            if len(tube_polygon) >= 3 else intact
        if not inside.any():
            return
        if inside.sum() == intact.sum():
            new_plate.intact_polygon = list(old.intact_polygon)
        else:
            m = measure_ops.measure_mask(inside, self.calibration)
            if m is not None:
                new_plate.intact_polygon = m.polygon

    @staticmethod
    def _drawn_covers(plates) -> list:
        """Copies of the covered parts the reviewer drew on ``plates`` that still stand."""
        return [o.model_copy(deep=True) for pl in plates for o in pl.occlusions
                if o.source == MeasurementSource.MANUAL and o.treatment in occlusion_ops.ACTIVE]

    def _set_plate(self, polygon, *, redetect: bool = True):
        """Replace a sieve plate and re-detect the pores inside it.

        The counterpart of :meth:`_set_tube`: adjusting a region re-runs whatever
        it contains. A new plate boundary changes which pores belong to the plate
        and what the detector sees inside it, so simply dropping the pores that
        now fall outside would leave the ones inside stale, and would never find
        pores in a region the old plate excluded.

        With several tubes the plate belongs to the tube it was drawn in, and
        only that tube's plate and pores change.
        """
        several = len(self.result.tubes) > 1
        tube_id = self._tube_for_region(polygon)
        # Containment: the sieve plate must sit within the sieve tube.
        polygon = self._clip_polygon_to_tube(polygon, tube_id)
        meas = self._measure_polygon(polygon)
        if meas is None:
            self.statusBar().showMessage("Plate must lie within the sieve tube.")
            return
        self._push_undo()
        if several:
            mine = {pl.id for pl in tube_ops.plates_of(self.result, tube_id)}
            plate_id = min(mine) if mine else tube_ops.next_id(self.result.plates)
            others = [p for p in self.result.pores if p.plate_id not in mine]
            old_pores = [p for p in self.result.pores if p.plate_id in mine]
            replaced = [pl for pl in self.result.plates if pl.id in mine]
            self.result.plates = [pl for pl in self.result.plates if pl.id not in mine]
        else:
            # One tube: every pore in the image belongs to this plate.
            plate_id, others, old_pores = 1, [], list(self.result.pores)
            replaced = list(self.result.plates)
            self.result.plates = []
        # Covered parts the reviewer drew are their own judgement about the
        # image and outlive the outline they were drawn on. Ones the app found
        # belonged to the old outline and go with it.
        drawn_covers = self._drawn_covers(replaced)
        for i, o in enumerate(drawn_covers, start=1):
            o.id = i
        self.result.plates.append(PlateMeasurement(
            id=plate_id, area_um2=meas.area_um2, perimeter_um=meas.perimeter_um,
            centroid_px=meas.centroid_px, source=MeasurementSource.MANUAL,
            tube_id=tube_id if tube_id is not None else 1, polygon=meas.polygon))
        if tube_id is not None:
            self._active_tube_id = tube_id
        tag = self._tube_tag(tube_id)

        if redetect:
            self.statusBar().showMessage(f"Plate{tag} set; re-detecting the pores inside it…")
            QApplication.processEvents()
            _busy(True)
            try:
                # Detect within the plate the user just drew. The plate polygon
                # that comes back is ignored: the drawn one is the instruction.
                pores, _ = detect_pores_in_region(
                    self.loaded.analysis_gray(), meas.polygon, self.calibration,
                    self.params_panel.params(),
                    start_pore_id=tube_ops.next_id(others), plate_id=plate_id,
                    find_plate=False)
            finally:
                _busy(False)
            # The reviewer's pore edits outlive the redraw (core/edits.py).
            carried = edit_ops.carry_pore_edits(
                pores, old_pores, self.result.removed_pores, meas.polygon, self._shape(),
                start_id=tube_ops.next_id(others), plate_id=plate_id)
            mine_now = carried.pores
            msg = (f"Plate{tag} set; re-detected {len(mine_now) - len(carried.kept)} pore(s) "
                   f"inside. {carried.summary()}").rstrip()
        else:
            # Containment only: drop the pores that now fall outside the plate.
            mine_now = [p for p in old_pores if self._in_polygon(meas.polygon, p.centroid_px)]
            removed = len(old_pores) - len(mine_now)
            msg = f"Plate{tag} set."
            if removed:
                msg += f" Removed {removed} pore(s) outside the plate."

        for p in mine_now:
            p.plate_id = plate_id
        self.result.pores = others + mine_now
        new_plate = next(pl for pl in self.result.plates if pl.id == plate_id)
        tube = next((t for t in self.result.tubes if t.id == new_plate.tube_id), None)
        self._carry_plate_judgement(replaced, new_plate, tube.polygon if tube else [])
        if drawn_covers:
            new_plate.occlusions = drawn_covers
            self._apply_occlusions([new_plate])
        self._sync_partial_action()
        self._recompute_and_refresh()
        self._sync_occlusion_button()
        self.statusBar().showMessage(msg)

    def _set_intact(self, polygon):
        """Record the reviewer's intact plate outline and reconstruct from it.

        The visible plate stays the measurement; this outline is the reviewer's
        judgement of where the plate would be without the cut or overhang. It
        replaces the geometric estimate and is exported as the ``plate_intact``
        training label, which is how a reconstruction model gets taught.
        """
        if not self.result.plates:
            self.statusBar().showMessage("Set the sieve plate first.")
            return
        tube_id = self._tube_for_region(polygon)
        polygon = self._clip_polygon_to_tube(polygon, tube_id)
        meas = self._measure_polygon(polygon)
        if meas is None:
            self.statusBar().showMessage("The intact outline must lie within the sieve tube.")
            return
        mine = tube_ops.plates_of(self.result, tube_id)
        if len(self.result.tubes) > 1 and not mine:
            self.statusBar().showMessage(f"Sieve tube{self._tube_tag(tube_id)} has no plate yet.")
            return
        self._push_undo()
        pl = mine[0] if mine else self.result.plates[0]
        pl.intact_polygon = meas.polygon
        pl.partial = True
        if tube_id is not None:
            self._active_tube_id = tube_id
        self._sync_partial_action()
        self._recompute_and_refresh()
        cp = self.params_panel.params().conductivity
        if not cp.reconstruct_partial:
            self.statusBar().showMessage(
                "Intact outline saved. Turn on Estimate plates cut through (Analyze tab, "
                "Image Processing) to have the results use it.")
        else:
            self.statusBar().showMessage("Intact outline saved; reconstruction now uses it.")

    def _toggle_partial(self, checked: bool, tube_id: int | None = None):
        if self.result is None or not self.result.plates:
            return
        if tube_id is not None:
            self._active_tube_id = tube_id
        pl = self._active_plate()
        if pl is None or pl.partial == bool(checked):
            self._sync_partial_action()
            return
        self._push_undo()
        pl.partial = bool(checked)
        if not checked:
            pl.intact_polygon = []          # a plate declared whole has no intact outline
        self._sync_partial_action()
        self._recompute_and_refresh()
        if len(self.result.tubes) > 1:
            self.statusBar().showMessage(
                f"Plate of sieve tube {pl.tube_id} marked as "
                f"{'cut away or occluded' if checked else 'whole'}.")

    def _sync_partial_action(self):
        """Reflect the active plate's judgement on the ribbon without re-triggering it."""
        act = getattr(self, "act_partial", None)
        if act is None:
            return
        pl = self._active_plate()
        act.blockSignals(True)
        try:
            act.setChecked(bool(pl is not None and pl.partial))
        finally:
            act.blockSignals(False)

    def _delete_tube(self, tube_id: int):
        """Remove one sieve tube with its plate and pores (undoable)."""
        if self.result is None or tube_id not in [t.id for t in self.result.tubes]:
            return
        self._push_undo()
        n = tube_ops.remove_tube(self.result, tube_id)
        if self._active_tube_id == tube_id:
            self._active_tube_id = None
        self._sync_partial_action()
        self._recompute_and_refresh()
        self.statusBar().showMessage(
            f"Sieve tube {tube_id} deleted with its plate and {n} pore(s). Undo restores it.")

    def _exec_menu(self, menu: QMenu):
        """Show a context menu at the cursor and return the chosen action."""
        return menu.exec(QCursor.pos())

    def _on_canvas_context(self, x: float, y: float):
        """Right-click inside a tube: the actions that apply to that one tube."""
        if self.result is None:
            return
        hit = occlusion_ops.at(self.result, (x, y))
        if hit is not None:
            self._occlusion_menu(*hit)
            return
        tube_id = tube_ops.tube_at(self.result, (x, y))
        if tube_id is None:
            return
        self._active_tube_id = tube_id
        self._sync_partial_action()
        plates = tube_ops.plates_of(self.result, tube_id)
        menu = QMenu(self)
        title = menu.addAction(f"Sieve tube {tube_id}")
        title.setEnabled(False)
        menu.addSeparator()
        act_cut = menu.addAction("Plate is cut away or occluded")
        act_cut.setCheckable(True)
        act_cut.setChecked(bool(plates and plates[0].partial))
        act_cut.setEnabled(bool(plates))
        act_del = menu.addAction("Delete this sieve tube (with its plate and pores)")
        chosen = self._exec_menu(menu)
        if chosen == act_cut:
            self._toggle_partial(act_cut.isChecked(), tube_id)
        elif chosen == act_del:
            self._delete_tube(tube_id)

    def _add_pore_from_polygon(self, polygon):
        meas = self._measure_polygon(polygon)
        if meas is None:
            return
        ok, why = self._pore_location_ok(meas.centroid_px)
        if not ok:
            self.statusBar().showMessage(why)
            return
        self._push_undo()
        self._append_pore(meas)
        self._recompute_and_refresh()

    def _append_pore(self, meas):
        # Adding a pore where one was deleted takes that deletion back.
        self.result.removed_pores = edit_ops.forget_removed(
            self.result.removed_pores, meas.polygon, self._shape())
        new_id = max((p.id for p in self.result.pores), default=0) + 1
        plate_id = self._plate_containing(meas.centroid_px) or (
            self.result.plates[0].id if self.result.plates else None)
        self.result.pores.append(PoreMeasurement(
            id=new_id, area_um2=meas.area_um2, area_px=meas.area_px,
            perimeter_um=meas.perimeter_um,
            equivalent_diameter_um=meas.equivalent_diameter_um,
            centroid_px=meas.centroid_px, eccentricity=meas.eccentricity,
            solidity=meas.solidity, edge_touching=meas.edge_touching,
            source=MeasurementSource.MANUAL, polygon=meas.polygon, plate_id=plate_id))

    def _exclude_inside(self, polygon):
        self._push_undo()
        contour = np.array([[int(x), int(y)] for x, y in polygon], dtype=np.int32)
        n = 0
        for p in self.result.pores:
            if cv2.pointPolygonTest(contour, (float(p.centroid_px[0]), float(p.centroid_px[1])), False) >= 0:
                p.excluded = True
                p.exclude_reason = "manually excluded (region)"
                if p.source == MeasurementSource.AUTO:
                    p.source = MeasurementSource.CORRECTED
                n += 1
        self.statusBar().showMessage(f"Excluded {n} pore(s) inside the region.")
        self._recompute_and_refresh()

    def _plate_containing(self, point) -> int | None:
        for pl in self.result.plates:
            if len(pl.polygon) >= 3:
                contour = np.array([[int(x), int(y)] for x, y in pl.polygon], dtype=np.int32)
                if cv2.pointPolygonTest(contour, (float(point[0]), float(point[1])), False) >= 0:
                    return pl.id
        return None

    def _in_polygon(self, polygon, point) -> bool:
        if len(polygon) < 3:
            return False
        c = np.array([[int(x), int(y)] for x, y in polygon], dtype=np.int32)
        return cv2.pointPolygonTest(c, (float(point[0]), float(point[1])), False) >= 0

    def _pore_location_ok(self, centroid) -> tuple[bool, str]:
        """A pore must lie within the plate (if defined), else within the tube."""
        if self.result.plates:
            if self._plate_containing(centroid) is None:
                return False, "Pore must be inside the sieve plate."
        elif self.result.tubes:
            if tube_ops.tube_at(self.result, centroid) is None:
                return False, "Pore must be inside the sieve tube."
        return True, ""

    def _clip_polygon_to_tube(self, polygon, tube_id: int | None = None):
        """Intersect a polygon with its sieve tube so the plate stays within it."""
        tube = next((t for t in self.result.tubes if t.id == tube_id), None) \
            or (self.result.tubes[0] if self.result.tubes else None)
        if tube is None or len(tube.polygon) < 3:
            return polygon
        h, w = self.loaded.analysis_gray().shape
        pmask = measure_ops.polygon_to_mask(polygon, (h, w))
        tmask = measure_ops.polygon_to_mask(tube.polygon, (h, w))
        inter = pmask & tmask
        if not inter.any():
            return polygon
        m = measure_ops.measure_mask(inter, self.calibration)
        return m.polygon if m else polygon

    def _recompute_and_refresh(self):
        """Recompute after a manual edit. Edits count as review."""
        if self.result is not None:
            self.result.reviewed = True
        self._recompute_derived()

    def _recompute_derived(self):
        """Recompute everything derived from the pores, plates and parameters.

        Detection is *not* re-run: this is the cheap pass over measurements that
        already exist. It is what lets the conductivity features be switched on
        and off per image after the analysis, rather than only at analysis time.
        """
        if self.result is None:
            return
        # Recompute per-plate stats and the image-level aggregate from current pores.
        by_plate: dict[int, list[PoreMeasurement]] = {}
        for p in self.result.pores:
            by_plate.setdefault(p.plate_id, []).append(p)
        for pl in self.result.plates:
            plate_pores = by_plate.get(pl.id, [])
            pl.stats = stats_ops.compute_pore_stats(plate_pores)
            pl.pore_ids = [p.id for p in plate_pores]
            # Conductivity depends on the pore set and plate area, so it has to
            # follow every manual add/delete/exclude and plate redraw.
            set_plate_conductivity(pl, plate_pores, self.result.params)
            # Contributions are shares, so they shift whenever the pore set does.
            assign_pore_contributions(pl, plate_pores, self.result.params)
            # Redrawing a tube or plate boundary changes the reconstruction too.
            tube_poly = next((t.polygon for t in self.result.tubes
                              if t.id == pl.tube_id), [])
            self._refresh_cut_edges(pl, tube_poly, plate_pores)
            pl.reconstruction = compute_plate_reconstruction(
                pl, tube_poly, plate_pores,
                (self.result.image_height, self.result.image_width),
                self.result.calibration.um_per_px_x, self.result.params)
            pl.cover_estimate = compute_plate_cover_estimate(
                pl, plate_pores, (self.result.image_height, self.result.image_width),
                self.result.calibration.um_per_px_x, self.result.params)
            pl.tilt = compute_plate_tilt(pl, plate_pores, self.result.params)
        self.result.image_stats = stats_ops.compute_pore_stats(self.result.pores)
        self.canvas.render_overlays(self.result)
        self.results_panel.set_result(self.result)
        if self.result is not None and not self.ribbon.isVisible():
            self._show_edit_ribbon()

    def _refresh_cut_edges(self, pl, tube_poly, plate_pores) -> None:
        """Look for the plate's cut end again when its outline or its tube changed.

        The cut end is read from the image along the outline, so a redrawn
        plate or tube can gain or lose one. Pore edits leave the outline alone
        and do not cause a new search.
        """
        if self.loaded is None or self.result is None:
            return
        key = hash((tuple(map(tuple, pl.polygon)), tuple(map(tuple, tube_poly)),
                    looks_for_cut_ends(self.result.params)))
        seen = getattr(self, "_cut_edge_keys", None)
        if seen is None or seen[0] != id(self.result):
            seen = self._cut_edge_keys = (id(self.result), {})
        if seen[1].get(pl.id) == key:
            return
        seen[1][pl.id] = key
        pl.cut_edges = find_plate_cut_edges(
            self.loaded.analysis_gray(), pl, tube_poly, plate_pores,
            self.result.calibration, self.result.params)

    def _on_band_colors(self, colors):
        """Adopt the user's contribution-band palette. View only."""
        self.canvas.band_colors = list(colors)
        self.canvas.render_overlays()

    def _on_conductivity_changed(self):
        """Apply changed conductivity settings to the image already on screen.

        Without this the features could only ever be switched on before an
        analysis ran, so reviewing a project meant re-analysing an image just to
        see its conductivity. Nothing is re-detected and no measurement changes,
        only the quantities derived from them, so this does not count as review.
        """
        if self.result is None:
            return
        self.result.params.conductivity = self.params_panel.params().conductivity
        self._recompute_derived()

    def _wand_add_pore(self, x: float, y: float):
        """Magic-wand: flood-fill the dark hole under the click and add it as a pore."""
        if not self._require_result():
            return
        gray = self.loaded.analysis_gray()
        h, w = gray.shape
        xi, yi = int(round(x)), int(round(y))
        if not (0 <= xi < w and 0 <= yi < h):
            return
        mask = np.zeros((h + 2, w + 2), np.uint8)
        flags = 8 | (255 << 8) | cv2.FLOODFILL_MASK_ONLY | cv2.FLOODFILL_FIXED_RANGE
        tol = 30
        cv2.floodFill(gray.copy(), mask, (xi, yi), 255, (tol,), (tol,), flags)
        pore_mask = mask[1:-1, 1:-1] > 0
        meas = measure_ops.measure_mask(pore_mask, self.calibration)
        if meas is None or meas.area_px < 2:
            self.statusBar().showMessage("No hole found under the cursor.")
            return
        # The limit the image on screen was analysed with: with automatic
        # limits the panel's own starting value says nothing about this image.
        pore_params = self.params_panel.params().pores
        if pore_params.auto_area and self.result is not None:
            pore_params = self.result.params.pores
        _, hi = pore_params.area_bounds_um2()
        if meas.area_um2 > hi * 3:          # ran into the background, not a pore
            self.statusBar().showMessage("Region too large — click inside a pore.")
            return
        ok, why = self._pore_location_ok(meas.centroid_px)
        if not ok:
            self.statusBar().showMessage(why)
            return
        self._push_undo()
        self._append_pore(meas)
        self._recompute_and_refresh()
        self.statusBar().showMessage(f"Pore added ({meas.area_um2:.3f} µm²).")

    # ------------------------------------------------------------------ #
    # Undo / redo
    # ------------------------------------------------------------------ #
    def _snapshot(self):
        return self.result.model_copy(deep=True) if self.result is not None else None

    def _push_undo(self):
        self._dirty = True                  # every edit and every analysis lands here
        self._undo_stack.append(self._snapshot())
        self._redo_stack.clear()
        del self._undo_stack[:-50]          # cap history
        self._update_undo_actions()

    def _apply_state(self, state):
        self.result = state
        self.canvas.render_overlays(self.result)
        self.results_panel.set_result(self.result)
        self._sync_occlusion_button()
        self.ribbon.setVisible(self.result is not None)
        self._update_undo_actions()

    def undo(self):
        if not self._undo_stack:
            return
        self._redo_stack.append(self._snapshot())
        self._apply_state(self._undo_stack.pop())
        self.statusBar().showMessage("Undo")

    def redo(self):
        if not self._redo_stack:
            return
        self._undo_stack.append(self._snapshot())
        self._apply_state(self._redo_stack.pop())
        self.statusBar().showMessage("Redo")

    def _update_undo_actions(self):
        self.act_undo.setEnabled(bool(self._undo_stack))
        self.act_redo.setEnabled(bool(self._redo_stack))

    # ------------------------------------------------------------------ #
    # Projects
    # ------------------------------------------------------------------ #
    def _build_projects_menu(self):
        """Rebuild the Projects menu: project actions + known projects."""
        m = self._projects_menu
        m.clear()
        m.addAction("Start a project…").triggered.connect(self.start_project)
        m.addAction("Open project folder…").triggered.connect(self.open_project)
        m.addSeparator()
        m.addAction("Analyze images into project…").triggered.connect(self.annotate_into_project)
        m.addAction("Add images or folders to project…").triggered.connect(self.add_to_project)
        m.addAction(self.act_review)     # reused persistent action (has Ctrl+R)
        m.addAction("Export project results…").triggered.connect(self.export_project_results)
        m.addAction("Export training dataset…").triggered.connect(self.export_training_data)
        m.addSeparator()
        known = appconfig.known_projects()
        if known:
            heading = m.addAction("Recent projects")
            heading.setEnabled(False)
            active = str(Path(self.project.root).resolve()) if self.project else None
            for e in known:
                mark = "● " if str(Path(e["path"]).resolve()) == active else "   "
                act = m.addAction(f"{mark}{e['name']}")
                act.setToolTip(e["path"])
                act.triggered.connect(lambda _=False, p=e["path"]: self._open_project_path(p))
        else:
            na = m.addAction("(no projects yet)")
            na.setEnabled(False)

    def _activate_project(self, project: Project, *, adopt: bool = False):
        """Make ``project`` the document on screen.

        Another document that is on screen is put away under its own tab first.
        ``adopt`` is for saving a single image into a project: the image stays
        on screen and becomes the project's document, and its own tab goes.
        """
        key = str(project.root)
        if not self._switching_doc and key != self._current_doc_key:
            if adopt:
                old = self._doc_index(self._current_doc_key) if self._current_doc_key else -1
                if old >= 0:
                    self._switching_doc = True
                    try:
                        self.doc_tabs.removeTab(old)
                    finally:
                        self._switching_doc = False
                self._doc_states.pop(key, None)
            else:
                self._stash_doc()
                if key in self._doc_states:
                    # The project is open in a tab: bring it back as it was left.
                    self._switching_doc = True
                    try:
                        self._restore_doc(key)
                        self.doc_tabs.setCurrentIndex(self._doc_index(key))
                    finally:
                        self._switching_doc = False
                    self._current_doc_key = key
                    return
                self._clear_document()
        self.project = project
        self._open_doc_tab("project", str(project.root), Path(project.root).name)
        project.backfill_reviewed()          # one-time, for pre-index projects
        appconfig.register_project(project.root, Path(project.root).name)
        self.setWindowTitle(f"Phloemetry — project: {Path(project.root).name}")
        self.statusBar().showMessage(f"Project: {project.root}")
        self._refresh_qc()
        self.projects_view.set_active(project.root)
        n = len(self._nav_paths())
        if n:
            self.statusBar().showMessage(
                f"Project: {Path(project.root).name} — {n} annotated image(s). "
                "Pick one in the Annotations (QC) panel to review.")
        # Keep the image on screen if one is open; otherwise show the tiles so the
        # newly-active project is visible rather than an empty canvas.
        if self.loaded is None:
            self.show_projects()

    def start_project(self):
        """Name, location, images: creating a project used to stop after two.

        The third step was hidden in a menu, so a new project sat empty until the
        user found "Analyze folder into project". Now the images are asked for
        as part of starting, and the analysis begins straight away.
        """
        name, ok = QInputDialog.getText(self, "Start a project", "Project name:")
        if not ok or not name.strip():
            return
        parent = QFileDialog.getExistingDirectory(self, "Where to create the project")
        if not parent:
            return
        root = Path(parent) / name.strip()
        if (root / "project.json").exists():
            self._activate_project(Project.open(root))
            return

        picker = SourcePickerDialog(
            self, title=f"Images for “{name.strip()}”",
            ok_label="Create project and analyze {n} image(s)",
            empty_label="Create project without images", allow_empty=True)
        if picker.exec() != QDialog.Accepted:
            return
        try:
            project = Project.create(root, name.strip())
        except Exception as e:
            QMessageBox.critical(self, "Project error", str(e))
            return
        project.add_sources(picker.sources())
        self._activate_project(project)
        images = picker.images()
        if not images:
            QMessageBox.information(
                self, "Project created",
                f"Project '{name.strip()}' is ready at:\n{root}\n\n"
                "Add images any time: Projects → Add images or folders to project…")
            return
        self._arm_batch(project, images)

    def add_to_project(self):
        """Add more images or folders to the active project and analyze them.

        Images the project has already analyzed are left alone, so adding a
        folder that overlaps what is there does not throw away reviewed work.
        Restart is the explicit way to redo an image.
        """
        if self._worker is not None and self._worker.isRunning():
            return
        if self.project is None:
            self.open_project()
            if self.project is None:
                return
        project = self.project
        picker = SourcePickerDialog(
            self, title=f"Add images to “{Path(project.root).name}”",
            ok_label="Add and analyze {n} image(s)")
        if picker.exec() != QDialog.Accepted:
            return
        project.add_sources(picker.sources())
        self._arm_batch(project, picker.images())

    def _arm_batch(self, project: Project, files: list[Path]):
        """Put a batch behind the Analyze button instead of starting it at once.

        A batch launched straight from the project picker ran with whatever the
        analysis panel happened to hold, and the panel was not even on screen
        until the working window opened. So the window opens on the Analyze tab
        first, with the button naming what it will do; the user sets strategy,
        pore filters and conductivity, then presses it. Loading an image or
        leaving the project drops the pending batch.
        """
        self._pending_batch = (project, list(files))
        self.show_canvas()
        self._show_tab(self.TAB_ANALYZE)
        n = len(files)
        self.params_panel.analyze_btn.setText(
            f"Analyze {n} image(s) into {Path(project.root).name}")
        self._set_analyze_enabled(True)
        self.statusBar().showMessage(
            f"{n} image(s) ready. Set the analysis options on the left, then press "
            "Analyze to start.")

    def _disarm_batch(self):
        if self._pending_batch is None:
            return
        self._pending_batch = None
        self.params_panel.analyze_btn.setText("Analyze")
        self._set_analyze_enabled(self.loaded is not None)

    def _run_project_batch(self, project: Project, files: list[Path], *,
                           replace_existing: bool = False):
        """Analyze ``files`` into ``project``, asking about calibration first.

        Skips images that already have a result unless ``replace_existing``;
        then resolves calibration for whatever lacks metadata before the worker
        starts, so no image fails silently on the background thread.
        """
        if self._worker is not None and self._worker.isRunning():
            return
        files = [Path(f) for f in files]
        if replace_existing:
            todo, skipped = files, 0
        else:
            todo = [f for f in files if not project.has_result(f)]
            skipped = len(files) - len(todo)
        if not todo:
            QMessageBox.information(
                self, "Nothing to analyze",
                f"All {len(files)} image(s) are already analyzed in this project.\n"
                "Use Restart on the project tile to redo them.")
            return

        def then(cals: dict, to_run: list[Path]):
            self._launch_project_batch(project, to_run, cals, skipped=skipped)

        self._resolve_batch_calibrations(todo, then)

    def _launch_project_batch(self, project: Project, files: list[Path],
                              cals: dict, *, skipped: int = 0):
        if not files:
            QMessageBox.information(self, "Nothing to analyze",
                                    "No images were left to analyze.")
            return
        params = self._batch_params()
        if params is None:
            return
        n_files = len(files)
        tally = {"n": 0, "n_files": n_files, "failures": [], "skipped": skipped}

        def job(emit):
            for i, f in enumerate(files):
                emit(int(i * 100 / n_files), f"Loading images ({i + 1}/{n_files})")
                try:
                    # A per-image calibration from the prompt wins; otherwise the
                    # file's own metadata, which the pre-scan confirmed exists.
                    r = analyze_file(f, calibration=cals.get(str(f)), params=params)
                    # The result already carries the hash and dimensions, so the
                    # image is not decoded a second time; on 27 MB frames that
                    # second load cost as much as the first.
                    # Each project save opens its own SQLite connection, so this is
                    # safe on the worker thread.
                    project.save_calibration(r.image_sha1 or f.stem, str(f), r.image_width,
                                             r.image_height, r.calibration)
                    project.save_result(r)
                    tally["n"] += 1
                except Exception as e:                       # noqa: BLE001
                    tally["failures"].append(f"{f.name}: {e}")
                emit(int((i + 1) * 100 / n_files), f"Analyzing ({i + 1}/{n_files})")
            return dict(tally)

        self._set_analyze_enabled(False)
        self.progress_ribbon.start(
            f"Analyzing {n_files} image(s) into {Path(project.root).name} · "
            f"{self._strategy_label(params)}")
        self._start_worker(job, self._on_annotate_done, partial=tally)

    # ---- calibration for images without metadata ---- #
    def _resolve_batch_calibrations(self, files: list[Path], then):
        """Find the images with no embedded pixel size and calibrate them first.

        ``then(cals, files)`` is called with a ``{path: Calibration}`` map for the
        images that needed one and the list to run (shorter if the user left
        some out). A header-only probe finds the affected images before anything
        starts, so the question comes up front instead of as a failure later.
        Each of them is shown in :class:`CalibrationPromptDialog`, where its
        scale bar is drawn on a preview: the bar's stated length can only be
        read off the image, so the image has to be on screen when it is asked.
        """
        need = [f for f in files if probe_calibration(f) is None]
        if not need:
            then({}, list(files))
            return

        default_um = None
        if self.calibration is not None and self.calibration.source in (
                CalibrationSource.MANUAL_ENTRY, CalibrationSource.MANUAL_SCALEBAR):
            default_um = self.calibration.um_per_px_x

        dlg = CalibrationPromptDialog(
            self, files=need, default_um_per_px=default_um,
            default_length=self.cal_panel.scalebar_length(),
            default_unit=self.cal_panel.scalebar_unit())
        if dlg.exec() != QDialog.Accepted:
            self.statusBar().showMessage("Analysis cancelled.")
            return
        stated = dlg.last_scalebar()
        if stated is not None:               # the side panel remembers the last bar
            self.cal_panel.length.setValue(stated[0])
            self.cal_panel.unit.setCurrentText(stated[1])
        drop = dlg.skipped()
        then(dlg.calibrations(), [f for f in files if str(f) not in drop])

    def _on_scalebar_drawn(self, x1, y1, x2, y2):
        cal = calibration_from_scalebar(
            (x1, y1), (x2, y2), self.cal_panel.scalebar_length(), self.cal_panel.scalebar_unit())
        self.calibration = cal
        self.canvas.calibration = cal
        self.cal_panel.show_calibration(cal)
        self.statusBar().showMessage(cal.notes)

    def _open_project_path(self, path: str) -> Project | None:
        """Attach a project by path (no navigation of its own)."""
        try:
            project = Project.open(path)
        except Exception as e:
            QMessageBox.critical(self, "Project error", str(e))
            return None
        self._activate_project(project)
        return project

    def _project_action(self, action: str, path: str):
        """Handle a button pressed inside a project tile."""
        if action == "reveal":
            self._reveal(path)
            return
        if action == "remove":
            try:
                self._forget_project(Project(path))
            except Exception as e:                       # noqa: BLE001
                QMessageBox.critical(self, "Project error", str(e))
            return

        project = self._open_project_path(path)
        if project is None:
            return
        if action == "restart":
            self._restart_project(project)
            return
        target = self._resume_path()                     # "continue"
        if target and self.loaded is not None and \
                Path(self.loaded.path).resolve() == Path(target).resolve():
            self.show_canvas()                           # its tab already holds it
        elif target:
            self._qc_open(target)
        else:
            self._show_tab(self.TAB_ANALYZE)
            QMessageBox.information(
                self, Path(path).name,
                "This project has no analyzed images yet.\n\n"
                "Use Projects → Add images or folders to project… to fill it.")

    def _restart_project(self, project: Project):
        """Re-analyse every image in a project, discarding saved corrections.

        Destructive: the saved annotations *are* the reviewed ground truth, so
        this confirms first and copies the current annotations aside beforehand,
        which makes an accidental restart recoverable.
        """
        if self._worker is not None and self._worker.isRunning():
            return
        items = [i for i in project.qc_items() if not i["missing"]]
        name = Path(project.root).name
        if not items:
            QMessageBox.information(
                self, name, "This project has no analyzed images to re-analyse.")
            return
        n = len(items)
        reviewed = sum(1 for i in items if i["reviewed"])

        warn = (f"Re-analyse all {n} image(s) in “{name}” with the current settings?"
                "<br><br>Every saved annotation is replaced.")
        if reviewed:
            warn += (f" <b>{reviewed} reviewed image(s) would lose their manual "
                     "corrections</b> — the tube, plate and pore edits you made, "
                     "which are also your training ground truth.")
        warn += ("<br><br>A copy of the current annotations is saved alongside the "
                 "project first, so this can be undone by hand.")
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Warning)
        box.setWindowTitle("Restart analysis")
        box.setText(warn)
        go = box.addButton(f"Re-analyse {n} image(s)", QMessageBox.DestructiveRole)
        box.addButton("Cancel", QMessageBox.RejectRole)
        box.setDefaultButton(box.buttons()[-1])          # default to Cancel
        box.exec()
        if box.clickedButton() is not go:
            return

        self._run_project_reanalysis(project, items)

    def _run_project_reanalysis(self, project: Project, items: list[dict]):
        """Re-analyse the given project images with the current settings.

        Shared by Restart (from a project tile) and by "apply to all images"
        when re-analysing from the working window. Both are destructive, so both
        back the annotations up first; the caller owns the confirmation, because
        the two arrive with different framing.

        Images without embedded calibration are asked about before anything
        runs, the same way a fresh batch is; the backup is taken only once the
        run is actually going ahead, so cancelling at the prompt leaves nothing
        behind.
        """
        name = Path(project.root).name
        files = [Path(i["path"]) for i in items]

        def then(cals: dict, run: list[Path]):
            if not run:
                QMessageBox.information(self, name, "No images were left to re-analyse.")
                return
            params = self._batch_params()
            if params is None:
                return
            backup = self._backup_annotations(project)
            n_files = len(run)
            tally = {"n": 0, "n_files": n_files, "failures": [],
                     "backup": str(backup) if backup else None}

            def job(emit):
                for idx, f in enumerate(run):
                    emit(int(idx * 100 / n_files), f"Re-analysing ({idx + 1}/{n_files})")
                    try:
                        r = analyze_file(f, calibration=cals.get(str(f)), params=params)
                        project.save_calibration(r.image_sha1 or f.stem, str(f), r.image_width,
                                                 r.image_height, r.calibration)
                        project.save_result(r)               # reviewed resets to False
                        tally["n"] += 1
                    except Exception as e:                   # noqa: BLE001
                        tally["failures"].append(f"{f.name}: {e}")
                    emit(int((idx + 1) * 100 / n_files),
                         f"Re-analysing ({idx + 1}/{n_files})")
                return dict(tally)

            self._set_analyze_enabled(False)
            # Land on the working window: the first re-analysed image replaces
            # whatever was on screen when the run finishes.
            self.show_canvas()
            self.progress_ribbon.start(
                f"Re-analysing {n_files} image(s) — {name} · {self._strategy_label(params)}")
            self._start_worker(job, self._on_restart_done, partial=tally)

        self._resolve_batch_calibrations(files, then)

    @staticmethod
    def _backup_annotations(project: Project):
        """Copy the annotations folder aside before a destructive re-analysis."""
        import datetime as _dt
        import shutil
        src = Path(project.root) / "annotations"
        if not src.exists():
            return None
        stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
        dst = Path(project.root) / f"annotations_backup_{stamp}"
        try:
            shutil.copytree(src, dst)
            return dst
        except Exception:                                # noqa: BLE001
            return None

    def _on_restart_done(self, res: dict):
        self._refresh_qc()
        # Land on this project's first image, whatever was on screen before. After
        # a restart the canvas would otherwise still hold an image from wherever
        # the user had been, which is not what they just re-analysed.
        paths = self._nav_paths()
        if paths:
            self._qc_open(paths[0])
        else:
            self.result = None
            self.results_panel.set_result(None)
        self._show_tab(self.TAB_QC)
        msg = f"Re-analysed {res['n']}/{res['n_files']} image(s). All are now unreviewed."
        if res.get("backup"):
            msg += f"\n\nPrevious annotations were copied to:\n{res['backup']}"
        if res["failures"]:
            msg += "\n\nFailed:\n" + "\n".join(res["failures"][:10])
        QMessageBox.information(self, "Restart complete", msg)

    def _resume_path(self) -> str | None:
        """Where "Continue" should land: last image open, else first unreviewed."""
        if self.project is None:
            return None
        last = appconfig.last_image(self.project.root)
        if last:
            return last
        for item in self.project.qc_items():
            if not item["reviewed"] and not item["missing"]:
                return item["path"]
        paths = self._nav_paths()
        return paths[0] if paths else None

    @staticmethod
    def _reveal(path):
        """Show a folder in the OS file manager."""
        import subprocess
        import sys
        p = str(path)
        try:
            if sys.platform == "darwin":
                subprocess.Popen(["open", p])
            elif sys.platform.startswith("win"):
                subprocess.Popen(["explorer", p])
            else:
                subprocess.Popen(["xdg-open", p])
        except Exception:
            pass

    def _forget_project(self, project: Project):
        """Drop a project from the Projects list. Files are never touched."""
        name = Path(project.root).name
        ok = QMessageBox.question(
            self, "Remove from list",
            f"Remove <b>{name}</b> from the Projects list?<br><br>"
            "This only clears it from this list. Nothing on disk is deleted — the "
            "folder, its micrographs and its annotations all stay where they are, "
            "and you can add it back with “Open folder…”.",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if ok != QMessageBox.Yes:
            return
        appconfig.forget_project(project.root)
        if self.project is not None and Path(self.project.root) == Path(project.root):
            self.project = None
            self._refresh_qc()
            self.projects_view.set_active(None)
        self.show_projects()
        self.statusBar().showMessage(f"Removed “{name}” from the list. Files were not deleted.")

    def open_project(self, *, adopt: bool = False):
        path = QFileDialog.getExistingDirectory(self, "Choose or create a project folder")
        if not path:
            return
        try:
            proj = (Project.open(path) if (Path(path) / "project.json").exists()
                    else Project.create(path))
        except Exception as e:
            QMessageBox.critical(self, "Project error", str(e))
            return
        self._activate_project(proj, adopt=adopt)

    def save_to_project(self):
        if self.result is None or self.loaded is None:
            QMessageBox.information(self, "Nothing to save", "Analyze an image first.")
            return
        if self.project is None:
            # The image on screen goes into the project the user picks.
            self.open_project(adopt=True)
            if self.project is None:
                return
        self.project.save_calibration(self.loaded.sha1, self.loaded.path,
                                      self.loaded.width, self.loaded.height, self.calibration)
        ann = self.project.save_result(self.result)
        self._dirty = False
        self.statusBar().showMessage(f"Saved calibration + result to {ann}")
        self._refresh_qc()

    def export_results(self):
        """Export the current single-image result: pick folder + name + format."""
        if self.result is None or self.loaded is None:
            QMessageBox.information(self, "Nothing to export", "Analyze an image first.")
            return
        default = str(Path(self.loaded.path).with_suffix("").name + "_results.xlsx")
        path, selected = QFileDialog.getSaveFileName(
            self, "Export results", default,
            "Excel workbook (*.xlsx);;CSV file (*.csv);;PDF report (*.pdf)")
        if not path:
            return
        path = _ensure_ext(path, selected)
        _busy(True)
        try:
            if path.lower().endswith(".csv"):
                out = export_single_image_csv(self.result, path)
            elif path.lower().endswith(".pdf"):
                overlay = self._render_overlay_png()
                out = export_single_image_pdf(self.result, path, overlay_png=overlay)
            else:
                out = export_single_image_excel(self.result, path)
        except Exception as e:
            _busy(False)
            QMessageBox.critical(self, "Export failed", f"{type(e).__name__}: {e}")
            return
        _busy(False)
        self._dirty = False                 # a single image's export is its save
        QMessageBox.information(self, "Exported", f"Wrote:\n{out}")

    def _render_overlay_png(self) -> str | None:
        """Render the current overlay to a temp PNG for embedding in a PDF."""
        if self.result is None or self.loaded is None:
            return None
        import tempfile
        from ..core import save_overlay_png
        base = self.loaded.rgb if self.loaded.rgb is not None else self.loaded.gray
        p = Path(tempfile.gettempdir()) / f"phloemetry_overlay_{id(self.result)}.png"
        # Export what is on screen, including the optional estimate layers, so a
        # figure in a report matches the image the user actually reviewed.
        save_overlay_png(
            base, self.result, str(p),
            show_tubes=self.canvas.show_tubes,
            show_plates=self.canvas.show_plates,
            show_pores=self.canvas.show_pores,
            show_labels=self.canvas.show_labels,
            show_contributions=self.canvas.show_contributions,
            band_colors=[c.name() for c in self.canvas.band_colors],
            show_reconstruction=self.canvas.show_reconstruction,
            show_tilt=self.canvas.show_tilt)
        return str(p)

    def batch_analyze(self):
        if self._worker is not None and self._worker.isRunning():
            return
        folder = QFileDialog.getExistingDirectory(self, "Folder of micrographs")
        if not folder:
            return
        out = QFileDialog.getExistingDirectory(self, "Output folder")
        if not out:
            return
        files = [f for f in sorted(Path(folder).iterdir())
                 if f.suffix.lower() in SUPPORTED_SUFFIXES]
        if not files:
            QMessageBox.information(self, "No images",
                                    "No supported micrographs found in that folder.")
            return

        def then(cals: dict, to_run: list[Path]):
            self._launch_export_batch(to_run, cals, out, Path(folder).name)

        self._resolve_batch_calibrations(files, then)

    def _launch_export_batch(self, files: list[Path], cals: dict, out: str, label: str):
        if not files:
            QMessageBox.information(self, "Nothing to analyze",
                                    "No images were left to analyze.")
            return
        params = self._batch_params()
        if params is None:
            return
        n = len(files)
        tally = {"n": 0, "n_files": n, "failures": [], "results": [], "out": out}

        def job(emit):
            for i, f in enumerate(files):
                emit(int(i * 100 / n), f"Loading images ({i + 1}/{n})")
                try:
                    r = analyze_file(f, calibration=cals.get(str(f)), params=params)
                    img = load_image(f)
                    base = img.rgb if img.rgb is not None else img.gray
                    export_all(r, base, Path(out) / f.stem, stem=f.stem)
                    tally["results"].append(r)
                    tally["n"] += 1
                except Exception as e:                       # noqa: BLE001
                    tally["failures"].append(f"{f.name}: {e}")
                emit(int((i + 1) * 100 / n), f"Analyzing ({i + 1}/{n})")
            if tally["results"]:
                export_batch(tally["results"], out)
            return dict(tally)

        self._set_analyze_enabled(False)
        self.progress_ribbon.start(
            f"Analyzing {n} image(s) from {label} · {self._strategy_label(params)}")
        self._start_worker(job, self._on_batch_done, partial=tally)

    def _on_batch_done(self, res: dict):
        summary = f"Analyzed {len(res['results'])}/{res['n']} images.\nOutput: {res['out']}"
        if res["failures"]:
            summary += "\n\nSkipped/failed:\n" + "\n".join(res["failures"][:15])
        QMessageBox.information(self, "Batch complete", summary)

    # ------------------------------------------------------------------ #
    # Training-data pipeline
    # ------------------------------------------------------------------ #
    def review_annotations(self):
        """List the project's saved annotations and open one for review."""
        if self.project is None:
            self.open_project()
            if self.project is None:
                return
        results = self.project.all_results()
        if not results:
            QMessageBox.information(
                self, "No annotations",
                "This project has no saved annotations yet.\n"
                "Use Projects → Add images or folders to project… first.")
            return
        items, self._review_map = [], {}
        for r in sorted(results, key=lambda r: Path(r.image_path).name):
            name = Path(r.image_path).name
            missing = "" if Path(r.image_path).exists() else "  [image missing]"
            label = (f"{name}  —  {r.image_stats.count} pores, "
                     f"{len(r.tubes)} tube{missing}")
            items.append(label)
            self._review_map[label] = r.image_path
        choice, ok = QInputDialog.getItem(
            self, "Review annotations",
            f"{len(items)} annotated image(s). Pick one to open:", items, 0, False)
        if not ok or not choice:
            return
        path = self._review_map[choice]
        if not Path(path).exists():
            QMessageBox.warning(self, "Image missing",
                               f"The original micrograph was not found:\n{path}")
            return
        self._load_path(path)

    def _qc_open(self, path: str):
        if not Path(path).exists():
            QMessageBox.warning(self, "Image missing",
                               f"The original micrograph was not found:\n{path}")
            return
        self._load_path(path)

    @staticmethod
    def _is_reviewed(r) -> bool:
        if getattr(r, "reviewed", False):
            return True
        items = list(r.pores) + list(r.tubes) + list(r.plates)
        return any(getattr(x, "source", None) and x.source.value != "auto" for x in items)

    def _refresh_qc(self):
        """Rebuild the QC list from the attached project's annotations."""
        if self.project is None:
            self.qc_panel.set_items([])
            self._update_qc_tab_enabled()
            return
        # Read from the project index: parsing every annotation JSON here would
        # re-read all pore polygons on each save during review.
        self.qc_panel.set_items(self.project.qc_items())
        self._update_nav_ribbon()
        self._update_qc_tab_enabled()

    def annotate_into_project(self):
        """Analyze images or folders into a project, as reviewable annotations."""
        if self._worker is not None and self._worker.isRunning():
            return
        picker = SourcePickerDialog(self, title="Images to analyze into the project",
                                    ok_label="Analyze {n} image(s)")
        if picker.exec() != QDialog.Accepted:
            return
        if self.project is None:
            self.open_project()
            if self.project is None:
                return
        self.project.add_sources(picker.sources())
        self._arm_batch(self.project, picker.images())

    def _on_annotate_done(self, res: dict):
        self._refresh_qc()
        # A folder run ends with a list of images to review, so point there next.
        self._show_tab(self.TAB_QC)
        head = f"Analyzed {res['n']}/{res['n_files']} image(s) into the project."
        if res.get("skipped"):
            head += f" {res['skipped']} already analyzed and left as they were."
        if res["failures"]:
            head += "\n\nFailed:\n" + "\n".join(res["failures"][:10])
        self._offer_review_or_export(head)

    def _offer_review_or_export(self, head: str):
        """After a batch analysis, let the user review first or auto-export now."""
        box = QMessageBox(self)
        box.setWindowTitle("Analysis complete")
        box.setText(head + "\n\nReview the results before exporting, or export now?")
        review = box.addButton("Review results before export", QMessageBox.AcceptRole)
        skip = box.addButton("Skip review and auto-export results", QMessageBox.DestructiveRole)
        box.addButton("Later", QMessageBox.RejectRole)
        box.exec()
        clicked = box.clickedButton()
        if clicked is review:
            self.statusBar().showMessage(
                "Review in the Annotations (QC) panel — double-click an image, correct, "
                "Save to project — then Projects → Export project results.")
            # Open the first not-yet-reviewed image to start the review.
            self._open_first_unreviewed()
        elif clicked is skip:
            self.export_project_results()

    def _open_first_unreviewed(self):
        if self.project is None:
            return
        for r in self.project.all_results():
            if not self._is_reviewed(r) and Path(r.image_path).exists():
                self._load_path(r.image_path)
                return

    def export_project_results(self):
        """Export the whole project to one Excel workbook (or CSV summary)."""
        if self.project is None:
            self.open_project()
            if self.project is None:
                return
        results = self.project.all_results()
        if not results:
            QMessageBox.information(self, "Nothing to export",
                                   "This project has no analyzed images yet.")
            return
        default = str(Path(self.project.root) / f"{Path(self.project.root).name}_results.xlsx")
        path, selected = QFileDialog.getSaveFileName(
            self, "Export project results", default, _RESULT_FILTER)
        if not path:
            return
        path = _ensure_ext(path, selected)
        _busy(True)
        try:
            if path.lower().endswith(".csv"):
                out = export_project_csv(results, path)
            elif path.lower().endswith(".pdf"):
                out = export_project_pdf(results, path)
            else:
                out = export_project_excel(results, path)
        except Exception as e:
            _busy(False)
            QMessageBox.critical(self, "Export failed", f"{type(e).__name__}: {e}")
            return
        _busy(False)
        QMessageBox.information(self, "Exported",
                               f"Wrote {len(results)} image(s) to:\n{out}")

    def export_training_data(self):
        """Export all accumulated project annotations as an ML training dataset."""
        if self.result is not None and self.loaded is not None and self.project is not None:
            self.save_to_project()   # include the current image's latest edits
        if self.project is None:
            self.open_project()
            if self.project is None:
                return
        out = QFileDialog.getExistingDirectory(self, "Training-dataset output folder")
        if not out:
            return
        _busy(True)
        try:
            summary = self.project.export_training_dataset(out)
        except Exception as e:
            _busy(False)
            QMessageBox.critical(self, "Export failed", f"{type(e).__name__}: {e}")
            return
        _busy(False)
        msg = (f"Exported {summary['n_images']} image(s) "
               f"({summary['n_train']} train / {summary['n_val']} val), "
               f"{summary['n_pores']} pore(s).\n\nDataset: {summary['out_dir']}")
        if summary["warnings"]:
            msg += "\n\n" + "\n".join(summary["warnings"][:8])
        QMessageBox.information(self, "Training dataset exported", msg)
