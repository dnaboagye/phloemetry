"""Start screen and the tiled Projects view.

Phloemetry is project-centric: most work is a folder of micrographs analyzed,
reviewed, and exported together. These two views make that the front door instead
of an empty canvas.

* :class:`WelcomeView` — what the app shows on launch: the primary ways in (new
  project, open project, single image, analyze a folder) plus the most recent
  projects.
* :class:`ProjectsView` — every known project as a tile with its progress
  (analyzed / reviewed / pores), reachable at any time from the Projects button.

Both are pure view widgets: they emit intent signals and the main window performs
the action, so project logic stays in one place.
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from ..core import appconfig

# Shared palette (matches the ribbons).
BG = "#0E1218"
CARD = "#171C24"
CARD_HOVER = "#1E2530"
LINE = "#2A323D"
TEXT = "#E4E9F0"
MUTED = "#8A94A6"
ACCENT = "#2563EB"

_CARD_QSS = (
    f"QFrame#Card{{background:{CARD};border:1px solid {LINE};border-radius:12px;}}"
    f"QFrame#Card:hover{{background:{CARD_HOVER};border-color:{ACCENT};}}"
)


def _pill_qss(primary: bool = False, danger: bool = False) -> str:
    """Small pill button, shaped like the "open" badge so the tile reads as one."""
    if primary:
        bg, fg, border = ACCENT, "#FFFFFF", ACCENT
    elif danger:
        bg, fg, border = "transparent", "#C98A8A", "#4A3A3D"
    else:
        bg, fg, border = "transparent", TEXT, LINE
    hover = ACCENT if not danger else "#C05A5A"
    return (
        f"QPushButton{{background:{bg};color:{fg};border:1px solid {border};"
        "border-radius:8px;padding:1px 10px;font-size:10.5px;font-weight:600;}"
        f"QPushButton:hover{{border-color:{hover};color:"
        f"{'#FFFFFF' if primary else hover};}}")


class _ClickableCard(QFrame):
    """A card that behaves like a button (whole surface is the hit target)."""

    clicked = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("Card")
        self.setStyleSheet(_CARD_QSS)
        self.setCursor(Qt.PointingHandCursor)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton and self.rect().contains(event.position().toPoint()):
            self.clicked.emit()


def _action_card(title: str, subtitle: str, glyph: str) -> _ClickableCard:
    card = _ClickableCard()
    lay = QHBoxLayout(card)
    lay.setContentsMargins(16, 14, 16, 14)
    lay.setSpacing(14)

    from .icons import icon_pixmap
    icon = QLabel()
    icon.setPixmap(icon_pixmap(glyph, 26, ACCENT))
    icon.setFixedWidth(38)
    icon.setAlignment(Qt.AlignCenter)
    lay.addWidget(icon)

    text = QVBoxLayout()
    text.setSpacing(2)
    t = QLabel(title)
    t.setStyleSheet(f"color:{TEXT};font-size:15px;font-weight:600;")
    s = QLabel(subtitle)
    s.setStyleSheet(f"color:{MUTED};font-size:11.5px;")
    s.setWordWrap(True)
    text.addWidget(t)
    text.addWidget(s)
    lay.addLayout(text, 1)
    return card


class ProjectTile(_ClickableCard):
    """One project: name, location, and progress counts."""

    #: Which in-tile action was pressed: continue / first / reveal / remove.
    action = Signal(str)

    def __init__(self, info: dict, active: bool = False, parent=None):
        super().__init__(parent)
        self.info = info
        self._active = active
        self._selected = False
        if active:
            self.setStyleSheet(
                _CARD_QSS + f"QFrame#Card{{border:2px solid {ACCENT};}}")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(6)

        head = QHBoxLayout()
        name = QLabel(info.get("name") or Path(info["path"]).name)
        name.setStyleSheet(f"color:{TEXT};font-size:15px;font-weight:600;")
        head.addWidget(name, 1)
        if active:
            badge = QLabel("open")
            badge.setStyleSheet(
                f"color:white;background:{ACCENT};border-radius:7px;"
                "padding:1px 8px;font-size:10px;font-weight:600;")
            head.addWidget(badge, 0, Qt.AlignRight)
        lay.addLayout(head)

        path = QLabel(info["path"])
        path.setStyleSheet(f"color:{MUTED};font-size:10.5px;")
        path.setWordWrap(True)
        lay.addWidget(path)

        n_an = info.get("n_analyzed", 0)
        n_rv = info.get("n_reviewed", 0)
        stats = QLabel(f"{n_an} analyzed   ·   {n_rv} reviewed   ·   "
                       f"{info.get('n_pores', 0):,} pores")
        stats.setStyleSheet(f"color:{TEXT};font-size:11.5px;")
        lay.addWidget(stats)

        # Review progress bar (analyzed images that have been signed off).
        pct = int(round(100 * n_rv / n_an)) if n_an else 0
        track = QFrame()
        track.setFixedHeight(6)
        track.setStyleSheet(f"background:{BG};border-radius:3px;")
        tl = QHBoxLayout(track)
        tl.setContentsMargins(0, 0, 0, 0)
        fill = QFrame()
        fill.setStyleSheet(f"background:{ACCENT};border-radius:3px;")
        tl.addWidget(fill, max(pct, 0))
        spacer = QFrame()
        spacer.setStyleSheet("background:transparent;")
        tl.addWidget(spacer, max(100 - pct, 0))
        lay.addWidget(track)

        foot = QLabel(f"{pct}% reviewed" if n_an else "no analyses yet")
        foot.setStyleSheet(f"color:{MUTED};font-size:10.5px;")
        lay.addWidget(foot)

        # Actions live inside the tile, revealed when it is selected, rather than
        # in a dialog over the page.
        self.actions_row = QWidget()
        self.actions_row.setStyleSheet("background:transparent;")
        ar = QHBoxLayout(self.actions_row)
        ar.setContentsMargins(0, 6, 0, 0)
        ar.setSpacing(6)
        specs = [("Continue", "continue", True), ("Restart", "restart", False),
                 ("Show in folder", "reveal", False), ("Remove", "remove", False)]
        resume = info.get("last_image")
        tips = {
            "restart": "Re-analyse every image with the current settings. This "
                       "replaces the saved annotations and discards manual "
                       "corrections — you are asked to confirm first.",
            "reveal": "Open this project's folder in the file manager.",
            "remove": "Take this project off the list. Nothing on disk is deleted.",
        }
        self.btn_continue: QPushButton | None = None
        for label, key, primary in specs:
            b = QPushButton(label)
            b.setCursor(Qt.PointingHandCursor)
            b.setFixedHeight(22)
            b.setStyleSheet(_pill_qss(primary, danger=(key == "remove")))
            if key == "continue":
                b.setToolTip(f"Resume at {Path(resume).name}" if resume
                             else "Open this project at the first image to review.")
                # Continue is the default action: it takes focus when the tile is
                # selected, so Return runs it, and it is what a double-click does.
                b.setDefault(True)
                b.setAutoDefault(True)
                self.btn_continue = b
            else:
                b.setToolTip(tips[key])
                b.setAutoDefault(False)
            b.clicked.connect(lambda _=False, k=key: self.action.emit(k))
            ar.addWidget(b)
        ar.addStretch(1)
        self.actions_row.setVisible(False)
        lay.addWidget(self.actions_row)

    def set_selected(self, on: bool):
        """Selecting a tile reveals its actions and outlines it."""
        self._selected = on
        base = _CARD_QSS
        if on:
            base += f"QFrame#Card{{border:2px solid {ACCENT};background:{CARD_HOVER};}}"
        elif self._active:
            base += f"QFrame#Card{{border:2px solid {ACCENT};}}"
        self.setStyleSheet(base)
        self.actions_row.setVisible(on)
        if on and self.btn_continue is not None:
            self.btn_continue.setFocus(Qt.OtherFocusReason)   # Return → Continue

    def mouseDoubleClickEvent(self, event):
        """Double-clicking a tile runs the default action."""
        if event.button() == Qt.LeftButton:
            self.action.emit("continue")


def _project_infos(limit: int | None = None) -> list[dict]:
    """Registry entries enriched with per-project counts (index reads only)."""
    from ..core.project import Project

    out = []
    for e in appconfig.known_projects()[: limit or None]:
        info = {"name": e.get("name"), "path": e["path"],
                "n_images": 0, "n_analyzed": 0, "n_reviewed": 0, "n_pores": 0}
        try:
            info.update(Project(e["path"]).summary())
            info["name"] = e.get("name") or info["name"]
        except Exception:
            pass
        info["path"] = e["path"]
        info["last_image"] = e.get("last_image")     # for the Continue tooltip
        out.append(info)
    return out


class _TileHost:
    """Shared single-selection behaviour for a group of project tiles."""

    def _reset_tiles(self):
        self._tiles: list[ProjectTile] = []

    def _wire_tile(self, tile: "ProjectTile", emit_action):
        self._tiles.append(tile)
        tile.clicked.connect(lambda t=tile: self._select_tile(t))
        tile.action.connect(lambda key, t=tile: emit_action(key, t.info["path"]))

    def _select_tile(self, tile: "ProjectTile"):
        for t in self._tiles:
            t.set_selected(t is tile and not t._selected)


class WelcomeView(QWidget, _TileHost):
    """Launch screen: the ways into the app, plus recent projects."""

    new_project = Signal()
    open_project = Signal()
    open_image = Signal()
    analyze_folder = Signal()
    project_action = Signal(str, str)      # (action, project path)
    show_all_projects = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        # A bare QWidget ignores a stylesheet background unless it is told to draw
        # a styled background; without this the page renders on the light default.
        self.setObjectName("WelcomeView")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setStyleSheet(f"QWidget#WelcomeView{{background:{BG};}}")
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setStyleSheet("background:transparent;")
        scroll.viewport().setStyleSheet("background:transparent;")
        outer.addWidget(scroll)

        body = QWidget()
        body.setStyleSheet("background:transparent;")
        scroll.setWidget(body)
        self._lay = QVBoxLayout(body)
        self._lay.setContentsMargins(48, 40, 48, 40)
        self._lay.setSpacing(18)
        self._build_header()
        self._build_actions()

        # Dynamic area is one swappable container widget, so a rebuild can never
        # leave an orphaned tile painting over the page.
        self._reset_tiles()
        self._recent_box: QWidget | None = None
        self._recent_slot = QVBoxLayout()
        self._recent_slot.setContentsMargins(0, 0, 0, 0)
        self._lay.addLayout(self._recent_slot)
        self._lay.addStretch(1)
        self.refresh()

    def _build_header(self):
        head = QHBoxLayout()
        head.setSpacing(14)
        try:
            from ..paths import logo_path
            pm = QPixmap(str(logo_path()))
            if not pm.isNull():
                icon = QLabel()
                icon.setPixmap(pm.scaledToHeight(52, Qt.SmoothTransformation))
                head.addWidget(icon, 0, Qt.AlignVCenter)
        except Exception:
            pass
        titles = QVBoxLayout()
        titles.setSpacing(2)
        t = QLabel("Phloemetry")
        t.setStyleSheet(f"color:{TEXT};font-size:30px;font-weight:700;")
        s = QLabel("Sieve tube and sieve plate measurement from SEM micrographs")
        s.setStyleSheet(f"color:{MUTED};font-size:13px;")
        titles.addWidget(t)
        titles.addWidget(s)
        head.addLayout(titles, 1)
        self._lay.addLayout(head)

    def _build_actions(self):
        lbl = QLabel("Start")
        lbl.setStyleSheet(
            f"color:{MUTED};font-size:11px;font-weight:600;letter-spacing:1px;margin-top:8px;")
        self._lay.addWidget(lbl)

        grid = QGridLayout()
        grid.setSpacing(12)
        # Analysing comes first: it is what most visits start with. The two
        # project entries sit in the row below.
        specs = [
            ("Analyze a single image", "Open one micrograph for a quick look or a careful "
             "one-off measurement.", "image", self.open_image),
            ("Analyze images into a project", "Add images or folders to a project and "
             "batch-analyze them, then review one by one.", "batch", self.analyze_folder),
            ("Start a new project", "Name it, choose where it lives, then pick the images "
             "or folders to analyze together.", "sparkle", self.new_project),
            ("Open an existing project", "Pick up where you left off and continue reviewing.",
             "folder", self.open_project),
        ]
        for i, (title, sub, glyph, sig) in enumerate(specs):
            card = _action_card(title, sub, glyph)
            card.clicked.connect(sig.emit)
            grid.addWidget(card, i // 2, i % 2)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)
        self._lay.addLayout(grid)

    def refresh(self):
        """Rebuild the recent-projects strip from the registry."""
        box = QWidget()
        box.setStyleSheet("background:transparent;")
        lay = QVBoxLayout(box)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(10)

        infos = _project_infos(limit=4)
        head = QHBoxLayout()
        lbl = QLabel("Recent projects")
        lbl.setStyleSheet(
            f"color:{MUTED};font-size:11px;font-weight:600;letter-spacing:1px;margin-top:10px;")
        head.addWidget(lbl, 1)
        if infos:
            more = QPushButton("See all projects")
            more.setCursor(Qt.PointingHandCursor)
            more.setStyleSheet(
                f"QPushButton{{color:{ACCENT};background:transparent;border:none;"
                "font-size:12px;font-weight:600;}")
            more.clicked.connect(self.show_all_projects.emit)
            head.addWidget(more, 0, Qt.AlignRight)
        lay.addLayout(head)

        if not infos:
            empty = QLabel("No projects yet — start one above.")
            empty.setStyleSheet(f"color:{MUTED};font-size:12px;")
            lay.addWidget(empty)
        else:
            grid = QGridLayout()
            grid.setSpacing(12)
            self._reset_tiles()
            for i, info in enumerate(infos):
                tile = ProjectTile(info)
                self._wire_tile(tile, self.project_action.emit)
                grid.addWidget(tile, i // 2, i % 2)
            grid.setColumnStretch(0, 1)
            grid.setColumnStretch(1, 1)
            lay.addLayout(grid)

        _swap_into(self._recent_slot, self._recent_box, box)
        self._recent_box = box


def _swap_into(slot: QVBoxLayout, old: QWidget | None, new: QWidget) -> None:
    """Replace ``old`` with ``new`` in ``slot``, detaching ``old`` immediately.

    ``setParent(None)`` (rather than ``deleteLater`` alone) matters: deferred
    deletion leaves the old widget parented and unmanaged until the event loop
    runs, so it keeps painting at its last geometry over the rebuilt page.
    """
    if old is not None:
        slot.removeWidget(old)
        old.setParent(None)
        old.deleteLater()
    slot.addWidget(new)


class ProjectsView(QWidget, _TileHost):
    """Every known project as a tile, with progress and quick actions."""

    new_project = Signal()
    open_project = Signal()
    project_action = Signal(str, str)      # (action, project path)
    back = Signal()

    COLUMNS = 3

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("ProjectsView")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setStyleSheet(f"QWidget#ProjectsView{{background:{BG};}}")
        self._active_path: str | None = None
        self._reset_tiles()

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        bar = QHBoxLayout()
        bar.setContentsMargins(40, 26, 40, 8)
        bar.setSpacing(10)
        title = QLabel("Projects")
        title.setStyleSheet(f"color:{TEXT};font-size:24px;font-weight:700;")
        bar.addWidget(title, 1)
        for text, sig, primary in (("New project", self.new_project, True),
                                   ("Open folder…", self.open_project, False),
                                   ("Close", self.back, False)):
            b = QPushButton(text)
            b.setCursor(Qt.PointingHandCursor)
            b.setStyleSheet(
                f"QPushButton{{background:{ACCENT if primary else CARD};color:"
                f"{'white' if primary else TEXT};border:1px solid "
                f"{ACCENT if primary else LINE};border-radius:7px;padding:7px 14px;"
                "font-weight:600;font-size:12px;}"
                f"QPushButton:hover{{border-color:{ACCENT};}}")
            b.clicked.connect(sig.emit)
            bar.addWidget(b, 0)
        outer.addLayout(bar)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setStyleSheet("background:transparent;")
        scroll.viewport().setStyleSheet("background:transparent;")
        outer.addWidget(scroll, 1)

        self._body = QWidget()
        self._body.setStyleSheet("background:transparent;")
        scroll.setWidget(self._body)
        self._slot = QVBoxLayout(self._body)
        self._slot.setContentsMargins(40, 8, 40, 40)
        self._slot.setSpacing(12)
        self._tiles_box: QWidget | None = None

    def set_active(self, path: str | None):
        self._active_path = str(Path(path).resolve()) if path else None

    def refresh(self):
        box = QWidget()
        box.setStyleSheet("background:transparent;")
        lay = QVBoxLayout(box)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(12)

        infos = _project_infos()
        if not infos:
            empty = QLabel("No projects yet.\n\nUse “New project” to create one, or "
                           "“Open folder…” to adopt an existing folder of results.")
            empty.setStyleSheet(f"color:{MUTED};font-size:13px;")
            empty.setAlignment(Qt.AlignCenter)
            empty.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
            lay.addWidget(empty)
        else:
            grid = QGridLayout()
            grid.setSpacing(12)
            self._reset_tiles()
            for i, info in enumerate(infos):
                active = (self._active_path is not None
                          and str(Path(info["path"]).resolve()) == self._active_path)
                tile = ProjectTile(info, active=active)
                self._wire_tile(tile, self.project_action.emit)
                grid.addWidget(tile, i // self.COLUMNS, i % self.COLUMNS)
            for c in range(self.COLUMNS):
                grid.setColumnStretch(c, 1)
            lay.addLayout(grid)
            lay.addStretch(1)

        _swap_into(self._slot, self._tiles_box, box)
        self._tiles_box = box
