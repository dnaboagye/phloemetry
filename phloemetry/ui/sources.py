"""Dialogs for choosing what a batch analyzes and how it is calibrated.

Two things a folder-only picker could not do, both raised by real use:

* A project's images are rarely one flat folder. They arrive as a few files
  here, two folders there, and more later. :class:`SourcePickerDialog` queues
  files and folders together in one place and shows how many images that
  resolves to before anything runs.
* Micrographs from some instruments carry no pixel-size metadata. A batch used
  to fail those silently, leaving 8 of 36 images analyzed. Now the batch finds
  out up front and :class:`CalibrationPromptDialog` asks once, with the option
  to apply one answer to every affected image. The metadata route is not offered
  here, because the dialog only appears when there is no metadata to use.
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QRadioButton,
    QVBoxLayout,
    QWidget,
)

from ..core.imageio import SUPPORTED_SUFFIXES
from ..core.project import resolve_source_images
from ..core.units import SUPPORTED_UNITS

_IMAGE_FILTER = "Micrographs (" + " ".join(f"*{s}" for s in sorted(SUPPORTED_SUFFIXES)) + ")"


class SourcePickerDialog(QDialog):
    """Queue images and folders to analyze, from one place.

    Folders contribute their top-level images only (see
    :func:`~phloemetry.core.project.resolve_source_images`), so the count shown
    is exactly what will run.
    """

    def __init__(self, parent=None, *, title: str = "Choose images",
                 ok_label: str = "Analyze {n} image(s)", initial: list[dict] | None = None,
                 allow_empty: bool = False, empty_label: str | None = None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setModal(True)
        self.resize(560, 380)
        self._ok_label = ok_label
        self._allow_empty = allow_empty
        self._empty_label = empty_label

        lay = QVBoxLayout(self)
        hint = QLabel("Add individual images, whole folders, or both. A folder adds the "
                      "images directly inside it; add a subfolder separately if you want "
                      "its images too.")
        hint.setWordWrap(True)
        hint.setStyleSheet("color:#8A94A6;")
        lay.addWidget(hint)

        self._list = QListWidget()
        self._list.setSelectionMode(QListWidget.ExtendedSelection)
        lay.addWidget(self._list, 1)

        btns = QHBoxLayout()
        self._add_files = QPushButton("Add images…")
        self._add_files.clicked.connect(self._pick_files)
        self._add_folder = QPushButton("Add folder…")
        self._add_folder.clicked.connect(self._pick_folder)
        self._remove = QPushButton("Remove selected")
        self._remove.clicked.connect(self._remove_selected)
        for b in (self._add_files, self._add_folder, self._remove):
            btns.addWidget(b)
        btns.addStretch(1)
        lay.addLayout(btns)

        self._count = QLabel()
        self._count.setStyleSheet("font-weight:600;")
        lay.addWidget(self._count)

        self._buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self._buttons.accepted.connect(self.accept)
        self._buttons.rejected.connect(self.reject)
        lay.addWidget(self._buttons)

        self._entries: list[dict] = []
        for e in initial or []:
            self._append(e["kind"], e["path"])
        self._refresh()

    # ---- model ---- #
    def _append(self, kind: str, path: str) -> None:
        key = (kind, str(Path(path).resolve()))
        if any((e["kind"], str(Path(e["path"]).resolve())) == key for e in self._entries):
            return
        self._entries.append({"kind": kind, "path": str(Path(path))})
        glyph = "📁" if kind == "folder" else "🖼"
        item = QListWidgetItem(f"{glyph}  {path}")
        item.setData(Qt.UserRole, len(self._entries) - 1)
        self._list.addItem(item)

    def add_paths(self, paths, kind: str) -> None:
        """Programmatic add, so the picker can be driven without native dialogs."""
        for p in paths:
            self._append(kind, str(p))
        self._refresh()

    def sources(self) -> list[dict]:
        return [dict(e) for e in self._entries]

    def images(self) -> list[Path]:
        return resolve_source_images(self._entries)

    # ---- actions ---- #
    def _pick_files(self):
        files, _ = QFileDialog.getOpenFileNames(self, "Add images", "", _IMAGE_FILTER)
        if files:
            self.add_paths(files, "file")

    def _pick_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Add a folder of images")
        if folder:
            self.add_paths([folder], "folder")

    def _remove_selected(self):
        rows = sorted({self._list.row(i) for i in self._list.selectedItems()}, reverse=True)
        for r in rows:
            self._list.takeItem(r)
            del self._entries[r]
        self._refresh()

    def _refresh(self):
        n = len(self.images())
        n_src = len(self._entries)
        self._count.setText(
            f"{n} image(s) from {n_src} source(s)" if n_src else "Nothing added yet")
        ok = self._buttons.button(QDialogButtonBox.Ok)
        if n == 0 and self._allow_empty and self._empty_label:
            ok.setText(self._empty_label)
        else:
            ok.setText(self._ok_label.format(n=n))
        ok.setEnabled(n > 0 or self._allow_empty)


class CalibrationPromptDialog(QDialog):
    """Ask how to calibrate images that carry no pixel-size metadata.

    Returns its answer through :meth:`decision`. Rejecting the dialog cancels
    the whole batch, which is a real choice and is labelled as one.
    """

    def __init__(self, parent=None, *, first_name: str, count: int,
                 default_um_per_px: float | None = None,
                 default_length: float = 10.0, default_unit: str = "um"):
        super().__init__(parent)
        self.setWindowTitle("Images without calibration")
        self.setModal(True)
        # Width fixed for the prose; the height is whatever the rows need, so
        # nothing can overlap when the stylesheet resizes the controls.
        self.setMinimumWidth(520)
        lay = QVBoxLayout(self)

        others = f" and {count - 1} more" if count > 1 else ""
        head = QLabel(f"<b>{first_name}</b>{others} carr{'y' if count > 1 else 'ies'} no "
                      "pixel-size metadata, so the app cannot tell how large a pixel is."
                      "<br><br>How should these be calibrated?")
        head.setWordWrap(True)
        lay.addWidget(head)

        # Manual µm/px.
        self._r_manual = QRadioButton("Enter the pixel size")
        lay.addWidget(self._r_manual)
        mform = QFormLayout()
        mform.setContentsMargins(24, 0, 0, 6)
        self._um = QDoubleSpinBox()
        self._um.setRange(1e-6, 1e4)
        self._um.setDecimals(6)
        self._um.setSuffix(" µm / px")
        self._um.setValue(default_um_per_px if default_um_per_px else 0.05)
        mform.addRow(self._um)
        lay.addLayout(mform)

        # Scale bar.
        self._r_bar = QRadioButton("Draw the scale bar on each image")
        lay.addWidget(self._r_bar)
        bform = QFormLayout()
        bform.setContentsMargins(24, 0, 0, 6)
        self._length = QDoubleSpinBox()
        self._length.setRange(1e-6, 1e9)
        self._length.setDecimals(3)
        self._length.setValue(default_length)
        self._unit = QComboBox()
        self._unit.addItems(list(SUPPORTED_UNITS))
        self._unit.setMinimumWidth(84)      # room for the unit and its arrow
        if default_unit in SUPPORTED_UNITS:
            self._unit.setCurrentText(default_unit)
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)      # a form field, not a panel
        row.addWidget(self._length, 1)
        row.addWidget(self._unit, 0)
        holder = QWidget()
        holder.setLayout(row)
        bform.addRow("Stated bar length", holder)
        bar_note = QLabel("The image opens on the canvas; draw along the bar and the batch "
                          "continues.")
        bar_note.setWordWrap(True)
        bar_note.setStyleSheet("color:#8A94A6;")
        bform.addRow(bar_note)
        lay.addLayout(bform)

        # Skip.
        self._r_skip = QRadioButton(f"Skip {'these images' if count > 1 else 'this image'} "
                                    "and analyze the rest")
        lay.addWidget(self._r_skip)

        self._apply_all = QCheckBox(
            f"Apply the same calibration to all {count} images without metadata")
        self._apply_all.setChecked(True)
        self._apply_all.setVisible(count > 1)
        lay.addWidget(self._apply_all)

        self._r_manual.setChecked(True)
        for r in (self._r_manual, self._r_bar, self._r_skip):
            r.toggled.connect(self._sync)
        self._sync()

        buttons = QDialogButtonBox()
        self._ok = buttons.addButton("Continue", QDialogButtonBox.AcceptRole)
        cancel = buttons.addButton("Cancel the analysis", QDialogButtonBox.RejectRole)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        self._ok.setDefault(True)
        lay.addWidget(buttons)

    def _sync(self):
        self._um.setEnabled(self._r_manual.isChecked())
        for w in (self._length, self._unit):
            w.setEnabled(self._r_bar.isChecked())
        self._apply_all.setEnabled(not self._r_skip.isChecked())

    def decision(self) -> dict:
        mode = "manual" if self._r_manual.isChecked() else (
            "scalebar" if self._r_bar.isChecked() else "skip")
        return {
            "mode": mode,
            "um_per_px": float(self._um.value()),
            "length": float(self._length.value()),
            "unit": self._unit.currentText(),
            # Hidden (single image) means "all" trivially. isHidden, not
            # isVisible: a dialog driven without being shown is not visible yet.
            "apply_all": bool(self._apply_all.isChecked()) or self._apply_all.isHidden(),
        }
