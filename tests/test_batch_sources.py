"""Project image sources, the calibration probe, and cancellable batches."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
import tifffile

from phloemetry.core.imageio import probe_calibration
from phloemetry.core.project import Project, resolve_source_images


# --------------------------------------------------------------------------- #
# header-only calibration probe
# --------------------------------------------------------------------------- #
def test_probe_reads_imagej_pixel_size_without_loading_pixels(tmp_path):
    arr = np.zeros((32, 48), dtype=np.uint8)
    f = tmp_path / "ij.tif"
    # ImageJ stores pixels-per-unit; 20 px/um is 0.05 um/px.
    tifffile.imwrite(f, arr, imagej=True, resolution=(20.0, 20.0), metadata={"unit": "um"})
    cal = probe_calibration(f)
    assert cal is not None
    assert cal.um_per_px_x == pytest.approx(0.05)


def test_probe_returns_none_for_a_tiff_with_no_metadata(tmp_path):
    f = tmp_path / "bare.tif"
    tifffile.imwrite(f, np.zeros((16, 16), dtype=np.uint8))
    assert probe_calibration(f) is None


def test_probe_returns_none_for_formats_without_metadata(tmp_path):
    f = tmp_path / "x.png"
    f.write_bytes(b"not really a png")
    assert probe_calibration(f) is None


def test_probe_is_safe_on_an_unreadable_file(tmp_path):
    f = tmp_path / "broken.tif"
    f.write_bytes(b"\x00\x01garbage")
    assert probe_calibration(f) is None


# --------------------------------------------------------------------------- #
# sources
# --------------------------------------------------------------------------- #
def _touch(p):
    p.write_bytes(b"x")
    return p


def test_resolve_expands_folders_top_level_only(tmp_path):
    a = _touch(tmp_path / "a.tif")
    b = _touch(tmp_path / "b.png")
    _touch(tmp_path / "notes.txt")
    sub = tmp_path / "results"
    sub.mkdir()
    _touch(sub / "overlay.png")          # must not be picked up
    got = resolve_source_images([{"kind": "folder", "path": str(tmp_path)}])
    assert got == [a, b]


def test_resolve_dedups_a_file_also_inside_a_chosen_folder(tmp_path):
    a = _touch(tmp_path / "a.tif")
    got = resolve_source_images([
        {"kind": "file", "path": str(a)},
        {"kind": "folder", "path": str(tmp_path)},
    ])
    assert got == [a]


def test_resolve_ignores_missing_and_unsupported(tmp_path):
    got = resolve_source_images([
        {"kind": "file", "path": str(tmp_path / "gone.tif")},
        {"kind": "file", "path": str(_touch(tmp_path / "doc.pdf"))},
        {"kind": "folder", "path": str(tmp_path / "nowhere")},
    ])
    assert got == []


def test_project_records_sources_and_dedups(tmp_path):
    proj = Project.create(tmp_path / "P", "P")
    assert proj.sources() == []
    n = proj.add_sources([{"kind": "folder", "path": str(tmp_path)},
                          {"kind": "file", "path": str(tmp_path / "a.tif")}])
    assert n == 2
    # Same folder again, via a non-normalised path: not added twice.
    n = proj.add_sources([{"kind": "folder", "path": str(tmp_path / "." )}])
    assert n == 0
    assert len(proj.sources()) == 2
    # Survives reopen: it lives in project.json, not memory.
    assert len(Project.open(tmp_path / "P").sources()) == 2


def test_project_has_result_tracks_the_annotation_file(tmp_path):
    proj = Project.create(tmp_path / "P")
    assert not proj.has_result("img_007.tif")
    proj.annotation_path("img_007").parent.mkdir(parents=True, exist_ok=True)
    proj.annotation_path("img_007").write_text("{}")
    assert proj.has_result(tmp_path / "anywhere" / "img_007.tif")


# --------------------------------------------------------------------------- #
# cancellation
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def qapp():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def test_worker_stops_at_the_next_checkpoint_and_keeps_its_tally(qapp):
    from phloemetry.ui.worker import AnalysisWorker
    tally = {"n": 0, "n_files": 50}
    seen = {"ok": None, "cancelled": None, "failed": None}

    def job(emit):
        for i in range(50):
            emit(i * 2, f"{i}")
            tally["n"] += 1
        return "done"

    w = AnalysisWorker(job, partial=tally)
    w.finished_ok.connect(lambda r: seen.__setitem__("ok", r))
    w.cancelled.connect(lambda p: seen.__setitem__("cancelled", p))
    w.failed.connect(lambda m: seen.__setitem__("failed", m))
    w.cancel()                         # before start: stops at the first emit
    w.start()
    assert w.wait(5000)
    qapp.processEvents()               # cross-thread signals are queued to the GUI thread
    assert seen["ok"] is None and seen["failed"] is None
    assert seen["cancelled"] is tally
    assert tally["n"] == 0


def test_worker_without_cancel_completes(qapp):
    from phloemetry.ui.worker import AnalysisWorker
    got = {}

    def job(emit):
        emit(50, "half")
        return 42

    w = AnalysisWorker(job)
    w.finished_ok.connect(lambda r: got.__setitem__("r", r))
    w.start()
    assert w.wait(5000)
    qapp.processEvents()
    assert got["r"] == 42


def test_ribbon_cancel_button_asks_once_and_says_so(qapp):
    from PySide6.QtWidgets import QWidget
    from phloemetry.ui.ribbon import ProgressRibbon
    host = QWidget()
    host.resize(800, 600)
    rib = ProgressRibbon(host)
    fired = []
    rib.cancel_requested.connect(lambda: fired.append(1))
    rib.start("Analyzing 36 image(s)")
    assert rib._cancel.isVisible() or rib._cancel.isVisibleTo(host)
    rib._cancel.click()
    assert fired == [1]
    assert not rib._cancel.isEnabled()
    assert "Cancelling" in rib._cancel.text()
    rib._cancel.click()                # disabled: no second request
    assert fired == [1]


def test_ribbon_can_hide_cancel(qapp):
    from PySide6.QtWidgets import QWidget
    from phloemetry.ui.ribbon import ProgressRibbon
    host = QWidget()                   # keep the parent alive for the ribbon's lifetime
    rib = ProgressRibbon(host)
    rib.start("Exporting", cancellable=False)
    assert rib._cancel.isHidden()


# --------------------------------------------------------------------------- #
# dialogs, driven without native file pickers
# --------------------------------------------------------------------------- #
def test_source_picker_counts_what_will_actually_run(qapp, tmp_path):
    from PySide6.QtWidgets import QDialogButtonBox
    from phloemetry.ui.sources import SourcePickerDialog
    a = _touch(tmp_path / "a.tif")
    _touch(tmp_path / "b.tif")
    dlg = SourcePickerDialog(ok_label="Analyze {n} image(s)")
    ok = dlg._buttons.button(QDialogButtonBox.Ok)
    assert not ok.isEnabled()
    dlg.add_paths([a], "file")
    dlg.add_paths([tmp_path], "folder")
    assert len(dlg.images()) == 2                # a.tif once, not twice
    assert len(dlg.sources()) == 2
    assert "2 image(s)" in dlg._count.text()
    assert ok.text() == "Analyze 2 image(s)"


def test_source_picker_empty_project_label(qapp):
    from PySide6.QtWidgets import QDialogButtonBox
    from phloemetry.ui.sources import SourcePickerDialog
    dlg = SourcePickerDialog(ok_label="Create and analyze {n}", allow_empty=True,
                             empty_label="Create project without images")
    ok = dlg._buttons.button(QDialogButtonBox.Ok)
    assert ok.isEnabled() and ok.text() == "Create project without images"


def _prompt(names, **kw):
    """The calibration dialog over made-up images of 400 x 300 px."""
    import numpy as np
    from phloemetry.ui.sources import CalibrationPromptDialog
    shown = []

    def preview(path):
        shown.append(path.name)
        if path.name.startswith("broken"):
            raise OSError("unreadable")
        return np.full((300, 400), 90, np.uint8)

    dlg = CalibrationPromptDialog(files=names, preview=preview, **kw)
    return dlg, shown


def test_calibration_prompt_shows_the_image_before_asking_for_its_bar(qapp):
    dlg, shown = _prompt(["a.jpeg", "b.jpeg"], default_length=10.0)
    # The first image is on screen as soon as the dialog exists.
    assert shown == ["a.jpeg"] and dlg.view.has_image()
    assert "a.jpeg" in dlg._title.text() and "1 of 2" in dlg._title.text()
    # There is no metadata, so no metadata option exists to pick.
    texts = [w.text() for w in (dlg._r_manual, dlg._r_bar, dlg._r_skip)]
    assert not any("metadata" in t.lower() for t in texts)
    # Drawing the bar is the route offered first, and it needs a bar.
    assert dlg._r_bar.isChecked() and not dlg._ok.isEnabled()
    assert dlg._ok.text() == "Next image"


def test_each_image_gets_its_own_bar_and_stated_length(qapp):
    dlg, shown = _prompt(["a.jpeg", "b.jpeg"], default_length=10.0)
    dlg.view.set_bar((50, 280), (250, 280))              # 200 px
    dlg._length.setValue(30.0)
    assert "0.15 µm per pixel" in dlg._readout.text()
    assert dlg._ok.isEnabled()
    dlg.next()
    # The second image is shown with no bar; the stated length carries over
    # until it is changed.
    assert shown == ["a.jpeg", "b.jpeg"] and dlg.view.bar() is None
    assert dlg._length.value() == 30.0 and not dlg._ok.isEnabled()
    assert dlg._ok.text() == "Start the analysis" and dlg._apply_rest.isHidden()
    dlg.view.set_bar((100, 290), (300, 290))
    dlg._length.setValue(10.0)
    dlg.next()
    assert dlg.result() == dlg.DialogCode.Accepted
    cals = dlg.calibrations()
    assert cals["a.jpeg"].um_per_px_x == pytest.approx(0.15)
    assert cals["b.jpeg"].um_per_px_x == pytest.approx(0.05)
    assert cals["a.jpeg"].source.value == "manual_scalebar"
    assert dlg.skipped() == set() and dlg.last_scalebar() == (10.0, "um")


def test_going_back_keeps_what_was_drawn(qapp):
    dlg, _ = _prompt(["a.jpeg", "b.jpeg"])
    dlg.view.set_bar((50, 280), (250, 280))
    dlg.next()
    dlg._r_skip.setChecked(True)
    dlg.back()
    assert dlg.view.bar() == ((50.0, 280.0), (250.0, 280.0)) and dlg._r_bar.isChecked()
    dlg.next()
    assert dlg._r_skip.isChecked()                       # the second image's answer too


def test_one_answer_can_cover_the_images_that_follow(qapp):
    dlg, shown = _prompt(["a.jpeg", "b.jpeg", "c.jpeg"])
    assert not dlg._apply_rest.isChecked()               # each image is shown unless asked
    assert "2 images" in dlg._apply_rest.text()
    dlg.view.set_bar((0, 10), (100, 10))                 # 10 µm over 100 px
    dlg._apply_rest.setChecked(True)
    assert dlg._ok.text() == "Start the analysis"
    dlg.next()
    assert dlg.result() == dlg.DialogCode.Accepted and shown == ["a.jpeg"]
    cals = dlg.calibrations()
    assert {k: round(v.um_per_px_x, 6) for k, v in cals.items()} == {
        "a.jpeg": 0.1, "b.jpeg": 0.1, "c.jpeg": 0.1}


def test_pixel_size_can_be_typed_and_images_left_out(qapp):
    dlg, _ = _prompt(["a.jpeg", "b.jpeg", "c.jpeg"], default_um_per_px=0.04)
    dlg._r_manual.setChecked(True)
    assert dlg._um.value() == pytest.approx(0.04) and dlg._ok.isEnabled()
    dlg.next()
    dlg._r_skip.setChecked(True)
    dlg._apply_rest.setChecked(True)                     # leave the rest out as well
    dlg.next()
    cals = dlg.calibrations()
    assert list(cals) == ["a.jpeg"] and cals["a.jpeg"].um_per_px_x == pytest.approx(0.04)
    assert cals["a.jpeg"].source.value == "manual_entry"
    assert dlg.skipped() == {"b.jpeg", "c.jpeg"}


def test_an_image_that_cannot_be_shown_still_gets_an_answer(qapp):
    dlg, _ = _prompt(["broken.tif"])
    assert not dlg.view.has_image() and not dlg._r_bar.isEnabled()
    assert dlg._r_manual.isChecked() and dlg._ok.isEnabled()
    assert dlg._apply_rest.isHidden() and dlg._ok.text() == "Start the analysis"


def test_scale_bar_view_draws_one_bar_with_the_mouse(qapp):
    import numpy as np
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest
    from phloemetry.ui.sources import ScaleBarView
    view = ScaleBarView()
    view.resize(800, 600)
    view.set_image(np.full((300, 400), 90, np.uint8))
    seen = []
    view.bar_changed.connect(lambda: seen.append(view.bar_length_px()))
    a, b = view.mapFromScene(100, 250), view.mapFromScene(300, 250)
    QTest.mousePress(view.viewport(), Qt.LeftButton, Qt.NoModifier, a)
    QTest.mouseMove(view.viewport(), b)
    QTest.mouseRelease(view.viewport(), Qt.LeftButton, Qt.NoModifier, b)
    assert len(seen) == 1 and seen[0] == pytest.approx(200, abs=3)
    # A click without a drag is not a bar, and does not wipe the one drawn.
    QTest.mouseClick(view.viewport(), Qt.LeftButton, Qt.NoModifier, QPoint(20, 20))
    assert len(seen) == 1 and view.bar_length_px() == pytest.approx(200, abs=3)
    # Shift keeps the line level.
    c = view.mapFromScene(300, 200)
    QTest.mousePress(view.viewport(), Qt.LeftButton, Qt.ShiftModifier, a)
    QTest.mouseRelease(view.viewport(), Qt.LeftButton, Qt.ShiftModifier, c)
    (x1, y1), (x2, y2) = view.bar()
    assert y1 == y2 and abs(x2 - x1) == pytest.approx(200, abs=3)


def test_batch_shows_uncalibrated_images_before_it_starts(qapp, tmp_path, monkeypatch):
    """The main window hands the images without metadata to the preview dialog."""
    import numpy as np
    from PIL import Image
    from phloemetry.ui import main_window as mw
    files = []
    for name in ("one.jpeg", "two.jpeg"):
        Image.fromarray(np.full((120, 160), 90, np.uint8)).save(tmp_path / name)
        files.append(tmp_path / name)
    made = {}

    class Driven(mw.CalibrationPromptDialog):
        def exec(self):
            made["titles"] = [self._title.text()]
            made["shown"] = self.view.has_image()
            self.view.set_bar((10, 100), (110, 100))
            self._length.setValue(30.0)
            self.next()
            made["titles"].append(self._title.text())
            self._r_skip.setChecked(True)
            self.next()
            return self.result()

    monkeypatch.setattr(mw, "CalibrationPromptDialog", Driven)
    win = mw.MainWindow()
    got = {}
    win._resolve_batch_calibrations(files, lambda cals, run: got.update(cals=cals, run=run))
    assert made["shown"] and "one.jpeg" in made["titles"][0] and "two.jpeg" in made["titles"][1]
    assert got["run"] == [files[0]]
    assert got["cals"][str(files[0])].um_per_px_x == pytest.approx(0.3)
    assert win.cal_panel.scalebar_length() == 30.0
    win.close()


def test_cancel_is_not_swallowed_by_a_per_image_except(qapp):
    """A job that catches Exception around each image must still stop."""
    from phloemetry.ui.worker import AnalysisWorker
    tally = {"n": 0, "n_files": 20, "failures": []}
    seen = {}

    def job(emit):
        for i in range(20):
            try:
                emit(i * 5, f"{i}")          # emit *inside* the try
                tally["n"] += 1
            except Exception as e:           # the batch's per-image guard
                tally["failures"].append(str(e))
        return dict(tally)

    w = AnalysisWorker(job, partial=tally)
    w.finished_ok.connect(lambda r: seen.__setitem__("ok", r))
    w.cancelled.connect(lambda p: seen.__setitem__("cancelled", p))
    w.cancel()
    w.start()
    assert w.wait(5000)
    qapp.processEvents()
    assert "ok" not in seen
    assert seen["cancelled"] is tally
    assert tally["failures"] == []           # not logged as 20 failures
