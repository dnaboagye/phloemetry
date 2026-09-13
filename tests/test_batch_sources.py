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


def test_calibration_prompt_offers_only_manual_routes(qapp):
    from phloemetry.ui.sources import CalibrationPromptDialog
    dlg = CalibrationPromptDialog(first_name="x.tif", count=3, default_um_per_px=0.04)
    # There is no metadata, so no metadata option exists to pick.
    texts = [w.text() for w in (dlg._r_manual, dlg._r_bar, dlg._r_skip)]
    assert not any("metadata" in t.lower() for t in texts)
    d = dlg.decision()
    assert d["mode"] == "manual" and d["um_per_px"] == pytest.approx(0.04)
    assert d["apply_all"] is True
    dlg._r_bar.setChecked(True)
    dlg._apply_all.setChecked(False)
    d = dlg.decision()
    assert d["mode"] == "scalebar" and d["apply_all"] is False
    dlg._r_skip.setChecked(True)
    assert dlg.decision()["mode"] == "skip"


def test_calibration_prompt_hides_apply_all_for_a_single_image(qapp):
    from phloemetry.ui.sources import CalibrationPromptDialog
    dlg = CalibrationPromptDialog(first_name="only.tif", count=1)
    assert dlg._apply_all.isHidden()
    assert dlg.decision()["apply_all"] is True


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
