"""The two plate corrections (cut-through, angle) and the figures reported with them.

Neither correction needs the conductivity inputs, and where one is
applied the reported results describe the corrected plate.
"""
import math
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

from phloemetry.core import corrected as C
from phloemetry.core import export, pipeline, stats as stats_ops, tilt as tilt_ops
from phloemetry.core.reconstruct import _poly_area, occlude_polygon, pores_inside
from phloemetry.core.schema import (
    AnalysisParams, Calibration, CalibrationSource, ConductivityParams, ImageAnalysisResult,
    PlateMeasurement, PlateReconstructionRecord, PlateTiltRecord, TubeMeasurement)
from tests.test_reconstruct import PLATE, PORES, SHAPE, TUBE, UM_PER_PX

CAL = Calibration(um_per_px_x=UM_PER_PX, um_per_px_y=UM_PER_PX,
                  source=CalibrationSource.MANUAL_ENTRY)


class _Tilted:
    """A tilt estimate of 60 degrees: every area doubles."""
    ok = True; cos_theta = 0.5; theta_deg = 60.0; axis_deg = 0.0; outline_ratio = 2.0
    angle_disagreement_deg = 1.0; orientation_signal = 0.9; bore_offset_ratio = 0.0
    severe_bore_occlusion = False; notes = []; area_factor = 2.0


def _result(*, cut=0.0, **cp) -> ImageAnalysisResult:
    """A round plate in a round tube, optionally cut through, with its pores."""
    poly = occlude_polygon(PLATE, cut, 0.0) if cut else PLATE
    pores = [p.model_copy(update={"plate_id": 1}) for p in pores_inside(PORES, poly)]
    area = _poly_area(poly) * UM_PER_PX ** 2
    tube_area = _poly_area(TUBE) * UM_PER_PX ** 2
    plate = PlateMeasurement(id=1, area_um2=area, perimeter_um=1.0, centroid_px=(200.0, 200.0),
                             polygon=poly, tube_id=1, pore_ids=[p.id for p in pores],
                             stats=stats_ops.compute_pore_stats(pores))
    tube = TubeMeasurement(id=1, area_um2=tube_area, perimeter_um=1.0,
                           equivalent_diameter_um=2 * C.radius_of(tube_area),
                           centroid_px=(200.0, 200.0), polygon=TUBE)
    r = ImageAnalysisResult(
        image_path="synthetic.tif", image_width=SHAPE[1], image_height=SHAPE[0],
        calibration=CAL, params=AnalysisParams(conductivity=ConductivityParams(**cp)),
        tubes=[tube], plates=[plate], pores=pores,
        image_stats=stats_ops.compute_pore_stats(pores))
    _recompute(r)
    return r


def _recompute(r: ImageAnalysisResult) -> None:
    """What the main window does when a setting is toggled on an analysed image."""
    for pl in r.plates:
        pp = [p for p in r.pores if p.plate_id == pl.id]
        pipeline.set_plate_conductivity(pl, pp, r.params)
        pl.reconstruction = pipeline.compute_plate_reconstruction(
            pl, r.tubes[0].polygon, pp, (r.image_height, r.image_width),
            r.calibration.um_per_px_x, r.params)
        pl.cover_estimate = pipeline.compute_plate_cover_estimate(
            pl, pp, (r.image_height, r.image_width), r.calibration.um_per_px_x, r.params)
        pl.tilt = pipeline.compute_plate_tilt(pl, pp, r.params)


# --------------------------------------------------------------------------- #
# independent of k
# --------------------------------------------------------------------------- #
def test_cut_through_runs_without_conductivity_inputs():
    r = _result(cut=0.20, reconstruct_partial=True)           # k off, l and lp 0
    rc = r.plates[0].reconstruction
    assert rc is not None and rc.ok
    assert rc.reconstructed_area_um2 > r.plates[0].area_um2
    assert rc.estimated_missing_pores > 0 and rc.estimated_missing_pore_area_um2 > 0
    assert rc.conductivity_k_um2 is None and rc.observed_weight is None    # no k invented
    assert r.plates[0].conductivity_k_um2 is None


def test_angle_correction_runs_without_conductivity_inputs(monkeypatch):
    monkeypatch.setattr(tilt_ops, "estimate_tilt", lambda *a, **k: _Tilted())
    r = _result(correct_tilt=True)
    tl = r.plates[0].tilt
    assert tl is not None and tl.ok and tl.area_factor == 2.0
    assert tl.corrected_plate_area_um2 == pytest.approx(2.0 * r.plates[0].area_um2)
    assert tl.conductivity_k_um2 is None
    assert any("no corrected k" in n for n in tl.notes)


def test_geometry_is_the_same_with_and_without_k(monkeypatch):
    monkeypatch.setattr(tilt_ops, "estimate_tilt", lambda *a, **k: _Tilted())
    off = C.view_figures(_result(cut=0.20, reconstruct_partial=True, correct_tilt=True))
    on = C.view_figures(_result(cut=0.20, reconstruct_partial=True, correct_tilt=True,
                                enabled=True, sieve_element_length_um=300.0,
                                plate_thickness_um=0.19))
    for name in ("plate_area_um2", "pore_count", "total_pore_area_um2", "porosity"):
        assert getattr(off, name) == pytest.approx(getattr(on, name))
    assert off.k_um2 is None and on.k_um2 is not None
    assert on.k_um2 != on.measured_k_um2                       # k follows the corrections too


def test_both_off_reports_the_measurements():
    r = _result(cut=0.20)
    fig = C.view_figures(r)
    assert fig.corrections == [] and fig.corrections_text == "none"
    assert fig.plate_area_um2 == r.plates[0].area_um2
    assert fig.pore_count == r.image_stats.count
    assert fig.total_pore_area_um2 == pytest.approx(r.image_stats.total_pore_area_um2)
    assert fig.stats == r.image_stats


# --------------------------------------------------------------------------- #
# what each correction does to the reported figures
# --------------------------------------------------------------------------- #
def test_cut_through_adds_the_missing_plate_and_pores():
    r = _result(cut=0.20, reconstruct_partial=True)
    pl, fig = r.plates[0], C.view_figures(r)
    rc = pl.reconstruction
    assert fig.corrections == [C.CUT_THROUGH]
    assert fig.plate_area_um2 == pytest.approx(rc.reconstructed_area_um2)
    assert fig.pore_count == pytest.approx(pl.stats.count + rc.estimated_missing_pores)
    assert fig.total_pore_area_um2 == pytest.approx(
        pl.stats.total_pore_area_um2 + rc.estimated_missing_pore_area_um2)
    # Equal pores on an even grid: the intact plate has the visible plate's porosity.
    assert fig.porosity == pytest.approx(fig.measured_porosity, rel=0.08)
    # ... and the estimate lands near the whole plate it was cut from.
    whole = _result()
    assert fig.plate_area_um2 == pytest.approx(whole.plates[0].area_um2, rel=0.15)
    assert fig.pore_count == pytest.approx(whole.image_stats.count, rel=0.15)
    # The measurements themselves are untouched.
    assert fig.measured_plate_area_um2 == pl.area_um2 < fig.plate_area_um2
    assert fig.stats.count == pl.stats.count


def test_angle_scales_areas_and_radii_and_leaves_porosity(monkeypatch):
    monkeypatch.setattr(tilt_ops, "estimate_tilt", lambda *a, **k: _Tilted())
    r = _result(correct_tilt=True)
    pl, fig, s = r.plates[0], C.view_figures(r), r.image_stats
    assert fig.corrections == [C.ANGLE]
    assert fig.plate_area_um2 == pytest.approx(2.0 * pl.area_um2)
    assert fig.total_pore_area_um2 == pytest.approx(2.0 * s.total_pore_area_um2)
    assert fig.porosity == pytest.approx(pl.porosity)          # a ratio of two areas
    assert fig.pore_count == s.count
    assert fig.stats.mean_area_um2 == pytest.approx(2.0 * s.mean_area_um2)
    assert fig.stats.max_area_um2 == pytest.approx(2.0 * s.max_area_um2)
    assert fig.plate_radius_um == pytest.approx(math.sqrt(2.0) * C.radius_of(pl.area_um2))
    assert fig.mean_pore_radius_um == pytest.approx(
        math.sqrt(2.0) * C.radius_of(r.pores[0].area_um2))
    assert C.pore_areas(r)[r.pores[0].id] == pytest.approx(2.0 * r.pores[0].area_um2)
    assert r.pores[0].area_um2 == PORES[0].area_um2            # stored area not changed


def test_both_corrections_stack(monkeypatch):
    monkeypatch.setattr(tilt_ops, "estimate_tilt", lambda *a, **k: _Tilted())
    r = _result(cut=0.20, reconstruct_partial=True, correct_tilt=True)
    pl, fig = r.plates[0], C.view_figures(r)
    rc = pl.reconstruction
    assert fig.corrections == [C.CUT_THROUGH, C.ANGLE]
    assert fig.corrections_text == "cut-through + angle"
    assert pl.tilt.basis == "reconstructed"
    assert fig.plate_area_um2 == pytest.approx(2.0 * rc.reconstructed_area_um2)
    assert fig.total_pore_area_um2 == pytest.approx(
        2.0 * (pl.stats.total_pore_area_um2 + rc.estimated_missing_pore_area_um2))
    assert fig.pore_count == pytest.approx(pl.stats.count + rc.estimated_missing_pores)


def test_a_refused_correction_changes_nothing():
    pl = PlateMeasurement(id=1, area_um2=50.0, perimeter_um=1.0, centroid_px=(0, 0),
                          reconstruction=PlateReconstructionRecord(ok=False, notes=["too little"]),
                          tilt=PlateTiltRecord(ok=False, notes=["square to the viewer"]))
    fig = C.plate_figures(pl)
    assert fig.corrections == [] and fig.plate_area_um2 == 50.0 and fig.area_factor == 1.0


def test_records_written_by_0_3_4_still_apply():
    # No area_factor and no missing pore area in the record: derived from what is there.
    pl = PlateMeasurement.model_validate({
        "id": 1, "area_um2": 80.0, "perimeter_um": 1.0, "centroid_px": [0, 0],
        "stats": {"count": 10, "mean_area_um2": 0.5, "total_pore_area_um2": 5.0},
        "reconstruction": {"ok": True, "reconstructed_area_um2": 100.0,
                           "estimated_missing_pores": 2.0},
        "tilt": {"ok": True, "cos_theta": 0.8, "theta_deg": 36.9}})
    fig = C.plate_figures(pl)
    assert fig.area_factor == pytest.approx(1.25)
    assert fig.plate_area_um2 == pytest.approx(125.0)
    assert fig.total_pore_area_um2 == pytest.approx((5.0 + 2.0 * 0.5) * 1.25)


# --------------------------------------------------------------------------- #
# exports
# --------------------------------------------------------------------------- #
def test_exports_carry_the_three_radii():
    r = _result()
    row = export._image_summary(r)
    assert row["Tube Radius (µm)"] == pytest.approx(C.radius_of(r.tubes[0].area_um2), abs=1e-4)
    assert row["Plate Radius (µm)"] == pytest.approx(C.radius_of(r.plates[0].area_um2), abs=1e-4)
    assert row["Mean Pore Radius (µm)"] == pytest.approx(C.radius_of(PORES[0].area_um2), abs=1e-4)
    for col in ("Tube Radius (µm)", "Plate Radius (µm)", "Mean Pore Radius (µm)"):
        assert col in export._IMG_COLS
    sheet = export.image_sheet_df(r)
    assert list(sheet.columns)[-3:] == ["Pore Label", "Pore Area (µm²)", "Pore Radius (µm)"]
    assert sheet["Pore Radius (µm)"].iloc[0] == pytest.approx(C.radius_of(PORES[0].area_um2), abs=1e-4)
    # The technical tables and the batch summary too.
    assert "equivalent_radius_um" in export.pores_dataframe(r).columns
    assert "equivalent_radius_um" in export.tubes_dataframe(r).columns
    assert {"plate_radius_um", "mean_pore_radius_um"} <= set(export.plates_dataframe(r).columns)
    assert {"tube_radius_um", "plate_radius_um", "mean_pore_radius_um"} <= set(export.summary_row(r))


def test_export_reports_the_corrected_plate_and_keeps_the_measured_one(monkeypatch):
    monkeypatch.setattr(tilt_ops, "estimate_tilt", lambda *a, **k: _Tilted())
    r = _result(cut=0.20, reconstruct_partial=True, correct_tilt=True)
    fig, pl = C.view_figures(r), r.plates[0]
    row = export._image_summary(r)
    assert row["Plate Corrections Applied"] == "cut-through + angle"
    assert row["Plate Area (µm²)"] == pytest.approx(fig.plate_area_um2, abs=1e-3)
    assert row["Measured Plate Area (µm²)"] == pytest.approx(pl.area_um2, abs=1e-3)
    assert row["Porosity"] == pytest.approx(fig.porosity, abs=1e-4)
    assert row["Measured Number of Pores"] == pl.stats.count < row["Number of Pores"]
    assert row["Plate Radius (µm)"] == pytest.approx(fig.plate_radius_um, abs=1e-3)
    assert row["Conductivity k (µm²)"] == "" and row["Estimated Intact k (µm²)"] == ""   # k is off
    assert row["Estimated Plate Area (µm²)"] == pytest.approx(pl.reconstruction.reconstructed_area_um2, abs=1e-3)
    assert row["Plate Angle (°)"] == 60.0
    # Per-pore rows carry the angle factor, the per-object tables both versions.
    sheet = export.image_sheet_df(r)
    assert sheet["Pore Area (µm²)"].iloc[0] == pytest.approx(2.0 * r.pores[0].area_um2, abs=1e-4)
    pores = export.pores_dataframe(r)
    assert pores["area_um2"].iloc[0] == r.pores[0].area_um2
    assert pores["area_corrected_um2"].iloc[0] == pytest.approx(2.0 * r.pores[0].area_um2)
    plates = export.plates_dataframe(r)
    assert plates["plate_area_um2"].iloc[0] == pl.area_um2
    assert plates["plate_area_corrected_um2"].iloc[0] == pytest.approx(fig.plate_area_um2)
    assert plates["corrections_applied"].iloc[0] == "cut-through + angle"
    summary = export.summary_row(r)
    assert summary["plate_area_um2"] == pytest.approx(fig.plate_area_um2)
    assert summary["measured_plate_area_um2"] == pl.area_um2


def test_exports_without_corrections_match_the_measurements():
    r = _result()
    row = export._image_summary(r)
    assert row["Plate Corrections Applied"] == "none"
    assert row["Plate Area (µm²)"] == row["Measured Plate Area (µm²)"]
    assert row["Number of Pores"] == row["Measured Number of Pores"] == r.image_stats.count
    assert isinstance(row["Number of Pores"], int)
    assert row["Estimated Plate Area (µm²)"] == "" and row["Plate Angle (°)"] == ""


def test_project_pdf_and_workbook_write_with_the_new_columns(tmp_path, monkeypatch):
    monkeypatch.setattr(tilt_ops, "estimate_tilt", lambda *a, **k: _Tilted())
    r = _result(cut=0.20, reconstruct_partial=True, correct_tilt=True)
    assert export.export_project_pdf([r], tmp_path / "p.pdf").stat().st_size > 0
    assert export.export_single_image_pdf(r, tmp_path / "s.pdf").stat().st_size > 0
    assert export.export_project_excel([r], tmp_path / "p.xlsx").exists()
    assert export.export_excel(r, tmp_path / "t.xlsx").exists()
    assert export.export_report_html(r, tmp_path / "r.html").exists()


# --------------------------------------------------------------------------- #
# the Analyze tab and the Results panel
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def app():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def test_the_corrections_can_be_switched_on_with_k_off(app):
    from phloemetry.ui.widgets import ParamsPanel
    panel = ParamsPanel()
    assert not panel.k_enabled.isChecked()
    assert panel.k_reconstruct.isEnabled() and panel.k_tilt.isEnabled()
    assert not panel.k_show_tilt.isEnabled()                   # nothing to show yet
    panel.k_reconstruct.setChecked(True)
    panel.k_tilt.setChecked(True)
    assert panel.k_show_reconstruction.isEnabled() and panel.k_show_tilt.isEnabled()
    assert panel.k_flat_ratio.isEnabled()
    panel.k_show_tilt.setChecked(True)
    assert panel.show_tilt()                                   # k still off
    cp = panel.params().conductivity
    assert cp.reconstruct_partial and cp.correct_tilt and not cp.enabled
    panel.k_tilt.setChecked(False)
    assert not panel.k_show_tilt.isChecked()                   # its overlay goes with it
    # Turning k on and off leaves the corrections alone.
    panel.k_enabled.setChecked(True)
    panel.k_enabled.setChecked(False)
    assert panel.k_reconstruct.isChecked() and panel.k_reconstruct.isEnabled()


def test_results_panel_follows_the_corrections(app, monkeypatch):
    from phloemetry.ui.widgets import ResultsPanel
    monkeypatch.setattr(tilt_ops, "estimate_tilt", lambda *a, **k: _Tilted())
    r = _result(cut=0.20)
    panel = ResultsPanel()
    panel.set_result(r)
    before = panel.summary.text()
    assert "Corrections applied" not in before
    assert f"{r.plates[0].area_um2:.2f} µm²" in before
    area0 = panel.table.item(0, 1).text()

    r.params.conductivity.reconstruct_partial = True
    r.params.conductivity.correct_tilt = True
    _recompute(r)
    panel.set_result(r)
    after, fig = panel.summary.text(), C.view_figures(r)
    assert "Corrections applied" in after and "cut-through + angle" in after
    assert f"{fig.plate_area_um2:.2f} µm²" in after
    assert f"{fig.porosity:.3f}" in after
    assert f"{fig.total_pore_area_um2:.3f} µm²" in after
    assert "Area as measured" in after and "Plate angle" in after
    assert "Estimated in the missing part" in after and f"{fig.missing_pores:.1f}" in after
    assert float(panel.table.item(0, 1).text()) == pytest.approx(2.0 * float(area0), abs=2e-3)

    r.params.conductivity.reconstruct_partial = False           # and back again
    r.params.conductivity.correct_tilt = False
    _recompute(r)
    panel.set_result(r)
    assert panel.summary.text() == before


def test_results_panel_says_why_a_correction_did_nothing(app):
    from phloemetry.ui.widgets import ResultsPanel
    r = _result(correct_tilt=True)                              # round pores: no tilt found
    assert r.plates[0].tilt is not None and not r.plates[0].tilt.ok
    panel = ResultsPanel()
    panel.set_result(r)
    text = panel.summary.text()
    assert "Angle correction" in text and "not applied" in text
    assert "Corrections applied" not in text


def test_main_window_applies_a_toggle_to_the_open_image(app, tmp_path, monkeypatch):
    """Ticking a correction on an analysed image, with k off, moves the results."""
    import numpy as np
    from phloemetry.core import appconfig
    from phloemetry.core.imageio import LoadedImage
    monkeypatch.setattr(appconfig, "CONFIG_DIR", tmp_path)
    monkeypatch.setattr(appconfig, "PREFS_FILE", tmp_path / "prefs.json")
    monkeypatch.setattr(appconfig, "PROJECTS_FILE", tmp_path / "projects.json")
    monkeypatch.setattr(tilt_ops, "estimate_tilt", lambda *a, **k: _Tilted())
    from phloemetry.ui.main_window import MainWindow
    w = MainWindow()
    gray = np.full(SHAPE, 128, np.uint8)
    w.loaded = LoadedImage(path="synthetic.tif", gray=gray, sha1="c" * 40, databar_height=0)
    w.calibration = CAL
    w.canvas.set_image(gray)
    w.result = _result(cut=0.20)
    w._recompute_derived()
    measured = w.result.plates[0].area_um2
    assert f"{measured:.2f} µm²" in w.results_panel.summary.text()
    assert not w.params_panel.k_enabled.isChecked()

    w.params_panel.k_reconstruct.setChecked(True)
    w.params_panel.k_tilt.setChecked(True)
    w.params_panel._k_debounce.stop()
    w._on_conductivity_changed()                    # what the debounce timer fires
    fig = C.view_figures(w.result)
    assert fig.corrections == [C.CUT_THROUGH, C.ANGLE]
    text = w.results_panel.summary.text()
    assert f"{fig.plate_area_um2:.2f} µm²" in text and "cut-through + angle" in text
    assert w.result.plates[0].area_um2 == measured  # the measurement is kept
    assert w.result.reviewed is False               # a setting, not an edit

    w.params_panel.k_reconstruct.setChecked(False)
    w.params_panel.k_tilt.setChecked(False)
    w.params_panel._k_debounce.stop()
    w._on_conductivity_changed()
    assert "Corrections applied" not in w.results_panel.summary.text()
    assert f"{measured:.2f} µm²" in w.results_panel.summary.text()
