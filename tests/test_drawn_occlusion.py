"""A covered plate part the reviewer draws, above all one in the middle of the plate.

No plate outline can go around a cover that touches no wall, so it is drawn as
its own region and the plate is measured with a hole in it.
"""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

from phloemetry.core import corrected as C
from phloemetry.core import measure as measure_ops
from phloemetry.core import occlusion as occ
from phloemetry.core import pipeline
from phloemetry.core.schema import MeasurementSource
from tests.test_corrected import CAL, _recompute, _result
from tests.test_reconstruct import SHAPE, UM_PER_PX

PX2 = UM_PER_PX ** 2


def _square(cx, cy, half):
    return [(cx - half, cy - half), (cx + half, cy - half), (cx + half, cy + half), (cx - half, cy + half)]


COVER = _square(200, 200, 30)               # in the middle of the plate, touching no wall


def _draw(r, polygon=COVER, treatment="exclude"):
    pl = r.plates[0]
    rec = occ.drawn_record(pl, measure_ops.polygon_to_mask(polygon, SHAPE), CAL, treatment)
    _settle(r)
    return rec


def _settle(r):
    """What the main window does after a cover is drawn, changed or removed."""
    from phloemetry.core import stats as stats_ops
    for pl in r.plates:
        occ.apply_treatments(pl, SHAPE, CAL)
        mine = [p for p in r.pores if p.plate_id == pl.id]
        occ.sync_pores(pl, mine)
        pl.stats = stats_ops.compute_pore_stats(mine)
    r.image_stats = stats_ops.compute_pore_stats(r.pores)
    _recompute(r)


# --------------------------------------------------------------------------- #
# the plate with a hole in it
# --------------------------------------------------------------------------- #
def test_a_drawn_cover_is_a_hole_in_the_plate():
    r = _result()
    pl = r.plates[0]
    area, outline = pl.area_um2, list(pl.polygon)
    rec = _draw(r)
    assert rec.source == MeasurementSource.MANUAL and rec.treatment == "exclude"
    assert rec.area_um2 == pytest.approx(61 * 61 * PX2, rel=0.02)
    assert pl.polygon == outline                         # an outline cannot show a hole
    assert pl.area_um2 == pytest.approx(area - rec.area_um2, rel=1e-6)
    assert pl.visible_polygon == outline and pl.visible_area_um2 == area


def test_pores_under_the_cover_are_not_counted_and_come_back():
    r = _result()
    n = r.image_stats.count
    already = r.pores[0]
    already.excluded, already.exclude_reason = True, "below min solidity"
    _draw(r)
    under = [p for p in r.pores if p.exclude_reason == occ.COVERED_REASON]
    assert under and all(p.excluded and abs(p.centroid_px[0] - 200) <= 30 for p in under)
    assert r.plates[0].stats.count == n - 1 - len(under)

    occ.set_treatment(r.plates[0], "dismissed")
    _settle(r)
    assert not any(p.exclude_reason == occ.COVERED_REASON for p in r.pores)
    assert sum(1 for p in r.pores if not p.excluded) == n - 1
    assert already.excluded and already.exclude_reason == "below min solidity"   # left alone


@pytest.mark.parametrize("treatment", ["ask", "exclude", "estimate"])
def test_left_out_treatments_lower_the_plate_area_and_raise_the_porosity(treatment):
    whole = _result()
    r = _result()
    rec = _draw(r, treatment=treatment)
    pl = r.plates[0]
    assert pl.area_um2 == pytest.approx(whole.plates[0].area_um2 - rec.area_um2, rel=1e-6)
    # An even field of equal pores: what is left has the porosity of the whole.
    assert pl.porosity == pytest.approx(whole.plates[0].porosity, rel=0.03)
    estimate = occ.whole_plate(pl)
    if treatment == "estimate":
        assert estimate["plate_area_um2"] == pytest.approx(whole.plates[0].area_um2, rel=1e-6)
        assert estimate["pore_count"] == pytest.approx(whole.image_stats.count, rel=0.03)
    else:
        assert estimate is None


def test_complete_counts_the_cover_as_plate_without_pores():
    whole = _result()
    r = _result()
    _draw(r, treatment="complete")
    pl = r.plates[0]
    assert pl.area_um2 == pytest.approx(whole.plates[0].area_um2, rel=1e-6)
    assert pl.polygon == whole.plates[0].polygon         # inside the outline: not re-traced
    assert pl.stats.count < whole.image_stats.count
    assert pl.porosity < whole.plates[0].porosity


def test_removing_the_last_cover_puts_the_plate_back():
    r = _result()
    pl = r.plates[0]
    area, outline, n = pl.area_um2, list(pl.polygon), r.image_stats.count
    rec = _draw(r)
    assert occ.remove(pl, rec.id)
    _settle(r)
    assert pl.area_um2 == area and pl.polygon == outline
    assert pl.visible_polygon == [] and pl.visible_area_um2 is None
    assert sum(1 for p in r.pores if not p.excluded) == n


def test_a_cover_over_the_plate_edge_only_takes_what_is_plate():
    r = _result()
    pl = r.plates[0]
    area = pl.area_um2
    edge = _square(200 + 150, 200, 20)                   # half on the plate, half beyond it
    rec = _draw(r, edge)
    inside = (measure_ops.polygon_to_mask(edge, SHAPE)
              & measure_ops.polygon_to_mask(pl.polygon, SHAPE)).sum() * PX2
    assert 0 < inside < rec.area_um2
    assert pl.area_um2 == pytest.approx(area - inside, rel=1e-6)


def test_two_covers_and_at():
    r = _result()
    a = _draw(r, _square(160, 200, 15))
    b = _draw(r, _square(240, 200, 15), treatment="estimate")
    assert (a.id, b.id) == (1, 2)
    assert occ.at(r, (240, 200))[1].id == 2 and occ.at(r, (200, 120)) is None
    occ.set_treatment(r.plates[0], "dismissed", a.id)
    assert occ.at(r, (160, 200)) is None                  # a dismissed one is not there


# --------------------------------------------------------------------------- #
# with the cut-through estimate, the dataset, the exports
# --------------------------------------------------------------------------- #
def test_cut_through_estimates_the_pores_under_a_cover():
    whole = _result(reconstruct_partial=True)
    r = _result(reconstruct_partial=True)
    _draw(r)
    rc, fig = r.plates[0].reconstruction, C.view_figures(r)
    assert rc.ok
    # The intact plate is the same plate; the cover is the part that was not seen.
    assert rc.reconstructed_area_um2 == pytest.approx(
        whole.plates[0].reconstruction.reconstructed_area_um2, rel=1e-6)
    assert rc.estimated_missing_pores > whole.plates[0].reconstruction.estimated_missing_pores + 5
    assert fig.pore_count == pytest.approx(C.view_figures(whole).pore_count, rel=0.05)


def test_training_label_leaves_the_cover_out():
    from phloemetry.core.dataset import rasterize_result
    r = _result()
    _draw(r, treatment="complete")                       # whatever the measuring decision
    plate = rasterize_result(r)["plate"]
    assert plate[200, 200] == 0 and plate[200, 300] == 255


def test_exports_report_the_drawn_cover():
    from phloemetry.core import export
    r = _result()
    rec = _draw(r)
    row = export._image_summary(r)
    assert row["Covered Plate Area (µm²)"] == pytest.approx(rec.area_um2, abs=1e-3)
    assert row["Covered Plate Treatment"] == "exclude"
    assert row["Plate Area (µm²)"] == pytest.approx(r.plates[0].area_um2, abs=1e-3)
    assert r.plates[0].model_validate_json(r.plates[0].model_dump_json()).visible_area_um2 \
        == r.plates[0].visible_area_um2


# --------------------------------------------------------------------------- #
# the tool
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def app():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


@pytest.fixture
def window(app, tmp_path, monkeypatch):
    from phloemetry.core import appconfig
    from phloemetry.core.imageio import LoadedImage
    monkeypatch.setattr(appconfig, "CONFIG_DIR", tmp_path)
    monkeypatch.setattr(appconfig, "PREFS_FILE", tmp_path / "prefs.json")
    monkeypatch.setattr(appconfig, "PROJECTS_FILE", tmp_path / "projects.json")
    from phloemetry.ui.main_window import MainWindow
    w = MainWindow()
    gray = np.full(SHAPE, 128, np.uint8)
    w.loaded = LoadedImage(path="synthetic.tif", gray=gray, sha1="d" * 40, databar_height=0)
    w.calibration = CAL
    w.canvas.set_image(gray)
    w.result = _result()
    w._recompute_derived()
    w.prompt_occlusions = False                          # no dialogs in tests
    return w


def test_the_tool_is_in_the_floating_ribbon(window):
    from phloemetry.ui.canvas import Tool
    from PySide6.QtWidgets import QToolButton
    act = window._tool_actions[Tool.DRAW_OCCLUSION]
    assert act in [b.defaultAction() for b in window.ribbon.findChildren(QToolButton)]
    assert not act.icon().isNull()
    act.trigger()
    assert window.canvas.tool == Tool.DRAW_OCCLUSION and window._region_role == "occlusion"


def test_drawing_a_cover_changes_the_results_and_undo_takes_it_back(window):
    from phloemetry.ui.canvas import Tool
    w = window
    area, n = w.result.plates[0].area_um2, w.result.image_stats.count
    before = w.results_panel.summary.text()
    w._activate_tool(Tool.DRAW_OCCLUSION)
    w.canvas.region_completed.emit(COVER)                # what closing the outline emits
    pl = w.result.plates[0]
    assert len(pl.occlusions) == 1 and pl.occlusions[0].source == MeasurementSource.MANUAL
    assert pl.occlusions[0].treatment == "ask"           # the panel is on "Ask me"
    assert pl.area_um2 == pytest.approx(area - pl.occlusions[0].area_um2, rel=1e-6)
    assert w.result.image_stats.count < n
    assert w.result.reviewed
    text = w.results_panel.summary.text()
    assert "Covered by other material" in text and f"{pl.area_um2:.2f} µm²" in text
    assert w.params_panel.occlusion_btn.isEnabled()

    w.undo()
    assert w.result.plates[0].occlusions == [] and w.result.plates[0].area_um2 == area
    assert w.result.image_stats.count == n
    assert w.results_panel.summary.text() == before
    assert not w.params_panel.occlusion_btn.isEnabled()


def test_the_panel_setting_decides_the_treatment_of_a_drawn_cover(window):
    w = window
    w.params_panel.occlusion.setCurrentIndex(w.params_panel.occlusion.findData("estimate"))
    w._add_occlusion(COVER)
    assert w.result.plates[0].occlusions[0].treatment == "estimate"
    text = w.results_panel.summary.text()
    assert "Pores estimated under it" in text and "inside the plate outline" in text


def test_a_cover_off_the_plate_is_refused(window):
    w = window
    w._add_occlusion(_square(20, 20, 10))                # outside the sieve tube
    assert w.result.plates[0].occlusions == []
    assert "must lie on the sieve plate" in w.statusBar().currentMessage()


def test_right_click_changes_the_treatment_or_removes_the_cover(window, monkeypatch):
    w = window
    area, n = w.result.plates[0].area_um2, w.result.image_stats.count
    w._add_occlusion(COVER, "exclude")

    def pick(text):
        monkeypatch.setattr(w, "_exec_menu", lambda menu: next(
            a for a in menu.actions() if a.text().startswith(text)))

    pick("Count it as plate")
    w._on_canvas_context(200, 200)
    pl = w.result.plates[0]
    assert pl.occlusions[0].treatment == "complete"
    assert pl.area_um2 == pytest.approx(area, rel=1e-6)
    assert w.result.image_stats.count < n                # still no pores under it

    pick("Remove this covered part")
    w._on_canvas_context(200, 200)
    pl = w.result.plates[0]
    assert pl.occlusions == [] and pl.area_um2 == area
    assert w.result.image_stats.count == n


def test_a_drawn_cover_survives_redrawing_the_plate(window):
    w = window
    w._add_occlusion(COVER, "exclude")
    new_outline = [(200 + 140 * np.cos(t), 200 + 140 * np.sin(t))
                   for t in np.linspace(0, 2 * np.pi, 60, endpoint=False)]
    w._set_plate(new_outline, redetect=False)
    pl = w.result.plates[0]
    assert len(pl.occlusions) == 1 and pl.occlusions[0].treatment == "exclude"
    outline_area = measure_ops.polygon_to_mask(pl.polygon, SHAPE).sum() * PX2
    assert pl.area_um2 == pytest.approx(outline_area - pl.occlusions[0].area_um2, rel=1e-3)
    assert any(p.exclude_reason == occ.COVERED_REASON for p in w.result.pores)


def test_ask_me_asks_about_the_drawn_cover(window, monkeypatch):
    """With "Ask me" the question opens for the drawn part and its answer is applied."""
    from phloemetry.ui import main_window as mw
    w = window
    area = w.result.plates[0].area_um2
    asked = []

    class Dialog:
        def __init__(self, text, current=None, parent=None):
            asked.append(text)

        def exec(self):
            return 1

        def choice(self):
            return "complete"

    monkeypatch.setattr(mw, "OcclusionDialog", Dialog)
    monkeypatch.setattr(w, "isVisible", lambda: True)
    w.prompt_occlusions = True
    w._add_occlusion(COVER)
    QApplication = __import__("PySide6.QtWidgets").QtWidgets.QApplication
    QApplication.processEvents()                         # the question is queued behind the drawing
    assert len(asked) == 1 and asked[0].startswith("<b>You marked part of the sieve plate")
    pl = w.result.plates[0]
    assert pl.occlusions[0].treatment == "complete"
    assert pl.area_um2 == pytest.approx(area, rel=1e-6)
    w.undo()                                             # the answer
    assert w.result.plates[0].occlusions[0].treatment == "ask"
    w.undo()                                             # the drawing
    assert w.result.plates[0].occlusions == []


# --------------------------------------------------------------------------- #
# where the covered part lies decides what it does to the plate area
# --------------------------------------------------------------------------- #
def _notched():
    """A plate drawn around a cover at its edge, and that cover."""
    from phloemetry.core.reconstruct import occlude_polygon, pores_inside
    from tests.test_reconstruct import PLATE, PORES
    r = _result()
    full = r.plates[0].area_um2
    pl = r.plates[0]
    pl.polygon = occlude_polygon(PLATE, 0.12, 0.0)
    mask = measure_ops.polygon_to_mask(pl.polygon, SHAPE)
    pl.area_um2 = measure_ops.measure_mask(mask, CAL).area_um2
    keep = {p.id for p in pores_inside(PORES, pl.polygon)}
    r.pores = [p for p in r.pores if p.id in keep]
    cover = measure_ops.polygon_to_mask(PLATE, SHAPE) & ~mask
    return r, cover, full


def test_a_cover_inside_the_outline_adds_pores_and_no_area():
    whole = _result()
    r = _result()
    rec = _draw(r, treatment="estimate")
    pl, fig = r.plates[0], C.view_figures(r)
    assert rec.position == "inside" and rec.outside_area_um2 == pytest.approx(0.0, abs=1e-9)
    assert rec.inside_area_um2 == pytest.approx(rec.area_um2, rel=1e-6)
    assert fig.corrections == [C.COVERED]
    # The reported plate is the plate as drawn: its own area, not that plus the cover.
    assert fig.plate_area_um2 == pytest.approx(whole.plates[0].area_um2, rel=1e-9)
    assert fig.measured_plate_area_um2 == pytest.approx(whole.plates[0].area_um2 - rec.area_um2, rel=1e-6)
    assert fig.pore_count == pytest.approx(whole.image_stats.count, rel=0.05)
    assert fig.missing_pores > 5 and fig.measured_pore_count == pl.stats.count
    assert fig.porosity == pytest.approx(whole.plates[0].porosity, rel=0.05)
    assert occ.whole_plate(pl)["area_added_um2"] == pytest.approx(0.0, abs=1e-6)


def test_a_cover_the_outline_goes_around_adds_its_area():
    r, cover, full = _notched()
    pl = r.plates[0]
    drawn = pl.area_um2
    rec = occ.drawn_record(pl, cover, CAL, "estimate")
    _settle(r)
    fig = C.view_figures(r)
    assert rec.position == "outside" and rec.inside_area_um2 < 0.05 * rec.area_um2
    assert pl.area_um2 == pytest.approx(drawn, rel=0.01)             # nothing to take out
    assert fig.plate_area_um2 == pytest.approx(drawn + rec.area_um2, rel=0.01)
    assert fig.plate_area_um2 == pytest.approx(full, rel=0.02)
    assert fig.pore_count == pytest.approx(_result().image_stats.count, rel=0.06)
    assert occ.whole_plate(pl)["area_added_um2"] == pytest.approx(rec.area_um2, rel=0.05)

    occ.set_treatment(pl, "complete")
    _settle(r)
    assert C.view_figures(r).plate_area_um2 == pytest.approx(full, rel=0.02)
    assert C.view_figures(r).corrections == []                      # area added, no pores


def test_complete_inside_the_outline_adds_nothing_to_the_area():
    whole = _result()
    r = _result()
    _draw(r, treatment="complete")
    fig = C.view_figures(r)
    assert fig.plate_area_um2 == pytest.approx(whole.plates[0].area_um2, rel=1e-9)
    assert fig.corrections == [] and fig.missing_pores == 0


def test_the_cut_through_estimate_and_the_covered_part_are_never_both_added():
    r = _result(reconstruct_partial=True)
    _draw(r, treatment="estimate")
    pl, fig = r.plates[0], C.view_figures(r)
    assert pl.reconstruction.ok and pl.cover_estimate.ok
    assert fig.corrections == [C.CUT_THROUGH]
    assert fig.plate_area_um2 == pytest.approx(pl.reconstruction.reconstructed_area_um2, rel=1e-9)
    assert fig.missing_pores == pytest.approx(pl.reconstruction.estimated_missing_pores, rel=1e-9)


def test_the_angle_correction_is_applied_to_the_whole_plate(monkeypatch):
    from phloemetry.core import tilt as tilt_ops
    from tests.test_corrected import _Tilted
    monkeypatch.setattr(tilt_ops, "estimate_tilt", lambda *a, **k: _Tilted())
    whole = _result()
    r = _result(correct_tilt=True, enabled=True, sieve_element_length_um=300, plate_thickness_um=0.2)
    _draw(r, treatment="estimate")
    pl, fig = r.plates[0], C.view_figures(r)
    assert pl.tilt.basis == "covered" and fig.corrections == [C.COVERED, C.ANGLE]
    assert fig.plate_area_um2 == pytest.approx(2 * whole.plates[0].area_um2, rel=1e-6)
    assert pl.cover_estimate.conductivity_k_um2 > 0 and fig.k_um2 == pl.tilt.conductivity_k_um2
    assert fig.k_um2 != pl.conductivity_k_um2


def test_exports_report_the_whole_plate_and_where_the_cover_lies():
    from phloemetry.core import export
    whole = _result()
    r = _result()
    rec = _draw(r, treatment="estimate")
    row = export._image_summary(r)
    assert row["Plate Corrections Applied"] == "covered part"
    assert row["Plate Area (µm²)"] == pytest.approx(whole.plates[0].area_um2, abs=1e-3)
    assert row["Measured Plate Area (µm²)"] == pytest.approx(r.plates[0].area_um2, abs=1e-3)
    assert row["Covered Area Inside Plate Outline (µm²)"] == pytest.approx(rec.area_um2, abs=1e-2)
    assert row["Estimated Pores Under Covered Part"] > 5
    assert row["Number of Pores"] == pytest.approx(
        row["Measured Number of Pores"] + row["Estimated Pores Under Covered Part"], abs=0.06)
    plates = export.plates_dataframe(r).iloc[0]
    assert plates["covered_area_added_um2"] == pytest.approx(0.0, abs=1e-4)
    assert plates["covered_inside_outline_um2"] == pytest.approx(rec.area_um2, abs=1e-2)
    assert plates["whole_plate_area_estimated_um2"] == pytest.approx(whole.plates[0].area_um2, rel=1e-9)


def test_covered_parts_never_overlap(window):
    w = window
    w._add_occlusion(_square(190, 200, 20), "estimate")
    w._add_occlusion(_square(215, 200, 20), "estimate")        # 15 px of it lie on the first
    a, b = w.result.plates[0].occlusions
    both = (measure_ops.polygon_to_mask(_square(190, 200, 20), SHAPE)
            | measure_ops.polygon_to_mask(_square(215, 200, 20), SHAPE)).sum() * PX2
    assert a.area_um2 + b.area_um2 == pytest.approx(both, rel=0.02)
    w._add_occlusion(_square(190, 200, 10), "estimate")        # wholly on the first
    assert len(w.result.plates[0].occlusions) == 2
    assert "already marked as covered" in w.statusBar().currentMessage()


def test_the_panel_says_where_the_cover_lies_and_what_it_adds(window):
    w = window
    area = w.result.plates[0].area_um2
    w._add_occlusion(COVER, "estimate")
    text = w.results_panel.summary.text()
    assert "inside the plate outline" in text and "included, pores estimated" in text
    assert "Area added to the plate" in text and ">0.00 µm²<" in text
    assert "is not added again" in text and "Estimated under the covered part" in text
    assert "covered part" in text and f"{area:.2f} µm²" in text     # the plate as drawn
