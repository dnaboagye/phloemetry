"""The reviewer's pore edits outlive a tube or plate redraw.

A redraw runs the pore detector again inside the new outline. Pores the
reviewer added, switched on or off, or deleted must come through it.
"""
import math
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
import pytest

from phloemetry.core import edits
from phloemetry.core import measure as measure_ops
from phloemetry.core.imageio import LoadedImage
from phloemetry.core.schema import (
    Calibration,
    CalibrationSource,
    ImageAnalysisResult,
    MeasurementSource,
    PoreMeasurement,
)

SHAPE = (300, 300)
C = (150, 150)
STEP, R = 26, 7
CAL = Calibration(um_per_px_x=0.1, um_per_px_y=0.1, source=CalibrationSource.MANUAL_ENTRY)
SPOTS = [(dx * STEP, dy * STEP) for dy in (-1, 0, 1) for dx in (-1, 0, 1)]     # 3 x 3 pores


def _circle(cx, cy, r, n=48):
    return [(cx + r * math.cos(2 * math.pi * i / n), cy + r * math.sin(2 * math.pi * i / n))
            for i in range(n)]


def _square(cx, cy, half):
    return [(cx - half, cy - half), (cx + half, cy - half), (cx + half, cy + half), (cx - half, cy + half)]


def _gray():
    """Nine dark pores on mid-grey inside a thin bright wall."""
    g = np.full(SHAPE, 90, np.uint8)
    cv2.circle(g, C, 102, 220, 4)
    for dx, dy in SPOTS:
        cv2.circle(g, (C[0] + dx, C[1] + dy), R, 15, -1)
    return cv2.GaussianBlur(g, (0, 0), 1.0)


def _pore(i, x, y, r=R, source=MeasurementSource.AUTO, **kw):
    return PoreMeasurement(id=i, area_um2=math.pi * r * r * 0.01, area_px=math.pi * r * r,
                           perimeter_um=2 * math.pi * r * 0.1, equivalent_diameter_um=2 * r * 0.1,
                           centroid_px=(x, y), polygon=_circle(x, y, r, 24), source=source,
                           plate_id=1, **kw)


# --------------------------------------------------------------------------- #
# the rule
# --------------------------------------------------------------------------- #
def test_kept_pores_replace_the_detections_they_coincide_with():
    previous = [_pore(1, 100, 100), _pore(2, 140, 100, source=MeasurementSource.MANUAL),
                _pore(3, 180, 100, source=MeasurementSource.CORRECTED, excluded=True,
                      exclude_reason="manually excluded")]
    detected = [_pore(1, 100, 101), _pore(2, 141, 101), _pore(3, 179, 99), _pore(4, 220, 100)]
    out = edits.carry_pore_edits(detected, previous, [], _square(150, 100, 140), SHAPE, start_id=5)
    assert [(p.id, round(p.centroid_px[0]), p.source.value, p.excluded) for p in out.pores] == [
        (5, 100, "auto", False), (6, 220, "auto", False),
        (7, 140, "manual", False), (8, 180, "corrected", True)]
    assert (len(out.kept), out.superseded, out.removed_again, out.outside) == (2, 2, 0, 0)
    assert previous[1].id == 2                           # the old records are not touched


def test_a_deleted_pore_stays_deleted_and_its_neighbours_stay():
    gone = _circle(100, 100, R, 24)
    detected = [_pore(1, 101, 100), _pore(2, 100 + 2 * R + 3, 100), _pore(3, 100, 100, r=20)]
    out = edits.carry_pore_edits(detected, [], [gone], _square(150, 150, 140), SHAPE)
    # 1 lies on the deleted pore; 3 is a larger detection around its centre; 2 is the neighbour.
    assert [round(p.centroid_px[0]) for p in out.pores] == [100 + 2 * R + 3]
    assert out.removed_again == 2 and "left out 2 pore(s) you had deleted" in out.summary().lower()


def test_a_kept_pore_outside_the_outline_is_excluded_and_comes_back():
    mine = _pore(1, 60, 60, source=MeasurementSource.MANUAL)
    off = _pore(2, 80, 60, source=MeasurementSource.CORRECTED, excluded=True,
                exclude_reason="manually excluded")
    small = edits.carry_pore_edits([], [mine, off], [], _square(200, 200, 60), SHAPE)
    a, b = small.pores
    assert (a.excluded, a.exclude_reason) == (True, edits.OUTSIDE_REASON)
    assert (b.excluded, b.exclude_reason) == (True, "manually excluded")     # their own reason stays
    assert small.outside == 2 and "outside the outline" in small.summary()
    back = edits.carry_pore_edits([], small.pores, [], _square(150, 150, 140), SHAPE)
    assert [(p.excluded, p.exclude_reason) for p in back.pores] == [
        (False, ""), (True, "manually excluded")]


def test_nothing_to_carry_changes_nothing_but_the_ids():
    detected = [_pore(7, 100, 100), _pore(9, 140, 100)]
    out = edits.carry_pore_edits(detected, [_pore(1, 100, 100)], [], _square(150, 150, 140), SHAPE)
    assert [p.id for p in out.pores] == [1, 2] and out.summary() == ""


def test_adding_a_pore_takes_a_deletion_back():
    gone = [_circle(100, 100, R, 24), _circle(200, 200, R, 24)]
    assert edits.forget_removed(gone, _circle(101, 99, 5, 24), SHAPE) == gone[1:]


# --------------------------------------------------------------------------- #
# in the window, with the detector run again
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def app():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


@pytest.fixture
def window(app, tmp_path, monkeypatch):
    from phloemetry.core import appconfig
    monkeypatch.setattr(appconfig, "CONFIG_DIR", tmp_path)
    monkeypatch.setattr(appconfig, "PREFS_FILE", tmp_path / "prefs.json")
    monkeypatch.setattr(appconfig, "PROJECTS_FILE", tmp_path / "projects.json")
    from phloemetry.ui.main_window import MainWindow
    w = MainWindow()
    w.loaded = LoadedImage(path="nine_pores.tif", gray=_gray(), sha1="p" * 40, databar_height=0)
    w.calibration = CAL
    w.canvas.set_image(_gray())
    w.prompt_occlusions = False
    assert w._ensure_result()
    w._set_tube(_circle(*C, 100), redetect=True)
    assert len(w.result.pores) == 9 and w.result.image_stats.count == 9
    return w


def _at(w, dx, dy):
    """The pore whose centre is at the given offset from the middle, or None."""
    for p in w.result.pores:
        if math.hypot(p.centroid_px[0] - C[0] - dx, p.centroid_px[1] - C[1] - dy) < 4:
            return p
    return None


def _edit(w):
    """Delete one pore, exclude one, add one in a gap between the detected pores."""
    w._delete_pore(_at(w, -STEP, -STEP).id)
    w._toggle_pore(_at(w, STEP, 0).id)
    w._add_pore_from_polygon(_circle(C[0] + 13, C[1] + 13, 4, 24))
    assert _at(w, 13, 13).source == MeasurementSource.MANUAL
    assert w.result.image_stats.count == 8               # 9 - 1 deleted - 1 excluded + 1 added


def _check(w):
    assert _at(w, -STEP, -STEP) is None                  # the deleted pore is not back
    off = _at(w, STEP, 0)
    assert off.excluded and off.exclude_reason == "manually excluded"
    assert off.source == MeasurementSource.CORRECTED
    added = _at(w, 13, 13)
    assert added.source == MeasurementSource.MANUAL and not added.excluded
    assert len(w.result.pores) == 9 and w.result.image_stats.count == 8
    assert len({p.id for p in w.result.pores}) == 9
    assert sum(p.source == MeasurementSource.AUTO for p in w.result.pores) == 7
    assert w.result.plates[0].stats.count == 8
    assert sorted(w.result.plates[0].pore_ids) == sorted(p.id for p in w.result.pores)


def test_pore_edits_survive_a_tube_redraw(window):
    w = window
    _edit(w)
    w._set_tube(_circle(C[0] + 3, C[1], 95), redetect=True)
    _check(w)
    msg = w.statusBar().currentMessage()
    assert "detected 7 pore(s)" in msg and "Kept 2 pore(s) you added or changed" in msg
    assert "left out 1 pore(s) you had deleted" in msg
    w.undo()                                             # the redraw
    assert w.result.image_stats.count == 8 and _at(w, 13, 13) is not None


def test_pore_edits_survive_a_plate_redraw(window):
    w = window
    _edit(w)
    w._set_plate(_square(*C, 48))
    _check(w)
    assert w.result.plates[0].source == MeasurementSource.MANUAL
    assert "Kept 2 pore(s) you added or changed" in w.statusBar().currentMessage()
    w._set_plate(_square(*C, 50))                        # and a second one
    _check(w)


def test_a_plate_drawn_around_fewer_pores_sets_the_others_aside(window):
    w = window
    _edit(w)
    x, y = C[0] - STEP, C[1]
    w._set_plate([(x - 16, y - 42), (x + 16, y - 42), (x + 16, y + 42), (x - 16, y + 42)])   # left column
    added, off = _at(w, 13, 13), _at(w, STEP, 0)
    assert added.excluded and added.exclude_reason == edits.OUTSIDE_REASON
    assert off.excluded and off.exclude_reason == "manually excluded"
    assert w.result.image_stats.count == 2               # middle and lower left; upper left deleted
    assert "outside the outline" in w.statusBar().currentMessage()
    w._set_plate(_square(*C, 48))                        # the whole plate again
    _check(w)


def test_a_hull_plate_grows_to_take_in_a_pore_the_reviewer_added(window):
    w = window
    w._add_pore_from_polygon(_circle(C[0] + 11, C[1] + 11, 3, 24))
    # A tube that holds the four upper-left pores only: their hull ends near +7,
    # short of the added pore at +11.
    w._set_tube([(C[0] - 45, C[1] - 45), (C[0] + 15, C[1] - 45), (C[0] + 15, C[1] + 15),
                 (C[0] - 45, C[1] + 15)], redetect=True)
    added = _at(w, 11, 11)
    assert added is not None and not added.excluded
    pl = w.result.plates[0]
    assert pl.source == MeasurementSource.AUTO
    assert measure_ops.polygon_to_mask(pl.polygon, SHAPE)[C[1] + 11, C[0] + 11]
    assert w.result.image_stats.count == 5


# --------------------------------------------------------------------------- #
# a plate the reviewer drew, its cut-away mark and its intact outline
# --------------------------------------------------------------------------- #
def test_a_drawn_plate_is_kept_when_the_tube_is_redrawn(window):
    w = window
    w._set_plate(_square(*C, 48))
    _edit(w)
    drawn = w.result.plates[0].model_copy(deep=True)
    w._set_tube(_circle(C[0] + 2, C[1], 96), redetect=True)
    pl = w.result.plates[0]
    assert pl.source == MeasurementSource.MANUAL
    assert pl.polygon == drawn.polygon and pl.area_um2 == drawn.area_um2
    assert "kept the plate you drew" in w.statusBar().currentMessage()
    _check(w)                                            # and the pore edits with it
    w.undo()
    assert w.result.plates[0].polygon == drawn.polygon


def test_a_drawn_plate_is_cut_back_to_a_smaller_tube(window):
    w = window
    w._set_plate(_square(*C, 48))
    area = w.result.plates[0].area_um2
    w._set_tube([(C[0] - 45, C[1] - 45), (C[0] + 15, C[1] - 45), (C[0] + 15, C[1] + 45),
                 (C[0] - 45, C[1] + 45)], redetect=True)       # the right column is outside
    pl, tube = w.result.plates[0], w.result.tubes[0]
    assert pl.source == MeasurementSource.MANUAL and 0.5 * area < pl.area_um2 < area
    inside = measure_ops.polygon_to_mask(pl.polygon, SHAPE)
    assert (inside & ~measure_ops.polygon_to_mask(tube.polygon, SHAPE)).sum() <= 0.01 * inside.sum()
    assert _at(w, STEP, 0) is None and w.result.image_stats.count == 6


def test_a_tube_drawn_elsewhere_gets_its_plate_found_afresh(window):
    w = window
    w._set_plate(_square(*C, 48))
    w._set_tube(_circle(C[0] + 70, C[1], 28), redetect=True)   # holds a sliver of the drawn plate
    assert w.result.plates[0].source == MeasurementSource.AUTO
    assert edits.drawn_plate_in(_square(*C, 48), _circle(C[0] + 70, C[1], 28), SHAPE) is None


def test_cut_away_mark_and_intact_outline_survive_both_redraws(window):
    w = window
    w._set_intact(_circle(*C, 70))
    intact = list(w.result.plates[0].intact_polygon)
    assert w.result.plates[0].partial and len(intact) >= 3

    w._set_plate(_square(*C, 48))                        # plate redrawn
    pl = w.result.plates[0]
    assert pl.partial and pl.intact_polygon == intact and w.act_partial.isChecked()

    w._set_tube(_circle(C[0] + 1, C[1], 97), redetect=True)   # tube redrawn, plate kept as drawn
    pl = w.result.plates[0]
    assert pl.source == MeasurementSource.MANUAL and pl.partial and pl.intact_polygon == intact

    w._set_tube(_circle(*C, 60), redetect=True)          # a tube smaller than the intact outline
    pl = w.result.plates[0]
    cut = measure_ops.polygon_to_mask(pl.intact_polygon, SHAPE)
    tube = measure_ops.polygon_to_mask(w.result.tubes[0].polygon, SHAPE)
    assert pl.partial and cut.any() and (cut & ~tube).sum() <= 0.01 * cut.sum()


def test_a_found_plate_takes_over_the_cut_away_mark_on_a_tube_redraw(window):
    w = window
    w._toggle_partial(True)
    w._set_tube(_circle(C[0] + 2, C[1], 96), redetect=True)
    pl = w.result.plates[0]
    assert pl.source == MeasurementSource.AUTO and pl.partial and w.act_partial.isChecked()


def test_a_drawn_plate_keeps_its_covered_parts_when_left_as_it_was(window):
    w = window
    w._set_plate(_square(*C, 48))
    w._add_occlusion(_square(C[0], C[1], 10), "exclude")
    before = w.result.plates[0].model_copy(deep=True)
    w._set_tube(_circle(C[0] + 2, C[1], 96), redetect=True)
    pl = w.result.plates[0]
    assert pl.source == MeasurementSource.MANUAL and pl.area_um2 == before.area_um2
    assert [(o.treatment, o.polygon) for o in pl.occlusions] == [
        (o.treatment, o.polygon) for o in before.occlusions]
    assert pl.visible_area_um2 == before.visible_area_um2
    assert _at(w, 0, 0).exclude_reason == "under covered part"
    assert w.result.image_stats.count == 8


def test_deleting_remembers_detected_pores_only_and_undo_forgets(window):
    w = window
    w._delete_pore(_at(w, 0, 0).id)
    assert len(w.result.removed_pores) == 1
    w.undo()
    assert w.result.removed_pores == [] and _at(w, 0, 0) is not None
    w._add_pore_from_polygon(_circle(C[0] + 13, C[1] + 13, 4, 24))
    w._delete_pore(_at(w, 13, 13).id)                    # taking an addition back
    assert w.result.removed_pores == []


def test_a_pore_added_where_one_was_deleted_is_kept(window):
    w = window
    w._delete_pore(_at(w, 0, 0).id)
    w._add_pore_from_polygon(_circle(C[0], C[1], 5, 24))  # drawn again, smaller
    assert w.result.removed_pores == []
    w._set_tube(_circle(*C, 96), redetect=True)
    mid = _at(w, 0, 0)
    assert mid.source == MeasurementSource.MANUAL and len(w.result.pores) == 9
    assert mid.area_px < 110                             # the drawn one, not the detected 150 px


def test_deleted_pores_are_saved_with_the_result(window):
    w = window
    w._delete_pore(_at(w, 0, 0).id)
    again = ImageAnalysisResult.model_validate_json(w.result.model_dump_json())
    assert again.removed_pores == w.result.removed_pores and len(again.removed_pores[0]) >= 3
    old = w.result.model_dump()
    del old["removed_pores"]                             # a record without the field
    assert ImageAnalysisResult.model_validate(old).removed_pores == []


def test_a_drawn_cover_survives_a_tube_redraw(window):
    w = window
    w._add_occlusion(_square(C[0], C[1], 10), "exclude")
    assert _at(w, 0, 0).exclude_reason == "under covered part"
    w._set_tube(_circle(C[0] + 2, C[1], 97), redetect=True)
    pl = w.result.plates[0]
    assert [(o.id, o.treatment, o.source) for o in pl.occlusions] == [
        (1, "exclude", MeasurementSource.MANUAL)]
    assert _at(w, 0, 0).exclude_reason == "under covered part"
    assert w.result.image_stats.count == 8
    assert w.params_panel.occlusion_btn.isEnabled()
