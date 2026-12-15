"""The cut end of a plate followed along its real edge (core/cut_edge.py)."""

import cv2
import numpy as np
import pytest

from phloemetry.core import cut_edge, edits, segmentation
from phloemetry.core.schema import (AnalysisParams, Calibration, DetectionStrategyName,
                                    MeasurementSource, PoreMeasurement)

UM = 0.05
CAL = Calibration(um_per_px_x=UM, um_per_px_y=UM, source="manual_entry")
LUMEN, PLATE, WALL, PORE = 20, 160, 225, 25
CUT_X, FIRST_PORE_X = 230, 270

_MODELS = {}


def _model(name: str) -> str:
    """The model file of ``name``: a bundled model, or a stand-in.

    No bundled model has ``"cut_edge": "trace"``, so "traced" is a folder with
    a card that asks for it and Builder V1's pore weights.
    """
    import atexit, json, shutil, tempfile
    from pathlib import Path
    from phloemetry.paths import bundled_model_path
    if name != "traced":
        return str(bundled_model_path(name))
    if name not in _MODELS:
        root = Path(tempfile.mkdtemp(prefix="phloemetry-test-model-"))
        atexit.register(shutil.rmtree, root, ignore_errors=True)
        (root / "Traced").mkdir()
        shutil.copyfile(bundled_model_path("Builder V1"), root / "Traced" / "model.onnx")
        (root / "Traced" / "model_card.json").write_text(json.dumps({"profile": {
            "plate": "pore_hull", "tube": "learned", "pore_split": "waist",
            "cut_edge": "trace"}}), encoding="utf-8")
        _MODELS[name] = str(root / "Traced" / "model.onnx")
    return _MODELS[name]


def _scene(cut: bool = True, tube_from_x=None):
    """A round tube with a plate in it. With ``cut`` the plate ends at x = CUT_X
    and open lumen lies to the left; its pores start 2 µm further in."""
    h = w = 500
    yy, xx = np.mgrid[:h, :w]
    r = np.hypot(xx - 250, yy - 250)
    tube = r <= 200
    gray = np.full((h, w), LUMEN, np.float32)
    gray[(r > 200) & (r <= 215)] = WALL
    material = tube & ((xx >= CUT_X) if cut else True)
    gray[material] = PLATE
    pores = np.zeros((h, w), np.uint8)
    for cy in range(80, 430, 28):
        for cx in range(FIRST_PORE_X + 8 if cut else 90, 430, 28):
            if np.hypot(cx - 250, cy - 250) < 178:
                cv2.circle(pores, (cx, cy), 7, 1, -1)
    pores = pores.astype(bool)
    gray[pores] = PORE
    rng = np.random.default_rng(3)
    gray = np.clip(cv2.GaussianBlur(gray, (0, 0), 1.0) + rng.normal(0, 3, gray.shape), 0, 255)
    if tube_from_x is not None:
        # an int, or (upper half, lower half) of the frame
        upper, lower = tube_from_x if isinstance(tube_from_x, tuple) else (tube_from_x,) * 2
        tube = tube & (xx >= np.where(yy < 250, upper, lower))
    hull = segmentation.convex_hull_mask(pores) & tube
    return gray.astype(np.uint8), hull, tube, pores


def test_cut_end_moves_out_to_the_plate_edge():
    gray, hull, tube, pores = _scene()
    traced = cut_edge.trace_cut_end(gray, hull, tube, pores, CAL)
    assert traced is not None
    assert not (hull & ~traced).any()                 # the hull is kept whole
    assert not (traced & ~tube).any()
    hull_left = int(np.nonzero(hull[250])[0].min())
    assert hull_left > CUT_X + 25                     # the chord stops at the pores
    rim = traced[140:360, CUT_X + 6:hull_left]        # plate between chord and cut edge
    assert rim.mean() > 0.97
    assert traced[:, :CUT_X - 4].sum() == 0           # nothing in the open lumen
    edge = np.array([np.nonzero(row)[0].min() for row in traced[140:360]])
    assert abs(float(np.median(edge)) - CUT_X) <= 3   # the outline lies on the cut edge


def test_wall_side_keeps_the_hull():
    gray, hull, tube, pores = _scene()
    traced = cut_edge.trace_cut_end(gray, hull, tube, pores, CAL)
    assert np.array_equal(traced[:, 300:], hull[:, 300:])


def test_plate_that_spans_the_tube_is_left_alone():
    gray, hull, tube, pores = _scene(cut=False)
    assert cut_edge.trace_cut_end(gray, hull, tube, pores, CAL) is None


def test_small_gain_is_not_worth_a_new_outline(monkeypatch):
    gray, hull, tube, pores = _scene()
    monkeypatch.setattr(cut_edge, "MIN_GAIN", 0.9)
    assert cut_edge.trace_cut_end(gray, hull, tube, pores, CAL) is None


def test_lumen_of_the_next_cell_is_not_followed():
    """It lies behind a wall and does not reach into the tube."""
    gray, hull, tube, pores = _scene(cut=False)
    for beyond in (False, True):
        assert cut_edge.trace_cut_end(gray, hull, tube, pores, CAL, beyond_tube=beyond) is None
    gray, hull, tube, pores = _scene()
    traced = cut_edge.trace_cut_end(gray, hull, tube, pores, CAL, beyond_tube=True)
    assert np.array_equal(traced[:, 300:], hull[:, 300:])


def test_tube_line_over_a_flap_is_no_limit_when_allowed():
    # A tube as the app can draw it around a cut plate: in the lower half its
    # outline runs through the open lumen, in the upper half over the plate's
    # pore-free rim, 1 µm short of the cut edge.
    gray, hull, tube, pores = _scene(tube_from_x=(CUT_X + 20, CUT_X - 8))
    inside = cut_edge.trace_cut_end(gray, hull, tube, pores, CAL)
    assert inside is not None and not (inside & ~tube).any()
    past = cut_edge.trace_cut_end(gray, hull, tube, pores, CAL, beyond_tube=True)
    assert (past & ~tube).sum() > 1000                # the rim past the tube line
    assert past[120:240, CUT_X + 6:CUT_X + 20].mean() > 0.97
    assert past[:, :CUT_X - 4].sum() == 0


def test_no_lumen_in_the_tube_means_nothing_to_follow():
    # The whole tube line lies on plate material: it could be a wall.
    gray, hull, tube, pores = _scene(tube_from_x=CUT_X + 20)
    for beyond in (False, True):
        assert cut_edge.trace_cut_end(gray, hull, tube, pores, CAL, beyond_tube=beyond) is None


def test_low_contrast_image_is_left_alone():
    gray, hull, tube, pores = _scene()
    flat = np.full_like(gray, 120)
    assert cut_edge.trace_cut_end(flat, hull, tube, pores, CAL) is None


def _poly(mask):
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return [(float(x), float(y)) for x, y in max(cs, key=cv2.contourArea)[:, 0]]


def test_growing_a_plate_for_an_added_pore_keeps_the_traced_end():
    gray, hull, tube, pores = _scene()
    traced = cut_edge.trace_cut_end(gray, hull, tube, pores, CAL)
    added = np.zeros(hull.shape, np.uint8)
    cv2.circle(added, (420, 250), 6, 1, -1)           # on the wall side, outside the hull
    pore = PoreMeasurement(id=1, area_um2=1.0, area_px=100, perimeter_um=1.0,
                           equivalent_diameter_um=1.0, centroid_px=(420.0, 250.0),
                           eccentricity=0.0, solidity=1.0, edge_touching=False,
                           source=MeasurementSource.MANUAL, polygon=_poly(added.astype(bool)))
    grown = edits.hull_with(_poly(traced), [pore], _poly(tube), hull.shape)
    assert grown[250, 420]
    # a convex hull of the traced plate would not change the cut side; what must
    # not happen is the cut side falling back to the chord
    assert grown[140:360, CUT_X + 8:CUT_X + 30].mean() > 0.97
    assert grown[:, :CUT_X - 5].sum() == 0


@pytest.mark.parametrize("model, expected", [("traced", True),
                                             ("Builder V1", False), ("Arya 1", False)])
def test_which_models_follow_the_cut_edge(model, expected):
    from phloemetry.core.strategy import get_strategy
    params = AnalysisParams(strategy=DetectionStrategyName.MODEL, model_name=_model(model))
    strat = get_strategy(params)
    assert strat.follows_cut_edge(params) is expected
    params.segmentation.follow_cut_edge = False
    assert strat.follows_cut_edge(params) is False


def test_hull_plate_of_a_model_with_and_without_the_option():
    from phloemetry.core.strategy import get_strategy
    gray, hull, tube, pores = _scene()
    params = AnalysisParams(strategy=DetectionStrategyName.MODEL, model_name=_model("traced"))
    strat = get_strategy(params)
    assert strat.hull_plate(gray, tube, pores, CAL, params).sum() > 1.1 * hull.sum()
    params.segmentation.follow_cut_edge = False
    assert np.array_equal(strat.hull_plate(gray, tube, pores, CAL, params), hull)
    v1 = AnalysisParams(strategy=DetectionStrategyName.MODEL, model_name=_model("Builder V1"))
    assert np.array_equal(get_strategy(v1).hull_plate(gray, tube, pores, CAL, v1), hull)


# ---- The tube of a cut plate ------------------------------------------------ #

def _tracing():
    """A model that follows the edge of a cut plate."""
    from phloemetry.core.strategy import get_strategy
    params = AnalysisParams(strategy=DetectionStrategyName.MODEL, model_name=_model("traced"))
    return get_strategy(params), params


def _disc(radius=200):
    yy, xx = np.mgrid[:500, :500]
    return np.hypot(xx - 250, yy - 250) <= radius


def _bounds(params):
    return tuple(a / CAL.area_um2_per_px2 for a in params.segmentation.tube_area_bounds_um2())


def test_cut_end_reports_the_lumen_behind_it():
    gray, hull, tube, pores = _scene()
    found = cut_edge.find_cut_end(gray, hull, tube, pores, CAL)
    assert found.plate is not None and found.lumen is not None
    assert found.lumen[250, 120]                      # the open cell left of the cut
    assert not (found.lumen & ~_disc()).any()         # not the ground outside the wall
    assert found.lumen[:, CUT_X + 4:].sum() == 0
    whole = cut_edge.find_cut_end(*_scene(cut=False), CAL)
    assert whole.plate is None and whole.lumen is None


def test_tube_is_completed_from_the_lumen_behind_the_cut():
    # The tube as a region model can draw it: around the plate remnant only.
    gray, hull, tube, pores = _scene(tube_from_x=CUT_X - 8)
    _, params = _tracing()
    found = cut_edge.find_cut_end(gray, hull, tube, pores, CAL, beyond_tube=True)
    whole = cut_edge.tube_with_lumen(tube, found.plate, found.lumen, _bounds(params))
    disc = _disc()
    assert whole is not None
    assert (whole & disc).sum() / (whole | disc).sum() > 0.95
    assert segmentation.convex_hull_mask(whole).sum() <= 1.01 * whole.sum()   # a smooth outline


def test_lumen_that_is_no_cell_does_not_make_a_tube():
    _, params = _tracing()
    bounds = _bounds(params)
    tube = np.zeros((500, 500), bool)
    tube[200:300, 250:350] = True
    plate = tube.copy()
    assert cut_edge.tube_with_lumen(tube, plate, None, bounds) is None
    assert cut_edge.tube_with_lumen(tube, plate, np.zeros_like(tube), bounds) is None
    open_frame = np.zeros_like(tube)
    open_frame[200:300, 0:250] = True                 # runs to the image border
    assert cut_edge.tube_with_lumen(tube, plate, open_frame, bounds) is None
    corridor = np.zeros_like(tube)                    # a second cell through a gap in a wall
    corridor[240:260, 100:250] = True
    corridor[60:240, 100:120] = True
    assert cut_edge.tube_with_lumen(tube, plate, corridor, bounds) is None
    beside = np.zeros_like(tube)
    beside[200:300, 150:250] = True
    assert cut_edge.tube_with_lumen(tube, plate, beside, bounds) is not None
    assert cut_edge.tube_with_lumen(tube, plate, beside, (0.0, 15000.0)) is None   # too large


def test_model_completes_the_tube_only_for_a_cut_plate():
    strat, params = _tracing()
    gray, _, tube, pores = _scene(tube_from_x=CUT_X - 8)
    plate, wider = strat.hull_plate_and_tube(gray, tube, pores, CAL, params)
    disc = _disc()
    assert (wider & disc).sum() / (wider | disc).sum() > 0.95
    assert not (plate & ~wider).any()
    # another tube in the frame keeps its ground
    other = np.zeros_like(tube)
    other[150:350, 60:140] = True
    _, beside = strat.hull_plate_and_tube(gray, tube, pores, CAL, params, [other])
    assert not (beside & other).any() and not (tube & ~beside).any()
    # a plate that spans its tube has no cut end: the tube stays as drawn
    gray2, hull2, tube2, pores2 = _scene(cut=False)
    plate2, same = strat.hull_plate_and_tube(gray2, tube2, pores2, CAL, params)
    assert np.array_equal(same, tube2) and np.array_equal(plate2, hull2)
    params.segmentation.follow_cut_edge = False
    _, off = strat.hull_plate_and_tube(gray, tube, pores, CAL, params)
    assert np.array_equal(off, tube)


def test_pores_found_again_must_join_the_plate():
    from phloemetry.core.strategy import cut_edge_pores
    first = np.zeros((200, 300), np.int32)
    labels = np.zeros((200, 300), np.int32)
    n = 0
    for cx in (100, 124, 148):                        # the plate's pores
        for cy in (60, 84, 108):
            n += 1
            cv2.circle(labels, (cx, cy), 7, n, -1)
    first[:] = labels
    plate = segmentation.convex_hull_mask(first > 0)
    cv2.circle(labels, (124, 132), 7, 10, -1)         # the next row, cut off by the first tube
    cv2.circle(labels, (124, 156), 7, 11, -1)         # and the row after it
    cv2.circle(labels, (260, 84), 7, 12, -1)          # across the open lumen
    kept = cut_edge_pores(labels, plate, first)
    assert set(np.unique(kept)) == set(range(12))     # 0 and pores 1 to 11
    assert np.array_equal(kept > 0, (labels > 0) & (labels != 12))


def test_detection_finds_the_pores_again_in_the_completed_tube(monkeypatch):
    from phloemetry.core import pores as pore_ops
    from phloemetry.core.strategy import Evidence
    strat, params = _tracing()
    gray, _, tube, pores = _scene(tube_from_x=CUT_X - 8)
    yy = np.mgrid[:500, :500][0]
    short = tube & (yy <= 330)                        # leaves the lowest rows of pores out
    ev = Evidence(pre=gray, pore_prob=pores.astype(np.float32), gray=gray)
    monkeypatch.setattr(strat, "find_tubes", lambda *a, **k: [short.copy()])
    before = pore_ops.pores_from_probability(ev.pore_prob, short, CAL, strat.pore_params(params))
    det = strat.detect_from_evidence(ev, CAL, params).plates[0]
    assert (det.tube_mask & ~short).sum() > 0.5 * short.sum()
    assert len(np.unique(det.pore_labels)) > len(np.unique(before))
    assert det.pore_labels[360, 306] > 0 and det.plate_mask[360, 306]
    assert not (det.plate_mask & ~det.tube_mask).any()
    params.segmentation.follow_cut_edge = False
    plain = strat.detect_from_evidence(ev, CAL, params).plates[0]
    assert np.array_equal(plain.tube_mask, short)
    assert np.array_equal(plain.pore_labels > 0, before > 0)


# ---- The cut-out that a hull spans ------------------------------------------ #

def _bitten(notch=LUMEN, plate=PLATE):
    """A plate that fills its tube, with a slot from the left wall to the middle
    of the pore field. The pore hull spans the slot."""
    h = w = 500
    yy, xx = np.mgrid[:h, :w]
    r = np.hypot(xx - 250, yy - 250)
    tube = r <= 200
    gray = np.full((h, w), LUMEN, np.float32)
    gray[(r > 200) & (r <= 215)] = WALL
    gray[tube] = plate
    slot = tube & (xx < 250) & (np.abs(yy - 250) < 70)
    gray[slot] = notch
    pores = np.zeros((h, w), np.uint8)
    for cy in range(80, 430, 28):
        for cx in range(90, 430, 28):
            if np.hypot(cx - 250, cy - 250) < 178 and not slot[cy - 16:cy + 17, cx - 16:cx + 17].any():
                cv2.circle(pores, (cx, cy), 7, 1, -1)
    pores = pores.astype(bool)
    gray[pores] = PORE
    rng = np.random.default_rng(5)
    gray = np.clip(cv2.GaussianBlur(gray, (0, 0), 1.0) + rng.normal(0, 3, gray.shape), 0, 255)
    hull = segmentation.convex_hull_mask(pores) & tube
    return gray.astype(np.uint8), hull, tube, pores, slot


def test_open_lumen_inside_the_hull_is_cut_out_of_the_plate():
    gray, hull, tube, pores, slot = _bitten()
    spanned = slot & hull
    assert spanned.sum() > 0.1 * hull.sum()           # the hull chords across the slot
    found = cut_edge.find_cut_end(gray, hull, tube, pores, CAL)
    assert found.plate is not None and found.cut_out is not None
    assert (found.plate & spanned).sum() < 0.1 * spanned.sum()
    assert (found.cut_out & spanned).sum() > 0.85 * spanned.sum()
    assert not (pores & ~found.plate).any()           # every pore is still on the plate
    assert not (found.plate & ~hull).any() or found.plate.sum() < 1.05 * hull.sum()
    assert found.lumen is not None and found.lumen[250, 150]
    # the same outline on the Adjust Tube route
    assert np.array_equal(cut_edge.trace_cut_end(gray, hull, tube, pores, CAL), found.plate)


def test_material_lying_over_the_plate_is_not_cut_out():
    # The same slot, bright: debris or a flap of wall over the plate.
    gray, hull, tube, pores, slot = _bitten(notch=235)
    found = cut_edge.find_cut_end(gray, hull, tube, pores, CAL)
    assert found.cut_out is None
    plate = hull if found.plate is None else found.plate
    assert (plate & slot & hull).sum() > 0.95 * (slot & hull).sum()


def test_cut_out_is_not_looked_for_on_a_faint_plate():
    # Plate material only a little brighter than the pores: a pore-free bar of
    # plate and open lumen cannot be told apart, so the hull stays.
    faint = PORE + int(cut_edge.MIN_CARVE_CONTRAST) - 8
    gray, hull, tube, pores, slot = _bitten(plate=faint)
    found = cut_edge.find_cut_end(gray, hull, tube, pores, CAL)
    assert found.cut_out is None
    plate = hull if found.plate is None else found.plate
    assert (plate & slot & hull).sum() > 0.95 * (slot & hull).sum()


def test_detections_across_the_open_lumen_do_not_stretch_the_plate():
    gray, _, tube, pores = _scene()
    stray = np.zeros(pores.shape, np.uint8)
    for cy in (236, 264):
        cv2.circle(stray, (100, cy), 7, 1, -1)        # two false pores in the open cell
    both = pores | stray.astype(bool)
    hull = segmentation.convex_hull_mask(both) & tube
    assert hull[250, 150]                             # the hull runs across the lumen
    found = cut_edge.find_cut_end(gray, hull, tube, both, CAL)
    assert found.plate is not None
    assert found.plate[:, :CUT_X - 6].sum() == 0
    assert not (pores & ~found.plate).any()


def test_a_lone_far_detection_does_not_stretch_the_plate():
    # No lumen on the way: plate material everywhere, one detection far from the field.
    gray, _, tube, pores = _scene()
    yy, xx = np.mgrid[:500, :500]
    gray = gray.copy()
    gray[tube & (xx < CUT_X + 4)] = PLATE
    speck = np.zeros(pores.shape, np.uint8)
    cv2.circle(speck, (80, 250), 5, 1, -1)
    both = pores | speck.astype(bool)
    hull = segmentation.convex_hull_mask(both) & tube
    found = cut_edge.find_cut_end(gray, hull, tube, both, CAL)
    assert found.plate is not None
    assert found.plate[:, :200].sum() == 0
    assert not (pores & ~found.plate).any()


# ---- Where the outline of a plate is a cut end ------------------------------ #

def test_cut_end_is_found_on_the_outline_of_a_cut_plate():
    gray, hull, tube, pores = _scene()
    traced = cut_edge.trace_cut_end(gray, hull, tube, pores, CAL)
    yy, xx = np.mgrid[:500, :500]
    drawn = tube & (xx >= CUT_X)                      # the same plate drawn by hand
    for plate in (traced, drawn):
        edges = cut_edge.cut_edges(gray, plate, tube, pores, CAL)
        assert edges
        pts = np.array([p for e in edges for p in e])
        assert np.abs(pts[:, 0] - CUT_X).max() <= 8   # the cut side only
        assert np.ptp(pts[:, 1]) * UM >= cut_edge.LUMEN_BORDER_UM


def test_plate_that_spans_its_tube_has_no_cut_end():
    gray, hull, tube, pores = _scene(cut=False)
    assert cut_edge.cut_edges(gray, hull, tube, pores, CAL) == []


@pytest.mark.parametrize("model, expected", [("Arya 1", True), ("traced", True),
                                             ("Builder V1", False)])
def test_which_settings_look_for_a_cut_end(model, expected):
    from phloemetry.core.pipeline import looks_for_cut_ends
    params = AnalysisParams(strategy=DetectionStrategyName.MODEL, model_name=_model(model))
    assert looks_for_cut_ends(params) is expected
    params.segmentation.follow_cut_edge = False
    assert looks_for_cut_ends(params) is False
    assert looks_for_cut_ends(AnalysisParams(strategy=DetectionStrategyName.CLASSICAL)) is False


def test_cut_end_of_a_measured_plate():
    from phloemetry.core.pipeline import find_plate_cut_edges
    from phloemetry.core.schema import PlateMeasurement
    gray, hull, tube, pores = _scene()
    traced = cut_edge.trace_cut_end(gray, hull, tube, pores, CAL)
    plate = PlateMeasurement(id=1, area_um2=1.0, perimeter_um=1.0, centroid_px=(250.0, 250.0),
                             polygon=_poly(traced))
    assert plate.cut_edges == []
    n, labels = cv2.connectedComponents(pores.astype(np.uint8))
    measured = [PoreMeasurement(id=i, area_um2=1.0, area_px=100, perimeter_um=1.0,
                                equivalent_diameter_um=1.0, centroid_px=(0.0, 0.0),
                                eccentricity=0.0, solidity=1.0, edge_touching=False,
                                polygon=_poly(labels == i)) for i in range(1, n)]
    arya = AnalysisParams(strategy=DetectionStrategyName.MODEL, model_name=_model("Arya 1"))
    edges = find_plate_cut_edges(gray, plate, _poly(tube), measured, CAL, arya)
    assert edges and all(len(e) >= 2 for e in edges)
    v1 = AnalysisParams(strategy=DetectionStrategyName.MODEL, model_name=_model("Builder V1"))
    assert find_plate_cut_edges(gray, plate, _poly(tube), measured, CAL, v1) == []
    assert find_plate_cut_edges(None, plate, _poly(tube), measured, CAL, arya) == []


# ---- The cut end in the estimate, the window and the exported overlay -------- #

def _cut_result(model="Arya 1"):
    """The cut plate of ``_scene`` as an analysis result, cut-through estimate on."""
    from phloemetry.core import stats as stats_ops
    from phloemetry.core.schema import (ConductivityParams, ImageAnalysisResult,
                                        PlateMeasurement, TubeMeasurement)
    gray, hull, tube, pores = _scene()
    traced = cut_edge.trace_cut_end(gray, hull, tube, pores, CAL)
    n, labels = cv2.connectedComponents(pores.astype(np.uint8))
    measured = [PoreMeasurement(id=i, area_um2=154 * UM ** 2, area_px=154, perimeter_um=44 * UM,
                                equivalent_diameter_um=14 * UM,
                                centroid_px=tuple(map(float, np.argwhere(labels == i).mean(0)[::-1])),
                                eccentricity=0.0, solidity=1.0, edge_touching=False, plate_id=1,
                                polygon=_poly(labels == i)) for i in range(1, n)]
    plate = PlateMeasurement(id=1, area_um2=float(traced.sum()) * UM ** 2, perimeter_um=1.0,
                             centroid_px=(300.0, 250.0), polygon=_poly(traced), tube_id=1,
                             pore_ids=[p.id for p in measured],
                             stats=stats_ops.compute_pore_stats(measured))
    tube_m = TubeMeasurement(id=1, area_um2=float(tube.sum()) * UM ** 2, perimeter_um=1.0,
                             equivalent_diameter_um=400 * UM, centroid_px=(250.0, 250.0),
                             polygon=_poly(tube))
    params = AnalysisParams(strategy=DetectionStrategyName.MODEL,
                            model_name=_model(model),
                            conductivity=ConductivityParams(reconstruct_partial=True))
    result = ImageAnalysisResult(
        image_path="synthetic.tif", image_width=500, image_height=500, calibration=CAL,
        params=params, tubes=[tube_m], plates=[plate], pores=measured,
        image_stats=stats_ops.compute_pore_stats(measured))
    return gray, tube, result


def test_a_found_cut_end_gives_the_cut_plate_an_estimate():
    from phloemetry.core import pipeline
    gray, tube, result = _cut_result()
    plate, shape = result.plates[0], (500, 500)
    args = (plate, result.tubes[0].polygon, result.pores, shape, UM, result.params)
    refused = pipeline.compute_plate_reconstruction(*args)
    assert refused is not None and not refused.ok     # just over half the tube is plate
    plate.cut_edges = pipeline.find_plate_cut_edges(
        gray, plate, result.tubes[0].polygon, result.pores, CAL, result.params)
    assert plate.cut_edges
    rec = pipeline.compute_plate_reconstruction(*args)
    assert rec.ok
    # the intact plate is the pore hull of the same plate before the cut
    intact = float(_scene(cut=False)[1].sum()) * UM ** 2
    assert rec.reconstructed_area_um2 == pytest.approx(intact, rel=0.10)
    assert rec.reconstructed_area_um2 > 1.5 * plate.area_um2
    # the field is saved with the result and read back
    from phloemetry.core.schema import ImageAnalysisResult
    again = ImageAnalysisResult.model_validate_json(result.model_dump_json())
    assert len(again.plates[0].cut_edges) == len(plate.cut_edges)


def test_exported_overlay_draws_the_cut_end():
    from phloemetry.core import pipeline
    from phloemetry.core.overlay import COLOR_ESTIMATE, render_overlay
    gray, _, result = _cut_result()
    plate = result.plates[0]
    plate.cut_edges = pipeline.find_plate_cut_edges(
        gray, plate, result.tubes[0].polygon, result.pores, CAL, result.params)
    kw = dict(show_tubes=False, show_plates=False, show_pores=False, show_labels=False)
    without = render_overlay(gray, result, **kw)
    drawn = render_overlay(gray, result, show_reconstruction=True, **kw)
    changed = np.any(drawn != without, axis=2)
    assert changed[200:300, CUT_X - 6:CUT_X + 7].any()
    assert not changed[:, CUT_X + 40:].any()
    assert tuple(int(v) for v in drawn[250, CUT_X][::-1]) in (COLOR_ESTIMATE, COLOR_ESTIMATE[::-1])


@pytest.fixture
def app():
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def test_window_finds_the_cut_end_again_when_the_plate_is_redrawn(app, tmp_path, monkeypatch):
    from phloemetry.core import appconfig
    from phloemetry.core.imageio import LoadedImage
    monkeypatch.setattr(appconfig, "CONFIG_DIR", tmp_path)
    monkeypatch.setattr(appconfig, "PREFS_FILE", tmp_path / "prefs.json")
    monkeypatch.setattr(appconfig, "PROJECTS_FILE", tmp_path / "projects.json")
    from phloemetry.ui.main_window import MainWindow
    gray, tube, result = _cut_result()
    w = MainWindow()
    w.loaded = LoadedImage(path="synthetic.tif", gray=gray, sha1="d" * 40, databar_height=0)
    w.calibration = CAL
    w.canvas.set_image(gray)
    w.result = result
    w.canvas.show_reconstruction = True
    w._recompute_derived()
    plate = w.result.plates[0]
    assert plate.cut_edges and plate.reconstruction.ok
    # a plate redrawn to span the tube has no cut end left
    plate.polygon = _poly(tube)
    w._recompute_derived()
    assert plate.cut_edges == []
    # with the option off nothing is looked for
    plate.polygon = _poly(cut_edge.trace_cut_end(*_scene(), CAL))
    w.result.params.segmentation.follow_cut_edge = False
    w._recompute_derived()
    assert plate.cut_edges == []
