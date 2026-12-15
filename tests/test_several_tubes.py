"""Several sieve tubes in one image: detection, the result taken apart by
tube, the exports, and the editing rules the main window applies."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
import pytest

from phloemetry.core import export, tubes as tube_ops
from phloemetry.core.imageio import LoadedImage
from phloemetry.core.pipeline import analyze_array
from phloemetry.core.schema import (
    AnalysisParams,
    Calibration,
    CalibrationSource,
    DetectionStrategyName,
)
from phloemetry.core.strategy import ModelStrategy

SHAPE = (300, 520)
LEFT, RIGHT = (140, 150, 78), (370, 150, 92)        # (cx, cy, r) of the two tubes
CAL = Calibration(um_per_px_x=0.1, um_per_px_y=0.1, source=CalibrationSource.MANUAL_ENTRY)
LEARNED = {"regions": "x", "plate": "pore_hull", "tube": "learned"}


def _disc(cx, cy, r):
    yy, xx = np.mgrid[0:SHAPE[0], 0:SHAPE[1]]
    return (xx - cx) ** 2 + (yy - cy) ** 2 <= r ** 2


def _pores(cx, cy, n=7, r=7, step=26):
    """A compact field of ``n`` pores around (cx, cy)."""
    spots = [(0, 0), (step, 0), (-step, 0), (0, step), (0, -step), (step, step), (-step, -step),
             (step, -step), (-step, step)][:n]
    m = np.zeros(SHAPE, np.float32)
    for dx, dy in spots:
        m[_disc(cx + dx, cy + dy, r)] = 1.0
    return m


def _gray():
    """Thin bright walls round both tubes on mid-grey; nothing touches the border."""
    g = np.full(SHAPE, 90, np.uint8)
    for cx, cy, r in (LEFT, RIGHT):
        cv2.circle(g, (cx, cy), r + 2, 220, 4)
    return g


def _gray_with_pores():
    """The same frame with the pores as dark holes, for the classical detector
    the main window re-detects with when a region is redrawn."""
    g = _gray()
    g[_scene()[2] > 0] = 15
    return cv2.GaussianBlur(g, (0, 0), 1.0)


class _Pores:
    n_channels = 1

    def __init__(self, prob):
        self.prob = prob

    def predict(self, g):
        return self.prob


class _Regions:                                     # [plate, tube], as a region model's card says
    n_channels = 2

    def __init__(self, plate, tube):
        self.maps = np.stack([plate.astype(np.float32), tube.astype(np.float32)])

    def predict_all(self, g):
        return self.maps


def _strategy(pores, plate, tube):
    return ModelStrategy(predictor=_Pores(pores), region_predictor=_Regions(plate, tube),
                         region_channels=("plate", "tube"), profile=LEARNED)


def _params(single=True):
    p = AnalysisParams(strategy=DetectionStrategyName.MODEL)
    p.segmentation.single_tube = single
    return p


def _scene():
    left, right = _disc(*LEFT), _disc(*RIGHT)
    pores = np.maximum(_pores(LEFT[0], LEFT[1], n=5), _pores(RIGHT[0], RIGHT[1], n=9))
    plate = _disc(LEFT[0], LEFT[1], 45) | _disc(RIGHT[0], RIGHT[1], 55)
    return left, right, pores, plate


# --------------------------------------------------------------------------- #
# detection
# --------------------------------------------------------------------------- #
def test_one_tube_by_default_and_every_tube_when_asked():
    left, right, pores, plate = _scene()
    strat = _strategy(pores, plate, left | right)

    one = strat.detect(_gray(), CAL, _params(single=True))
    assert len(one.plates) == 1
    assert (one.plates[0].tube_mask & right).sum() > 0.95 * right.sum()   # larger, central plate

    both = strat.detect(_gray(), CAL, _params(single=False))
    assert len(both.plates) == 2
    first, second = both.plates
    assert np.array_equal(first.tube_mask, one.plates[0].tube_mask)       # same main tube
    assert (second.tube_mask & left).sum() > 0.95 * left.sum()
    assert not (first.tube_mask & second.tube_mask).any()                  # tubes never overlap
    assert first.pore_labels.max() == 9 and second.pore_labels.max() == 5
    for det in both.plates:                                                # containment
        assert not (det.plate_mask & ~det.tube_mask).any()
        assert not ((det.pore_labels > 0) & ~det.tube_mask).any()


def test_a_tube_mask_painted_over_two_plates_is_divided_between_them():
    """The region model sometimes joins neighbours across their shared wall.
    Two plates under one tube mask are two tubes; the cut falls between them."""
    left, right, pores, plate = _scene()
    bridge = np.zeros(SHAPE, bool)
    bridge[120:180, 200:300] = True
    merged = left | right | bridge
    assert cv2.connectedComponents(merged.astype(np.uint8))[0] == 2        # one blob
    strat = _strategy(pores, plate, merged)

    main = strat.detect(_gray(), CAL, _params()).plates[0]
    assert (main.tube_mask & right).sum() > 0.95 * right.sum()
    assert (main.tube_mask & left).sum() < 0.05 * left.sum()
    assert main.pore_labels.max() == 9

    both = strat.detect(_gray(), CAL, _params(single=False))
    assert len(both.plates) == 2
    assert (both.plates[1].tube_mask & left).sum() > 0.95 * left.sum()


def test_one_plate_in_two_pieces_does_not_divide_its_tube():
    """A fragment of the plate channel is not a second plate: too small, or no pores."""
    left, right, pores, plate = _scene()
    pores = _pores(RIGHT[0], RIGHT[1], n=9)
    plate = _disc(RIGHT[0], RIGHT[1], 45) | _disc(RIGHT[0] + 70, RIGHT[1] - 40, 12)
    det = _strategy(pores, plate, right).detect(_gray(), CAL, _params(single=False))
    assert len(det.plates) == 1
    assert (det.plates[0].tube_mask & right).sum() > 0.95 * right.sum()


def test_a_further_tube_needs_a_plate_and_an_outline_inside_the_frame():
    left, right, pores, plate = _scene()
    right_only_plate = _disc(RIGHT[0], RIGHT[1], 55)

    # Marked by the region model but with too few pores: not a plate.
    few = np.maximum(_pores(LEFT[0], LEFT[1], n=3), _pores(RIGHT[0], RIGHT[1], n=9))
    assert len(_strategy(few, plate, left | right).detect(
        _gray(), CAL, _params(single=False)).plates) == 1

    # Pores in a second cell the region model did not mark: a closed bright
    # wall round them is outline enough...
    det = _strategy(pores, right_only_plate, right).detect(_gray(), CAL, _params(single=False))
    assert len(det.plates) == 2
    assert (det.plates[1].tube_mask & left).sum() > 0.9 * left.sum()
    # ...but without that wall the hull of the pores would be a guess, and is not taken.
    flat = np.full(SHAPE, 90, np.uint8)
    cv2.circle(flat, (RIGHT[0], RIGHT[1]), RIGHT[2] + 2, 220, 4)
    det = _strategy(pores, right_only_plate, right).detect(flat, CAL, _params(single=False))
    assert len(det.plates) == 1

    # A second tube cut by the image border cannot be measured, so it is left out.
    edge = _disc(40, 150, 78)
    edge_pores = np.maximum(_pores(45, 150, n=5), _pores(RIGHT[0], RIGHT[1], n=9))
    det = _strategy(edge_pores, right_only_plate | _disc(45, 150, 40), edge | right).detect(
        _gray(), CAL, _params(single=False))
    assert len(det.plates) == 1


def test_the_main_tube_is_the_one_with_the_largest_central_plate():
    """A plate the pore network barely detects still wins as a region, where
    ranking by pore field would have taken the neighbour."""
    left, right, _, plate = _scene()
    pores = np.maximum(_pores(LEFT[0], LEFT[1], n=9), _pores(RIGHT[0], RIGHT[1], n=2))
    strat = _strategy(pores, plate, left | right)
    main = strat.detect(_gray(), CAL, _params()).plates[0]
    assert (main.tube_mask & right).sum() > 0.95 * right.sum()

    # The guard: a small marked plate does not outrank a large pore field that
    # the region model left unmarked.
    big_field = np.maximum(_pores(LEFT[0], LEFT[1], n=9, step=30), _pores(RIGHT[0], RIGHT[1], n=2))
    small_plate = _disc(RIGHT[0], RIGHT[1], 22)
    main = _strategy(big_field, small_plate, right).detect(_gray(), CAL, _params()).plates[0]
    assert (main.tube_mask & (big_field > 0) & left).sum() == ((big_field > 0) & left).sum()
    assert (main.tube_mask & right).sum() < 0.05 * right.sum()


def test_pore_fields_are_ranked_and_the_first_is_the_old_largest_cluster():
    from phloemetry.core import segmentation
    pores = np.maximum(_pores(LEFT[0], LEFT[1], n=5), _pores(RIGHT[0], RIGHT[1], n=9)) > 0
    fields = segmentation.pore_fields(pores, CAL, bridge_um=1.5)
    assert len(fields) == 2
    assert (fields[0] & _disc(*RIGHT)).sum() == fields[0].sum()
    assert np.array_equal(fields[0], segmentation.largest_pore_cluster(pores, CAL, 1.5))
    assert not (fields[0] & fields[1]).any()
    assert segmentation.pore_fields(np.zeros(SHAPE, bool), CAL, 1.5) == []


# --------------------------------------------------------------------------- #
# the result, taken apart by tube
# --------------------------------------------------------------------------- #
@pytest.fixture
def two_tube_result(monkeypatch):
    left, right, pores, plate = _scene()
    strat = _strategy(pores, plate, left | right)
    params = _params(single=False)
    params.conductivity.enabled = True
    params.conductivity.sieve_element_length_um = 150.0
    params.conductivity.plate_thickness_um = 0.5
    loaded = LoadedImage(path="two_tubes.tif", gray=_gray(), sha1="t" * 40, databar_height=0)
    with monkeypatch.context() as m:        # only this analysis uses the stand-in networks
        m.setattr("phloemetry.core.pipeline.get_strategy", lambda params: strat)
        return analyze_array(loaded, CAL, params)


def test_pipeline_links_each_pore_to_its_plate_and_each_plate_to_its_tube(two_tube_result):
    r = two_tube_result
    assert [t.id for t in r.tubes] == [1, 2] and [pl.tube_id for pl in r.plates] == [1, 2]
    assert [pl.stats.count for pl in r.plates] == [9, 5]
    assert len({p.id for p in r.pores}) == len(r.pores) == 14
    assert r.image_stats.count == 14
    ks = [pl.conductivity_k_um2 for pl in r.plates]
    assert all(k is not None and k > 0 for k in ks) and ks[0] != ks[1]


def test_tube_views_split_a_result_and_leave_a_single_tube_result_alone(
        two_tube_result, loaded_from_synthetic, synthetic_calibration):
    single = analyze_array(loaded_from_synthetic, synthetic_calibration)
    assert tube_ops.tube_views(single) == [single] and tube_ops.tube_views(single)[0] is single
    assert not tube_ops.has_several_tubes(single)

    views = tube_ops.tube_views(two_tube_result)
    assert [tube_ops.view_tube_id(v) for v in views] == [1, 2]
    assert [v.image_stats.count for v in views] == [9, 5]
    assert [len(v.plates) for v in views] == [1, 1]
    assert all(p.plate_id == v.plates[0].id for v in views for p in v.pores)
    assert len(two_tube_result.pores) == 14                     # the result itself is untouched


def test_exports_give_one_row_per_tube_and_never_add_k_across_tubes(two_tube_result, tmp_path):
    r = two_tube_result
    df = export.project_summary_df([r])
    assert list(df.columns) == ["ImageID", export.TUBE_COL] + export._IMG_COLS[1:]
    assert list(df[export.TUBE_COL]) == [1, 2] and list(df["Number of Pores"]) == [9, 5]
    for row, pl, t in zip(df.to_dict("records"), r.plates, r.tubes):
        assert row["Conductivity k (µm²)"] == pytest.approx(pl.conductivity_k_um2, abs=1e-4)
        assert row["Tube Area (µm²)"] == pytest.approx(t.area_um2, abs=1e-3)
        assert row["Plate Area (µm²)"] == pytest.approx(pl.area_um2, abs=1e-3)

    sheet = export.image_sheet_df(r)
    assert len(sheet) == 14 and list(sheet[export.TUBE_COL]) == [1] * 9 + [2] * 5
    assert sheet["ImageID"].tolist().count("two_tubes.tif") == 2          # one summary row per tube

    batch = export.aggregate_batch([r])
    assert list(batch["tube_id"]) == [1, 2] and list(batch["n_tubes"]) == [2, 2]
    assert list(batch["n_pores"]) == [9, 5]

    export.export_project_excel([r], tmp_path / "p.xlsx")
    export.export_single_image_pdf(r, tmp_path / "one.pdf")
    export.export_project_pdf([r], tmp_path / "p.pdf")
    paths = export.export_all(r, _gray(), tmp_path, stem="two")
    assert all(p.exists() for p in paths.values())


def test_a_mixed_export_names_the_tube_on_every_row(two_tube_result, loaded_from_synthetic,
                                                     synthetic_calibration):
    single = analyze_array(loaded_from_synthetic, synthetic_calibration)
    only = export.project_summary_df([single])
    assert list(only.columns) == export._IMG_COLS                # unchanged without several tubes
    assert "tube_id" not in export.aggregate_batch([single]).columns

    mixed = export.project_summary_df([single, two_tube_result])
    assert list(mixed[export.TUBE_COL]) == [single.tubes[0].id, 1, 2]
    assert list(export.aggregate_batch([single, two_tube_result])["tube_id"]) == [single.tubes[0].id, 1, 2]


def test_editing_helpers_find_remove_and_keep_tubes_apart(two_tube_result):
    r = two_tube_result.model_copy(deep=True)
    assert tube_ops.tube_at(r, (RIGHT[0], RIGHT[1])) == 1
    assert tube_ops.tube_at(r, (LEFT[0], LEFT[1])) == 2
    assert tube_ops.tube_at(r, (5, 5)) is None

    redraw = [(LEFT[0] - 70, LEFT[1] - 70), (LEFT[0] + 70, LEFT[1] - 70),
              (LEFT[0] + 70, LEFT[1] + 70), (LEFT[0] - 70, LEFT[1] + 70)]
    assert tube_ops.tube_overlapping(r, redraw, SHAPE) == 2
    elsewhere = [(5, 5), (40, 5), (40, 40), (5, 40)]
    assert tube_ops.tube_overlapping(r, elsewhere, SHAPE) is None
    assert not (tube_ops.other_tubes_mask(r, 2, SHAPE) & _disc(LEFT[0], LEFT[1], 60)).any()

    assert tube_ops.remove_tube(r, 2) == 5
    assert [t.id for t in r.tubes] == [1] and [pl.id for pl in r.plates] == [1]
    assert len(r.pores) == 9 and tube_ops.tube_views(r) == [r]


# --------------------------------------------------------------------------- #
# the main window's editing rules
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def qapp():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


@pytest.fixture
def window(qapp, two_tube_result, tmp_path, monkeypatch):
    from phloemetry.core import appconfig
    monkeypatch.setattr(appconfig, "CONFIG_DIR", tmp_path)
    monkeypatch.setattr(appconfig, "PREFS_FILE", tmp_path / "prefs.json")
    monkeypatch.setattr(appconfig, "PROJECTS_FILE", tmp_path / "projects.json")
    from phloemetry.ui.main_window import MainWindow
    w = MainWindow()
    w.loaded = LoadedImage(path="two_tubes.tif", gray=_gray_with_pores(), sha1="t" * 40,
                           databar_height=0)
    w.calibration = CAL
    w.canvas.set_image(_gray_with_pores())
    w.result = two_tube_result.model_copy(deep=True)
    w._recompute_derived()
    return w


def _square(cx, cy, half):
    return [(cx - half, cy - half), (cx + half, cy - half), (cx + half, cy + half), (cx - half, cy + half)]


def test_results_panel_shows_each_tube_on_its_own(window):
    text = window.results_panel.summary.text()
    assert "SIEVE TUBE 1" in text and "SIEVE TUBE 2" in text and "PORES OF TUBE 2" in text
    assert window.results_panel.table.columnCount() == 5
    assert window.results_panel.table.item(13, 4).text() == "2"


def test_redrawing_one_tube_leaves_the_other_alone(window):
    before = [p.model_copy() for p in window.result.pores if p.plate_id == 1]
    window._set_tube(_square(LEFT[0], LEFT[1], 70), redetect=True)
    r = window.result
    assert [t.id for t in r.tubes] == [1, 2] and r.tubes[1].source.value == "manual"
    assert [p.id for p in r.pores if p.plate_id == 1] == [p.id for p in before]
    mine = [p for p in r.pores if p.plate_id == 2]
    assert mine and all(abs(p.centroid_px[0] - LEFT[0]) <= 70 for p in mine)
    assert len({p.id for p in r.pores}) == len(r.pores)
    assert window._active_tube_id == 2


def test_a_tube_drawn_clear_of_the_others_is_added_and_can_be_deleted(window):
    window._set_tube(_square(60, 40, 30), redetect=True)
    r = window.result
    assert [t.id for t in r.tubes] == [1, 2, 3] and [pl.tube_id for pl in r.plates] == [1, 2, 3]
    window._delete_tube(3)
    assert [t.id for t in window.result.tubes] == [1, 2]
    window._delete_tube(2)
    assert [t.id for t in window.result.tubes] == [1] and len(window.result.pores) == 9
    window.undo()
    assert [t.id for t in window.result.tubes] == [1, 2] and len(window.result.pores) == 14


def test_a_drawn_tube_is_cut_back_where_it_enters_another(window):
    # Spans the gap and reaches into tube 1: overlaps tube 2 most, so it replaces it.
    window._set_tube([(70, 90), (300, 90), (300, 210), (70, 210)], redetect=False)
    shape = window._shape()
    from phloemetry.core import measure as measure_ops
    t1 = measure_ops.polygon_to_mask(window.result.tubes[0].polygon, shape)
    t2 = measure_ops.polygon_to_mask(window.result.tubes[1].polygon, shape)
    assert (t1 & t2).sum() <= 0.01 * t2.sum()


def test_plate_and_cut_away_edits_go_to_the_tube_they_were_made_in(window):
    window._set_plate(_square(LEFT[0], LEFT[1], 40), redetect=False)
    r = window.result
    assert [pl.tube_id for pl in sorted(r.plates, key=lambda pl: pl.id)] == [1, 2]
    plate2 = next(pl for pl in r.plates if pl.tube_id == 2)
    assert plate2.source.value == "manual" and plate2.stats.count == 5
    assert next(pl for pl in r.plates if pl.tube_id == 1).stats.count == 9

    window._toggle_partial(True, tube_id=2)
    assert next(pl for pl in window.result.plates if pl.tube_id == 2).partial
    assert not next(pl for pl in window.result.plates if pl.tube_id == 1).partial
    assert window.act_partial.isChecked()
    window._active_tube_id = 1
    window._sync_partial_action()
    assert not window.act_partial.isChecked()


def test_a_drawn_plate_stays_with_its_tube_when_that_tube_is_redrawn(window):
    window._set_plate(_square(LEFT[0], LEFT[1], 40), redetect=False)
    drawn = next(pl for pl in window.result.plates if pl.tube_id == 2).polygon
    other = next(pl for pl in window.result.plates if pl.tube_id == 1).model_copy(deep=True)
    window._set_tube(_square(LEFT[0], LEFT[1], 70), redetect=True)
    mine = next(pl for pl in window.result.plates if pl.tube_id == 2)
    assert mine.source.value == "manual" and mine.polygon == drawn
    assert next(pl for pl in window.result.plates if pl.tube_id == 1).polygon == other.polygon


def test_one_tube_per_image_still_replaces_the_tube_when_redrawn(window):
    window._delete_tube(2)
    assert not window.params_panel.all_tubes.isChecked()
    window._set_tube(_square(60, 40, 30), redetect=True)       # nowhere near the old tube
    assert [t.id for t in window.result.tubes] == [1] and len(window.result.plates) == 1
    assert all(p.plate_id == 1 for p in window.result.pores)


def test_the_every_tube_option_is_model_mode_only(window):
    panel = window.params_panel
    panel.all_tubes.setChecked(True)
    panel.strategy.setCurrentIndex(panel.strategy.findData(DetectionStrategyName.CLASSICAL.value))
    assert not panel.all_tubes.isEnabled() and panel.params().segmentation.single_tube
    panel.strategy.setCurrentIndex(panel.strategy.findData(DetectionStrategyName.MODEL.value))
    assert panel.all_tubes.isEnabled() and not panel.params().segmentation.single_tube


def test_right_click_inside_a_tube_offers_that_tube_and_can_delete_it(window, monkeypatch):
    seen = {}

    def choose_last(menu):
        seen["labels"] = [a.text() for a in menu.actions() if not a.isSeparator()]
        return menu.actions()[-1]                    # "Delete this sieve tube…"

    monkeypatch.setattr(window, "_exec_menu", choose_last)
    window._on_canvas_context(5.0, 5.0)              # outside every tube: no menu
    assert "labels" not in seen
    window._on_canvas_context(float(LEFT[0]), float(LEFT[1]))
    assert seen["labels"][0] == "Sieve tube 2"
    assert [t.id for t in window.result.tubes] == [1] and len(window.result.pores) == 9


def test_canvas_numbers_the_tubes_only_when_there_are_several(window):
    from PySide6.QtWidgets import QGraphicsSimpleTextItem
    window.canvas.show_labels = False                # leave only the tube numbers
    window.canvas.render_overlays(window.result)
    texts = [it.text() for it in window.canvas._overlay_items if isinstance(it, QGraphicsSimpleTextItem)]
    assert texts == ["Tube 1", "Tube 2"]
    window._delete_tube(2)
    window.canvas.render_overlays(window.result)
    assert not [it for it in window.canvas._overlay_items if isinstance(it, QGraphicsSimpleTextItem)]


# --------------------------------------------------------------------------- #
# outline shape
# --------------------------------------------------------------------------- #
def _solidity(mask):
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cs, key=cv2.contourArea)
    return cv2.contourArea(c) / cv2.contourArea(cv2.convexHull(c))


def _ragged(disc_spec, seed=0):
    """A tube mask as a network draws it on a bad day: bitten into, with a spur."""
    cx, cy, r = disc_spec
    m = _disc(cx, cy, r)
    rng = np.random.default_rng(seed)
    for ang in rng.uniform(0, 2 * np.pi, 6):                       # inlets from the rim
        m &= ~_disc(int(cx + r * np.cos(ang)), int(cy + r * np.sin(ang)), 16)
    m[cy - 4:cy + 4, cx:cx + r + 40] = True                         # a spur through the wall
    return m


def test_regular_tube_trims_spurs_and_fills_inlets():
    from phloemetry.core import segmentation
    disc = _disc(*RIGHT)
    ragged = _ragged(RIGHT)
    assert _solidity(ragged) < 0.93
    smooth = segmentation.regular_tube(ragged, CAL)
    assert _solidity(smooth) > 0.99
    assert not smooth[RIGHT[1], RIGHT[0] + RIGHT[2] + 30]            # the spur is gone
    inter = (smooth & disc).sum()
    assert inter / (smooth | disc).sum() > 0.93                      # and it is the tube again
    # A mask the opening would erase keeps its own hull; an empty one stays empty.
    sliver = np.zeros(SHAPE, bool)
    sliver[100:110, 100:160] = True
    assert segmentation.regular_tube(sliver, CAL).sum() >= sliver.sum()
    assert not segmentation.regular_tube(np.zeros(SHAPE, bool), CAL).any()


def test_learned_tube_outlines_are_never_wiggly():
    """Whatever the region model draws, every tube handed on is convex."""
    left, right, pores, plate = _scene()
    strat = _strategy(pores, plate, _ragged(LEFT, 1) | _ragged(RIGHT, 2))
    det = strat.detect(_gray(), CAL, _params(single=False))
    assert len(det.plates) == 2
    for d, disc in zip(det.plates, (right, left)):
        assert _solidity(d.tube_mask) > 0.985
        assert (d.tube_mask & disc).sum() / (d.tube_mask | disc).sum() > 0.9
    assert not (det.plates[0].tube_mask & det.plates[1].tube_mask).any()
