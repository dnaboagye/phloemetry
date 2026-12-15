"""Partial sieve plate reconstruction (roadmap feature 2)."""

import math

import numpy as np
import pytest

from phloemetry.core.conductivity import (
    conductivity_from_plate_term,
    pore_conductance_weights,
)
from phloemetry.core.reconstruct import (
    MIN_PLATE_TUBE_COVERAGE,
    MIN_VISIBLE_FRACTION,
    _poly_area,
    gap_uniformity,
    occlude_polygon,
    pores_inside,
    reconstruct_plate,
)
from phloemetry.core.schema import PoreMeasurement

SHAPE = (400, 400)
UM_PER_PX = 0.05
CENTRE = (200.0, 200.0)


def _circle(cx, cy, r, n=72):
    return [(cx + r * math.cos(2 * math.pi * i / n),
             cy + r * math.sin(2 * math.pi * i / n)) for i in range(n)]


def _pore(i, x, y, area_um2):
    r_px = math.sqrt(area_um2 / math.pi) / UM_PER_PX
    return PoreMeasurement(
        id=i, area_um2=area_um2, area_px=area_um2 / (UM_PER_PX ** 2),
        perimeter_um=2 * math.pi * math.sqrt(area_um2 / math.pi),
        equivalent_diameter_um=2 * math.sqrt(area_um2 / math.pi),
        centroid_px=(x, y), polygon=_circle(x, y, r_px, 16))


def _grid_pores(plate_r_px, step=14, area=0.05):
    """A regular field of equal pores filling the plate."""
    out, i = [], 0
    y = CENTRE[1] - plate_r_px
    while y <= CENTRE[1] + plate_r_px:
        x = CENTRE[0] - plate_r_px
        while x <= CENTRE[0] + plate_r_px:
            if math.hypot(x - CENTRE[0], y - CENTRE[1]) < plate_r_px - 6:
                out.append(_pore(i, x, y, area))
                i += 1
            x += step
        y += step
    return out


PLATE = _circle(*CENTRE, 150)
TUBE = _circle(*CENTRE, 160)          # plate spans the tube, inset 10 px
PORES = _grid_pores(150)


# --------------------------------------------------------------------------- #
# synthetic occlusion (the validation primitive)
# --------------------------------------------------------------------------- #
def test_occlusion_removes_the_requested_area():
    full = _poly_area(PLATE)
    for frac in (0.1, 0.25, 0.5):
        kept = occlude_polygon(PLATE, frac, 0.0)
        assert _poly_area(kept) == pytest.approx(full * (1 - frac), rel=0.02)


def test_occlusion_is_direction_independent_in_area():
    full = _poly_area(PLATE)
    for a in range(6):
        kept = occlude_polygon(PLATE, 0.3, 2 * math.pi * a / 6)
        assert _poly_area(kept) == pytest.approx(full * 0.7, rel=0.02)


def test_zero_occlusion_is_a_no_op():
    assert _poly_area(occlude_polygon(PLATE, 0.0, 1.0)) == pytest.approx(_poly_area(PLATE))


def test_pores_inside_drops_the_cut_away_ones():
    kept_poly = occlude_polygon(PLATE, 0.5, 0.0)
    kept = pores_inside(PORES, kept_poly)
    assert 0 < len(kept) < len(PORES)


# --------------------------------------------------------------------------- #
# gap uniformity: does the plate span the tube?
# --------------------------------------------------------------------------- #
def test_spanning_plate_has_uniform_gap():
    assert gap_uniformity(PLATE, TUBE, CENTRE) < 2.5


def test_gap_uniformity_alone_cannot_gate_reconstruction():
    """Why the gap statistics were abandoned as gates.

    A small plate sitting concentrically in a large tube has a perfectly uniform
    gap, so uniformity reports nothing wrong even though the plate plainly does
    not span the tube. No gap statistic
    separates the cases that reconstruct accurately from those that do not;
    plate-to-tube coverage does. Uniformity is still reported, but only as
    information.
    """
    assert gap_uniformity(_circle(*CENTRE, 60), TUBE, CENTRE) < 2.5


# --------------------------------------------------------------------------- #
# reconstruction
# --------------------------------------------------------------------------- #
def _reconstruct(plate, pores, **kw):
    return reconstruct_plate(plate, TUBE, pores, SHAPE, UM_PER_PX,
                             element_length_um=269.0, plate_thickness_um=1.0, **kw)


def test_complete_plate_reconstructs_to_itself():
    res = _reconstruct(PLATE, PORES)
    assert res.ok
    assert res.visible_fraction > 0.95
    assert res.reconstructed_area_um2 == pytest.approx(
        _poly_area(PLATE) * UM_PER_PX ** 2, rel=0.15)
    # Erosion is not pixel-exact, so a thin sliver reads as missing. It must be
    # negligible against what was actually measured.
    assert res.estimated_missing_weight < 0.01 * res.observed_weight


def test_cut_plate_recovers_most_of_the_area():
    cut = occlude_polygon(PLATE, 0.20, 0.0)
    res = _reconstruct(cut, pores_inside(PORES, cut))
    assert res.ok
    truth = _poly_area(PLATE) * UM_PER_PX ** 2
    assert res.reconstructed_area_um2 == pytest.approx(truth, rel=0.15)
    assert res.observed_area_um2 < res.reconstructed_area_um2


def test_cut_plate_recovers_the_missing_conductance():
    """Uniform pores: the estimate should scale with the missing area."""
    cut = occlude_polygon(PLATE, 0.20, 0.0)
    kept = pores_inside(PORES, cut)
    res = _reconstruct(cut, kept)
    assert res.ok
    full_weight = sum(pore_conductance_weights([p.area_um2 for p in PORES], 1.0))
    assert res.observed_weight + res.estimated_missing_weight == pytest.approx(
        full_weight, rel=0.2)


def test_reconstructed_k_lands_near_the_truth():
    """Accuracy against manufactured ground truth.

    Note this synthetic uses a *uniform* pore field, where simply ignoring the
    missing part is already close, because cutting removes weight and area in the
    same proportion and k depends on their ratio. The advantage of reconstructing
    shows up on real plates, where pore size varies with radius and the lumen term
    shrinks with the under-measured area; that is established by the sweep in
    scripts/validate_reconstruction.py, not here.
    """
    cut = occlude_polygon(PLATE, 0.20, 0.0)
    res = _reconstruct(cut, pores_inside(PORES, cut))
    truth = conductivity_from_plate_term(
        sum(pore_conductance_weights([p.area_um2 for p in PORES], 1.0)),
        _poly_area(PLATE) * UM_PER_PX ** 2, 269.0)
    assert res.k_reconstructed_um2 == pytest.approx(truth, rel=0.10)


def test_refuses_when_too_little_is_visible():
    """A plate that still covers its tube, but with too much of it missing.

    The tube here is barely larger than the plate, so coverage stays above its
    floor and the visible-fraction floor is the one under test.
    """
    tube = _circle(*CENTRE, 154)
    cut = occlude_polygon(PLATE, 0.40, 0.0)
    res = reconstruct_plate(cut, tube, pores_inside(PORES, cut), SHAPE, UM_PER_PX,
                            element_length_um=269.0, plate_thickness_um=1.0)
    assert not res.ok
    assert res.k_reconstructed_um2 is None
    assert any("visible" in w for w in res.warnings)


def test_refuses_when_the_plate_barely_covers_the_tube():
    small = _circle(*CENTRE, 90)          # 90^2/160^2 = 32% of the tube
    res = _reconstruct(small, _grid_pores(90))
    assert not res.ok
    assert res.plate_tube_coverage < MIN_PLATE_TUBE_COVERAGE
    assert any("covers only" in w for w in res.warnings)


def test_refuses_when_the_plate_does_not_span_the_tube():
    small = _circle(*CENTRE, 60)
    res = _reconstruct(small, _grid_pores(60))
    assert not res.ok
    assert res.k_reconstructed_um2 is None
    assert any("sieve tube" in w for w in res.warnings)


def test_warns_between_the_coverage_floor_and_the_reliable_range():
    """0.55 to 0.70 coverage is estimated but flagged, not refused."""
    mid = _circle(*CENTRE, 128)           # 128^2/160^2 = 64% of the tube
    res = _reconstruct(mid, _grid_pores(128))
    assert MIN_PLATE_TUBE_COVERAGE <= res.plate_tube_coverage < 0.70
    assert any("covers" in w for w in res.warnings)


def test_refuses_without_a_tube():
    res = reconstruct_plate(PLATE, [], PORES, SHAPE, UM_PER_PX,
                            element_length_um=269.0, plate_thickness_um=1.0)
    assert not res.ok
    assert any("tube" in w for w in res.warnings)


def test_refusal_never_invents_a_k():
    """Every refusal path must leave k_reconstructed unset, not zero."""
    for plate, pores in ((occlude_polygon(PLATE, 0.7, 0.0), PORES),
                         (_circle(*CENTRE, 60), _grid_pores(60)),
                         ([], [])):
        res = _reconstruct(plate, pores)
        assert not res.ok and res.k_reconstructed_um2 is None


def test_measured_quantities_are_preserved_on_refusal():
    """A refusal still reports what was actually measured."""
    cut = occlude_polygon(PLATE, 0.60, 0.0)
    kept = pores_inside(PORES, cut)
    res = _reconstruct(cut, kept)
    assert res.n_pores_observed == len(kept)
    assert res.observed_weight > 0


def test_visible_fraction_falls_as_more_is_cut():
    seen = []
    for frac in (0.05, 0.15, 0.25):
        cut = occlude_polygon(PLATE, frac, 0.0)
        seen.append(_reconstruct(cut, pores_inside(PORES, cut),
                                 min_visible_fraction=0.0).visible_fraction)
    assert seen == sorted(seen, reverse=True)


def test_entrance_correction_flows_through():
    cut = occlude_polygon(PLATE, 0.20, 0.0)
    kept = pores_inside(PORES, cut)
    plain = _reconstruct(cut, kept)
    corr = _reconstruct(cut, kept, entrance_correction=True)
    assert corr.k_reconstructed_um2 < plain.k_reconstructed_um2
    assert corr.estimated_missing_weight < plain.estimated_missing_weight


def test_thresholds_are_the_calibrated_ones():
    """Guards against a silent change to thresholds set by the validation sweep."""
    assert MIN_VISIBLE_FRACTION == 0.75
    assert MIN_PLATE_TUBE_COVERAGE == 0.55


def test_reconstruction_returns_a_drawable_outline():
    """The overlay needs geometry, and a pixel-stepped contour is unusable.

    The stored outline is simplified: the raw mask contour runs to hundreds of
    vertices, which bloats the sidecar and makes a dashed stroke render solid.
    """
    cut = occlude_polygon(PLATE, 0.20, 0.0)
    res = _reconstruct(cut, pores_inside(PORES, cut))
    assert res.ok
    assert 3 <= len(res.reconstructed_polygon) <= 80
    # It must enclose more than the cut plate, or there is nothing to shade.
    assert _poly_area(res.reconstructed_polygon) > _poly_area(cut)


def test_refused_reconstruction_has_no_outline_to_draw():
    cut = occlude_polygon(PLATE, 0.60, 0.0)
    res = _reconstruct(cut, pores_inside(PORES, cut))
    assert not res.ok
    assert res.reconstructed_polygon == []


# --------------------------------------------------------------------------- #
# Reviewer overrides: a drawn intact outline, and "this plate is cut away"
# --------------------------------------------------------------------------- #
def test_drawn_intact_outline_reconstructs_without_gates():
    """Half the plate gone: the estimator refuses, the drawn outline does not."""
    from phloemetry.core.reconstruct import reconstruct_from_intact
    cut = occlude_polygon(PLATE, 0.50, 0.0)
    kept = pores_inside(PORES, cut)
    assert not _reconstruct(cut, kept).ok
    res = reconstruct_from_intact(cut, PLATE, TUBE, kept, SHAPE, UM_PER_PX,
                                  element_length_um=269.0, plate_thickness_um=1.0)
    assert res.ok
    assert 0.45 < res.visible_fraction < 0.55
    assert res.reconstructed_area_um2 == pytest.approx(_poly_area(PLATE) * UM_PER_PX ** 2, rel=0.05)
    truth = conductivity_from_plate_term(
        sum(pore_conductance_weights([p.area_um2 for p in PORES], 1.0)),
        _poly_area(PLATE) * UM_PER_PX ** 2, 269.0)
    assert res.k_reconstructed_um2 == pytest.approx(truth, rel=0.15)
    assert len(res.reconstructed_polygon) >= 3


def test_drawn_intact_outline_is_clipped_to_the_tube_and_never_smaller_than_the_plate():
    from phloemetry.core.reconstruct import reconstruct_from_intact
    huge = _circle(*CENTRE, 400)                       # far outside the tube
    res = reconstruct_from_intact(PLATE, huge, TUBE, PORES, SHAPE, UM_PER_PX,
                                  element_length_um=269.0, plate_thickness_um=1.0)
    assert res.reconstructed_area_um2 <= _poly_area(TUBE) * UM_PER_PX ** 2 * 1.02
    tiny = _circle(*CENTRE, 10)
    res = reconstruct_from_intact(PLATE, tiny, TUBE, PORES, SHAPE, UM_PER_PX,
                                  element_length_um=269.0, plate_thickness_um=1.0)
    assert res.visible_fraction == pytest.approx(1.0, abs=0.02)


def test_marking_the_plate_cut_away_relaxes_the_floor():
    """30% gone sits under the 0.75 visible floor; the reviewer's flag lifts it."""
    cut = occlude_polygon(PLATE, 0.30, 0.0)
    kept = pores_inside(PORES, cut)
    assert not _reconstruct(cut, kept).ok
    forced = _reconstruct(cut, kept, force_partial=True)
    assert forced.ok
    assert any("low-confidence" in w for w in forced.warnings)


# --------------------------------------------------------------------------- #
# bands of the unseen part in which no pore was observed
# --------------------------------------------------------------------------- #
def _disc(r, cx=200, cy=200):
    yy, xx = np.mgrid[0:SHAPE[0], 0:SHAPE[1]]
    return np.hypot(xx - cx, yy - cy) <= r


def _u_map(r=150):
    yy, xx = np.mgrid[0:SHAPE[0], 0:SHAPE[1]]
    return np.hypot(xx - 200, yy - 200) / r


def test_a_band_that_was_not_seen_takes_the_plate_wide_density():
    from phloemetry.core.reconstruct import _missing_totals
    hole = _disc(30)                                    # the whole innermost band
    observed = _disc(150) & ~hole
    pores = [p for p in PORES if not hole[int(p.centroid_px[1]), int(p.centroid_px[0])]]
    n, _w, area, unmodelled = _missing_totals(pores, observed, hole, _u_map(), [1.0] * len(pores))
    expected = hole.sum() * len(pores) / observed.sum()
    assert unmodelled == 0
    assert n == pytest.approx(expected, rel=1e-3)        # pixels on the band edge aside
    assert area == pytest.approx(n * 0.05, rel=1e-6)


def test_a_band_seen_without_pores_stays_pore_free():
    from phloemetry.core.reconstruct import _missing_totals
    left = np.zeros(SHAPE, bool)
    left[:, :200] = True
    observed, missing = _disc(150) & left, _disc(150) & ~left
    inner = [p for p in PORES if p.centroid_px[0] < 200
             and math.hypot(p.centroid_px[0] - 200, p.centroid_px[1] - 200) < 88]
    n, _w, _a, unmodelled = _missing_totals(inner, observed, missing, _u_map(), [1.0] * len(inner))
    # Bands 0.6 to 1.0 were seen on the left and hold no pore: none is assumed on the right.
    outer_right = (missing & ~_disc(90)).sum()
    assert unmodelled == pytest.approx(outer_right, rel=1e-3)
    assert n == pytest.approx(len(inner), rel=0.1)


# --------------------------------------------------------------------------- #
# a cut end found on the plate outline
# --------------------------------------------------------------------------- #
def _chord(cut):
    """The straight side of a plate cut with ``occlude_polygon(..., 0.0)``."""
    top = max(x for x, _ in cut)
    ends = sorted((p for p in cut if abs(p[0] - top) < 1e-3), key=lambda p: p[1])
    return [ends[0], ends[-1]]


def test_a_found_cut_end_lets_half_a_plate_be_estimated():
    cut = occlude_polygon(PLATE, 0.50, 0.0)
    kept = pores_inside(PORES, cut)
    assert not _reconstruct(cut, kept).ok             # under the visible floor
    res = _reconstruct(cut, kept, cut_edges=[_chord(cut)])
    assert res.ok
    truth = _poly_area(PLATE) * UM_PER_PX ** 2
    assert res.reconstructed_area_um2 == pytest.approx(truth, rel=0.10)
    assert res.estimated_missing_weight > 0.5 * res.observed_weight
    assert any("cut end was found" in w for w in res.warnings)


def test_a_small_remnant_is_estimated_from_its_cut_end():
    """70 % gone: the remnant covers under a third of the tube, which the
    spanning-plate check refuses unless the cut end says why."""
    cut = occlude_polygon(PLATE, 0.70, 0.0)
    kept = pores_inside(PORES, cut)
    plain = _reconstruct(cut, kept)
    assert not plain.ok and plain.plate_tube_coverage < MIN_PLATE_TUBE_COVERAGE
    res = _reconstruct(cut, kept, cut_edges=[_chord(cut)])
    assert res.ok
    truth = _poly_area(PLATE) * UM_PER_PX ** 2
    assert res.reconstructed_area_um2 == pytest.approx(truth, rel=0.15)


def test_a_short_cut_end_changes_nothing():
    cut = occlude_polygon(PLATE, 0.20, 0.0)
    kept = pores_inside(PORES, cut)
    (x0, y0), (x1, y1) = _chord(cut)
    short = [(x0, y0), (x0 + 0.1 * (x1 - x0), y0 + 0.1 * (y1 - y0))]
    plain, res = _reconstruct(cut, kept), _reconstruct(cut, kept, cut_edges=[short])
    assert res.ok == plain.ok
    assert res.reconstructed_area_um2 == pytest.approx(plain.reconstructed_area_um2)
    assert not any("cut end was found" in w for w in res.warnings)


def test_a_plate_that_is_cut_all_round_has_no_wall_to_measure_from():
    small = _circle(*CENTRE, 90)
    res = _reconstruct(small, _grid_pores(90), cut_edges=[small + small[:1]])
    assert not res.ok
    assert res.k_reconstructed_um2 is None
