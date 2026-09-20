"""Angled sieve plate detection and foreshortening correction (roadmap feature 3)."""

import math

import numpy as np
import pytest

from phloemetry.core.tilt import (
    MIN_PORES,
    axial_resultant,
    estimate_tilt,
    fit_compression,
    outline_compression,
    pore_shapes,
)
from phloemetry.core.schema import PoreMeasurement

RNG = np.random.default_rng(20260912)


def _ellipse_poly(cx, cy, a, b, ang, n=24):
    t = np.linspace(0, 2 * math.pi, n, endpoint=False)
    ca, sa = math.cos(ang), math.sin(ang)
    return [(cx + a * math.cos(u) * ca - b * math.sin(u) * sa,
             cy + a * math.cos(u) * sa + b * math.sin(u) * ca) for u in t]


def _pore(i, poly):
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    return PoreMeasurement(
        id=i, area_um2=1.0, area_px=1.0, perimeter_um=1.0,
        equivalent_diameter_um=1.0,
        centroid_px=(sum(xs) / len(xs), sum(ys) / len(ys)), polygon=poly)


def _plate(n=120, r=220.0, elong=0.62, aligned=False):
    """A round plate of elongated but randomly oriented pores.

    Real sieve pores are elongated even on an untilted plate (median axis ratio
    0.49 to 0.69 across eight reviewed plates), so the fixtures are too. Random
    *orientation* is the assumption the estimator actually needs.
    """
    pores = []
    for i in range(n):
        rad = r * 0.85 * math.sqrt(RNG.uniform(0, 1))
        phi = RNG.uniform(0, 2 * math.pi)
        ang = math.radians(40) if aligned else RNG.uniform(0, math.pi)
        pores.append(_pore(i, _ellipse_poly(300 + rad * math.cos(phi),
                                            300 + rad * math.sin(phi),
                                            9.0, 9.0 * elong, ang)))
    return _ellipse_poly(300, 300, r, r, 0.0, 64), pores


def _compress(poly, c, phi):
    cp, sp = math.cos(phi), math.sin(phi)
    rot = np.array([[cp, -sp], [sp, cp]])
    t = rot @ np.diag([c, 1.0]) @ rot.T
    return [tuple(t @ np.array([x, y])) for x, y in poly]


def _tilt_everything(plate, pores, c, phi):
    """Foreshorten the plate and every pore by the same affine compression."""
    new = [_pore(p.id, _compress(p.polygon, c, phi)) for p in pores]
    return _compress(plate, c, phi), new


# --------------------------------------------------------------------------- #
# the primitives
# --------------------------------------------------------------------------- #
def test_axial_resultant_bounds():
    assert axial_resultant(np.array([])) == 0.0
    aligned = np.full(50, 0.7)
    assert axial_resultant(aligned) == pytest.approx(1.0)
    spread = np.linspace(0, math.pi, 400, endpoint=False)
    assert axial_resultant(spread) < 0.05


def test_outline_compression_reads_a_known_ellipse():
    """A disc compressed along phi projects with its MINOR axis along phi."""
    poly = _compress(_ellipse_poly(300, 300, 200, 200, 0.0, 64), 0.6, math.radians(35))
    ratio, phi = outline_compression(poly)
    assert ratio == pytest.approx(0.6, abs=0.03)
    assert min(abs(math.degrees(phi) - 35), 180 - abs(math.degrees(phi) - 35)) < 5


# --------------------------------------------------------------------------- #
# recovering a known tilt
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("true_c,true_deg", [(0.87, 30), (0.71, 110), (0.50, 70)])
def test_recovers_a_known_compression(true_c, true_deg):
    plate, pores = _plate()
    tp, tpores = _tilt_everything(plate, pores, true_c, math.radians(true_deg))
    c, phi, _ = fit_compression(pore_shapes(tpores))
    assert c == pytest.approx(true_c, abs=0.08)
    d = abs(math.degrees(phi) - true_deg) % 180
    assert min(d, 180 - d) < 12


def test_end_to_end_tilt_is_detected_and_corrected():
    plate, pores = _plate()
    tp, tpores = _tilt_everything(plate, pores, 0.70, math.radians(50))
    est = estimate_tilt(tp, tpores, plate_thickness_um=0.0, intrinsic_compression=1.0)
    assert est.ok
    assert est.cos_theta == pytest.approx(0.70, abs=0.08)
    assert est.area_factor == pytest.approx(1 / 0.70, abs=0.2)


def test_area_factor_is_one_when_no_tilt_is_accepted():
    plate, pores = _plate()
    est = estimate_tilt(plate, pores, intrinsic_compression=1.0)
    assert not est.ok
    assert est.area_factor == 1.0


# --------------------------------------------------------------------------- #
# refusals
# --------------------------------------------------------------------------- #
def test_untilted_plate_reports_no_tilt():
    plate, pores = _plate()
    est = estimate_tilt(plate, pores, intrinsic_compression=1.0)
    assert not est.ok
    assert any("random" in n for n in est.notes)


def test_intrinsically_aligned_pores_are_flagged_not_silently_accepted():
    """Pores all pointing one way look exactly like foreshortening.

    The plate outline is the only check available and it is weak, so this is
    warned about rather than refused. Refusing on it was rejecting plates that
    are visibly angled: on one reviewed project it turned down every plate the
    microscopist identified as tilted. The warning has to survive, though, or the
    estimator would report intrinsic alignment as an angle with no caveat.
    """
    plate, pores = _plate(aligned=True)
    est = estimate_tilt(plate, pores, intrinsic_compression=1.0)
    assert est.ok                        # reported, with a caveat
    assert any("WARNING" in n for n in est.notes)
    assert any("intrinsically aligned" in n for n in est.notes)


def test_outline_pointing_the_wrong_way_raises_a_warning():
    """An elliptical outline whose axis contradicts the pores is a real signal."""
    plate, pores = _plate(aligned=True)
    # Squash the outline across the pore alignment, so the two directions clash.
    # (Squashing *along* it would agree, and correctly raise nothing.)
    plate = _compress(plate, 0.6, math.radians(40))
    est = estimate_tilt(plate, pores, intrinsic_compression=1.0)
    assert est.angle_disagreement_deg > 45
    assert any("WARNING" in n for n in est.notes)


def test_an_outline_that_agrees_raises_nothing():
    plate, pores = _plate(aligned=True)
    plate = _compress(plate, 0.6, math.radians(130))
    est = estimate_tilt(plate, pores, intrinsic_compression=1.0)
    assert est.ok
    assert not any("WARNING" in n for n in est.notes)


def test_a_round_outline_says_so_rather_than_pretending_to_corroborate():
    """A near-circular outline has no defensible major axis to compare against."""
    plate, pores = _plate()
    tp, tpores = _tilt_everything(plate, pores, 0.95, math.radians(20))
    est = estimate_tilt(tp, tpores, intrinsic_compression=1.0)
    if est.ok:
        assert any("nearly round" in n or "rests on the pores" in n for n in est.notes)


def test_too_few_pores_refuses():
    plate, pores = _plate(n=MIN_PORES - 5)
    est = estimate_tilt(plate, pores, intrinsic_compression=1.0)
    assert not est.ok
    assert any("pores" in n for n in est.notes)


def test_elongated_pores_alone_do_not_imply_tilt():
    """Pores are intrinsically elongated; that must not be read as an angle."""
    plate, pores = _plate(elong=0.45)
    est = estimate_tilt(plate, pores, intrinsic_compression=1.0)
    assert not est.ok


# --------------------------------------------------------------------------- #
# bore occlusion: warn, do not suppress
# --------------------------------------------------------------------------- #
def test_thick_plate_flags_a_lower_bound_but_still_corrects():
    plate, pores = _plate()
    tp, tpores = _tilt_everything(plate, pores, 0.60, math.radians(53))
    for p in tpores:
        p.area_um2 = 1.0                      # ~1.13 um diameter
    est = estimate_tilt(tp, tpores, plate_thickness_um=1.0, intrinsic_compression=1.0)
    assert est.ok                             # correction is still applied
    assert est.severe_bore_occlusion
    assert est.bore_offset_ratio > 0.25
    assert any("lower bound" in n for n in est.notes)


def test_thin_plate_does_not_trip_the_occlusion_warning():
    """Severity scales with lp, which is why it is worth measuring."""
    plate, pores = _plate()
    tp, tpores = _tilt_everything(plate, pores, 0.60, math.radians(53))
    for p in tpores:
        p.area_um2 = 1.0
    est = estimate_tilt(tp, tpores, plate_thickness_um=0.1, intrinsic_compression=1.0)
    assert est.ok
    assert not est.severe_bore_occlusion


def test_flat_plate_intrinsic_elongation_is_not_read_as_tilt():
    """Pores of a flat plate that are all elongated the same way (axis ratio
    0.79, as on the reviewer-flat morning-glory references) read as flat once
    the estimator is zeroed on that ratio, while a further 45-degree tilt of the
    same plate is still recovered."""
    plate, pores = _plate()
    # Intrinsic elongation: compress every pore, but not the outline.
    intrinsic = [_pore(p.id, _compress(p.polygon, 0.79, math.radians(20))) for p in pores]
    flat = estimate_tilt(plate, intrinsic)                      # default zeroing (0.79)
    assert (not flat.ok) or flat.theta_deg < 15.0
    naive = estimate_tilt(plate, intrinsic, intrinsic_compression=1.0)
    assert naive.ok and naive.theta_deg > 30.0                  # what 0.3.0 reported
    tp, tpores = _tilt_everything(plate, intrinsic, math.cos(math.radians(45)), math.radians(20))
    tilted = estimate_tilt(tp, tpores)
    assert tilted.ok and abs(tilted.theta_deg - 45.0) < 10.0
