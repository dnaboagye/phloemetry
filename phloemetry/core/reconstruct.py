"""Estimate the intact geometry of a sieve plate that was only partly imaged.

Why this exists
---------------
Plates are routinely cut through during sectioning, or have their margin hidden
by an overhanging sidewall, so a large share of micrographs show only part of a
plate. Mullendore, Windt, Van As & Knoblauch (2010), *Plant Cell* 22:579, hit the
same problem and handled it by hand: their Figure 3A caption records that
"marginal portions of the sieve plate were sometimes covered by overhanging
sidewalls", so the sieve plate area ``a_s`` "had to be estimated to some extent"
to correct the conductivity of the visible area ``a_v``. This module automates
that acknowledged manual estimate.

How the boundary is reconstructed
---------------------------------
In intact architecture the plate spans the sieve tube, inset from the tube wall
by roughly a constant. So rather than trying to detect precisely which arc is
missing — which is fragile, and differs between a straight microtome cut and a
curved sidewall occlusion — we use the observation that survives either:

    where the plate comes closest to the tube, that gap is the true inset

Take a low quantile of the radial gap between plate and tube boundaries (the
closest approaches, which are intact by construction), then reconstruct the whole
plate as the tube eroded by that inset. Cut and occluded arcs sit at larger gaps
and simply do not influence the low quantile, so no arc detection is needed.

The assumption behind that is checked before it is trusted. If the plate really
does span the tube, the gap is nearly constant all the way round, so the ratio of
its 40th to its 10th percentile sits near 1; see :func:`gap_uniformity`. When the
tube has been cut obliquely its cross-section is far larger than the plate lens
inside it, the gap varies wildly, and the ratio climbs. A second gate catches the
case that one misses — a small plate sitting concentrically in a large tube, whose
gap is uniform but enormous — by requiring the inset to be a small fraction of the
plate radius. Failing either gate refuses the estimate rather than reporting it,
because there is no inset to measure.

How the missing pores are handled
---------------------------------
Not by synthesising pores. Two reasons:

* Pore size is not spatially uniform. Mullendore et al. Figure 3C shows large
  pores centrally and small ones at the margin, read there as accommodating
  laminar flow. The missing region is by definition marginal, so drawing from the
  whole-plate size distribution would place large pores where small ones belong
  and overestimate k.
* Conductance goes as the fourth power of pore radius, so whether one synthetic
  large pore lands or not swings k by tens of percent. That variance is not
  defensible in a reported number.

What k actually needs from the missing region is one aggregate: the summed pore
*conductance weight* (see :func:`~.conductivity.pore_conductance_weights`, which
already accounts for the Sampson entrance term when it is enabled). We estimate
it from a radial model fitted to the observed pores:

    W_missing = sum over radial bands of  A_missing(band) * density(band) * mean_weight(band)

with pore areal density and mean weight both measured per normalised-radius band
in the observed region. One number, from measured quantities, with no stochastic
component.

Reporting
---------
Nothing here overwrites a measurement. The caller keeps the measured k and adds
the reconstructed one beside it, together with ``visible_fraction`` so a reader
can see how much was estimated. :func:`reconstruct_plate` refuses outright below
``min_visible_fraction``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional, Sequence

import cv2
import numpy as np

from . import conductivity as conductivity_ops
from .schema import PoreMeasurement

# Angular resolution of the polar profiles. 180 bins is 2 degrees, fine enough
# for a boundary that is already a polygon approximation.
N_ANGULAR = 180
# Radial bands for the pore model. Few enough that each holds a usable pore
# count on a plate of ~150 pores, enough to capture a centre-to-margin trend.
N_RADIAL = 5

# scripts/validate_reconstruction.py checks these on reviewed plates by cutting known
# fractions away and comparing with the intact plate. Run it on a new species rather
# than assuming they carry over.
#
# Quantile of the plate-to-tube gap taken as the inset. Lower values are immune
# to a cut arc but over-estimate the plate; higher values fit better until the
# cut starts contaminating them.
INSET_QUANTILE = 0.40
# Below this share of the plate visible, refuse: too little is left to model.
# The floor also refuses some plates that would reconstruct accurately. The trade is
# deliberate: a refusal is visible and leaves the measured k intact, while a silent
# error in a spreadsheet is not recoverable.
MIN_VISIBLE_FRACTION = 0.75
# Above this gap ratio the plate does not span the tube and there is no inset to
# measure. Treat the threshold as provisional.
MAX_GAP_UNIFORMITY = 2.5
# Retained for reporting only; see the note below on why it is no longer a gate.
MAX_INSET_RATIO = 0.25

# The gate that actually works: how much of the sieve tube the observed plate
# covers. Gap statistics do not separate plates that span their tube from plates that
# do not.
MIN_PLATE_TUBE_COVERAGE = 0.55
# Visible-fraction floor once the reviewer has declared the plate cut away.
# Below this even a declared cutaway is too little to model from.
FORCED_MIN_VISIBLE_FRACTION = 0.25
# Between the two, the plate may not span the tube and the estimate may be
# inflated. Warned rather than refused.
WARN_PLATE_TUBE_COVERAGE = 0.70

# A cut end found on the plate (``cut_edges``: stretches of its outline that
# border open lumen, :func:`phloemetry.core.cut_edge.cut_edges`). It counts when
# it takes up at least this share of the outline; a shorter one is a nick.
MIN_CUT_SHARE = 0.08
# The inset to the wall is then measured on the rest of the outline, which must
# be at least this share of it. Less, and no stretch of wall is left to measure.
MIN_WALL_SHARE = 0.15
# Quantile of the plate-to-wall distance, over the outline that is not cut,
# taken as the inset. With the cut end left out nothing inflates the distances,
# so a low quantile is not needed. It is not set higher, because on a real
# plate part of the cut end can go unmarked, and its points then read as far
# from the wall, which pushes a high quantile up and the estimate down.
CUT_INSET_QUANTILE = 0.60


@dataclass
class PlateReconstruction:
    """The estimated intact geometry of one partially imaged plate.

    ``ok`` is False when the estimate was refused; ``warnings`` says why. Every
    field is reported alongside the measured values, never in place of them.
    """

    ok: bool
    observed_area_um2: float
    reconstructed_area_um2: float
    # NaN where the quantity could not be measured at all, as opposed to measured
    # and found wanting. Serialised as null rather than a misleading number.
    visible_fraction: float
    inset_um: float
    gap_uniformity: float
    plate_tube_coverage: float
    observed_weight: float
    estimated_missing_weight: float
    k_reconstructed_um2: Optional[float] = None
    # Outline of the estimated intact plate, in pixels, for drawing over the
    # image. Empty when the estimate was refused.
    reconstructed_polygon: list = field(default_factory=list)
    n_pores_observed: int = 0
    estimated_missing_pores: float = 0.0
    # Total area of the pores estimated in the missing part (count x the mean
    # pore area observed at the same normalised radius). It needs no
    # conductivity input, so it is there whenever the estimate is.
    estimated_missing_pore_area_um2: float = 0.0
    warnings: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------- #
# geometry helpers
# --------------------------------------------------------------------------- #
def _poly_i32(poly) -> np.ndarray:
    return np.array([[int(round(x)), int(round(y))] for x, y in poly], dtype=np.int32)


def _mask_from_poly(poly, shape: tuple[int, int]) -> np.ndarray:
    m = np.zeros(shape, dtype=np.uint8)
    if len(poly) >= 3:
        cv2.fillPoly(m, [_poly_i32(poly)], 1)
    return m


def _radius_profile(poly, centre: tuple[float, float],
                    n_ang: int = N_ANGULAR) -> np.ndarray:
    """Distance from ``centre`` to the polygon boundary, per angular bin.

    Bins with no boundary sample are filled by circular interpolation from their
    neighbours, so a coarse polygon still yields a dense profile. Returns NaN
    everywhere if the polygon is degenerate.
    """
    prof = np.full(n_ang, np.nan, dtype=float)
    if len(poly) < 3:
        return prof
    pts = np.asarray(poly, dtype=float)
    # Densify: interpolate along each edge so every angular bin gets a sample.
    seg = []
    for i in range(len(pts)):
        a, b = pts[i], pts[(i + 1) % len(pts)]
        n = max(2, int(np.hypot(*(b - a)) / 2) + 1)
        seg.append(a + (b - a) * np.linspace(0, 1, n, endpoint=False)[:, None])
    dense = np.vstack(seg)
    dx = dense[:, 0] - centre[0]
    dy = dense[:, 1] - centre[1]
    r = np.hypot(dx, dy)
    idx = ((np.arctan2(dy, dx) + math.pi) / (2 * math.pi) * n_ang).astype(int) % n_ang
    # Outermost sample wins: the boundary is star-shaped about the centroid for
    # the convex-ish plates this applies to, and taking the max is stable.
    prof = np.full(n_ang, -np.inf, dtype=float)
    np.maximum.at(prof, idx, r)
    prof[np.isinf(prof)] = np.nan
    if np.all(np.isnan(prof)):
        return prof
    # Fill gaps by wrapping interpolation.
    good = ~np.isnan(prof)
    xs = np.arange(n_ang)
    prof = np.interp(xs, xs[good], prof[good], period=n_ang)
    return prof


def _normalised_radius_map(shape: tuple[int, int], centre: tuple[float, float],
                           profile: np.ndarray) -> np.ndarray:
    """Per-pixel radius as a fraction of the boundary radius along the same ray."""
    h, w = shape
    yy, xx = np.mgrid[0:h, 0:w]
    dx = xx - centre[0]
    dy = yy - centre[1]
    r = np.hypot(dx, dy)
    n_ang = len(profile)
    idx = ((np.arctan2(dy, dx) + math.pi) / (2 * math.pi) * n_ang).astype(int) % n_ang
    edge = profile[idx]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = np.where(edge > 0, r / edge, np.inf)
    return u


def estimate_inset(plate_polygon, tube_polygon, centre: tuple[float, float],
                   *, quantile: float = INSET_QUANTILE,
                   n_ang: int = N_ANGULAR) -> tuple[float, np.ndarray, np.ndarray]:
    """Inset of the plate inside the tube, in pixels, from closest approach.

    Returns ``(inset_px, plate_profile, tube_profile)``. The inset is a low
    quantile of the radial gap rather than its median: cut and occluded arcs push
    the gap up, and the closest approaches are the arcs that are intact.
    """
    pp = _radius_profile(plate_polygon, centre, n_ang)
    tp = _radius_profile(tube_polygon, centre, n_ang)
    gap = tp - pp
    good = np.isfinite(gap)
    if not good.any():
        return float("nan"), pp, tp
    inset = float(np.quantile(gap[good], quantile))
    return max(0.0, inset), pp, tp


def gap_uniformity(plate_polygon, tube_polygon, centre: tuple[float, float],
                   *, n_ang: int = N_ANGULAR) -> float:
    """How constant the plate-to-tube gap is: the 40th over the 10th percentile.

    The reconstruction assumes the plate spans the tube inset by roughly a
    constant. When that holds the gap is nearly the same all the way round and
    this ratio sits near 1. When it fails — most often because the tube was cut
    obliquely, so its cross-section is far larger than the plate lens sitting in
    it — the gap varies wildly and the ratio climbs.

    Both percentiles come from the low end of the distribution, so a cut or
    occluded arc (which only inflates the high end) barely moves it.
    """
    pp = _radius_profile(plate_polygon, centre, n_ang)
    tp = _radius_profile(tube_polygon, centre, n_ang)
    gap = tp - pp
    gap = gap[np.isfinite(gap)]
    if gap.size == 0:
        return float("inf")
    q10, q40 = np.quantile(gap, [0.10, 0.40])
    return float(q40 / max(q10, 1e-6))


# --------------------------------------------------------------------------- #
# the pore model
# --------------------------------------------------------------------------- #
def _radial_pore_model(pores: Sequence[PoreMeasurement],
                       observed_mask: np.ndarray,
                       u_map: np.ndarray,
                       weights: Sequence[float],
                       n_bands: int = N_RADIAL) -> tuple[np.ndarray, np.ndarray]:
    """Pore areal density and mean conductance weight, per normalised-radius band.

    Both are measured only where the plate was actually observed, since that is
    the only region the pore population is known in. Bands with no observed area
    return zeros and contribute nothing.

    Returns ``(density_per_px2, mean_weight)``, each length ``n_bands``.
    """
    edges = np.linspace(0.0, 1.0, n_bands + 1)
    density = np.zeros(n_bands)
    mean_w = np.zeros(n_bands)

    u_obs = u_map[observed_mask.astype(bool)]
    for b in range(n_bands):
        lo, hi = edges[b], edges[b + 1]
        area_px = float(np.count_nonzero((u_obs >= lo) & (u_obs < hi)))
        if area_px <= 0:
            continue
        sel = [w for p, w in zip(pores, weights)
               if lo <= _pore_u(p, u_map) < hi]
        if not sel:
            continue
        density[b] = len(sel) / area_px
        mean_w[b] = float(np.mean(sel))
    return density, mean_w


#: Fewest pores a band's observed part should hold, at the plate-wide density,
#: before "no pore was seen there" counts as evidence that the band has none.
#: With 3 expected, seeing none by chance has a probability of about 5%.
MIN_EXPECTED_PORES = 3.0


def _missing_totals(pores: Sequence[PoreMeasurement], observed_mask: np.ndarray,
                    missing_mask: np.ndarray, u_map: np.ndarray,
                    weights: Sequence[float], n_bands: int = N_RADIAL
                    ) -> tuple[float, float, float, int]:
    """Pores, conductance weight and pore area estimated for the unseen plate.

    Each radial band of the unseen part takes the pore density, mean weight and
    mean pore area observed in the same band. A band in which no pore was
    observed is one of two things. Where enough of the band was seen that
    pores would have been expected (:data:`MIN_EXPECTED_PORES` at the
    plate-wide density), it is taken as pore-free and adds nothing. Where the
    band was hardly seen at all, as under a cover lying over the middle of the
    plate, nothing is known about it and it takes the plate-wide values.

    Returns ``(missing_pores, missing_weight, missing_pore_area_um2,
    unmodelled_px)``; the last is the unseen area in bands taken as pore-free.
    """
    areas = [p.area_um2 for p in pores]
    density, mean_w = _radial_pore_model(pores, observed_mask, u_map, weights, n_bands)
    _d, mean_a = _radial_pore_model(pores, observed_mask, u_map, areas, n_bands)
    observed = observed_mask.astype(bool)
    obs_px = float(observed.sum())
    all_density = (len(pores) / obs_px) if obs_px > 0 else 0.0
    all_w = float(np.mean(weights)) if len(pores) else 0.0
    all_a = float(np.mean(areas)) if len(pores) else 0.0
    u_obs, u_missing = u_map[observed], u_map[missing_mask.astype(bool)]
    edges = np.linspace(0.0, 1.0, n_bands + 1)
    n = weight = area = 0.0
    unmodelled = 0
    for b in range(n_bands):
        lo, hi = edges[b], edges[b + 1]
        area_px = float(np.count_nonzero((u_missing >= lo) & (u_missing < hi)))
        if area_px <= 0:
            continue
        d, w, a = density[b], mean_w[b], mean_a[b]
        if d <= 0:
            seen_px = float(np.count_nonzero((u_obs >= lo) & (u_obs < hi)))
            if seen_px * all_density >= MIN_EXPECTED_PORES or all_density <= 0:
                unmodelled += int(area_px)
                continue
            d, w, a = all_density, all_w, all_a
        n += area_px * d
        weight += area_px * d * w
        area += area_px * d * a
    return n, weight, area, unmodelled


def _pore_u(pore: PoreMeasurement, u_map: np.ndarray) -> float:
    x, y = pore.centroid_px
    h, w = u_map.shape
    xi = min(max(int(round(x)), 0), w - 1)
    yi = min(max(int(round(y)), 0), h - 1)
    return float(u_map[yi, xi])


# --------------------------------------------------------------------------- #
# top level
# --------------------------------------------------------------------------- #
def reconstruct_plate(
    plate_polygon,
    tube_polygon,
    pores: Sequence[PoreMeasurement],
    image_shape: tuple[int, int],
    um_per_px: float,
    *,
    element_length_um: float = 0.0,
    plate_thickness_um: float = 0.0,
    entrance_correction: bool = False,
    inset_quantile: float = INSET_QUANTILE,
    min_visible_fraction: float = MIN_VISIBLE_FRACTION,
    min_plate_tube_coverage: float = MIN_PLATE_TUBE_COVERAGE,
    n_bands: int = N_RADIAL,
    force_partial: bool = False,
    unseen_polygons: Sequence = (),
    cut_edges: Sequence = (),
    cut_inset_quantile: float = CUT_INSET_QUANTILE,
) -> PlateReconstruction:
    """Estimate the intact plate area, missing pore conductance, and k.

    ``pores`` should be the *included* pores of this plate, the same set behind
    porosity and the measured k. Everything is reported; nothing is substituted
    for a measurement.

    ``force_partial`` is the reviewer saying "this plate is cut away". The
    coverage and uniformity gates exist because geometry alone cannot tell a
    large cutaway from a small plate sitting in an obliquely sectioned tube;
    that judgement is exactly what the reviewer supplies, so the gates are
    skipped and the visible-fraction floor drops to
    :data:`FORCED_MIN_VISIBLE_FRACTION`. The result is flagged low-confidence
    in its notes, because the geometric estimate past the floor was never
    validated.

    ``unseen_polygons`` are parts inside the plate outline that could not be
    seen (material lying over the plate that the reviewer left out). They
    belong to the intact plate but not to the observed one, so they are
    estimated like the part beyond a cut.

    ``cut_edges`` are stretches of the plate outline that border open lumen:
    the plate's cut end as found in the image. A cut end of at least
    :data:`MIN_CUT_SHARE` of the outline answers the question the coverage
    gate asks (a plate that covers little of its tube because it was cut, not
    because the tube is oblique), so that gate is skipped and the
    visible-fraction floor drops as it does for ``force_partial``. It also
    says where the plate still meets the wall: the inset is measured there
    only, as the distance from the outline to the tube, and the radial pore
    model is centred on the estimated intact plate instead of on the remnant.
    """
    warnings: list[str] = []
    if force_partial:
        min_plate_tube_coverage = 0.0
        min_visible_fraction = min(min_visible_fraction, FORCED_MIN_VISIBLE_FRACTION)
        warnings.append(
            "Reviewer marked the plate as cut away: the spanning-plate checks were "
            "skipped and the visible-fraction floor lowered. The estimate beyond the "
            "validated range is low-confidence; tracing the intact outline gives a "
            "better one.")
    px2_to_um2 = um_per_px * um_per_px

    outline_mask = _mask_from_poly(plate_polygon, image_shape)
    plate_mask = _without(outline_mask, unseen_polygons, image_shape)
    tube_mask = _mask_from_poly(tube_polygon, image_shape)
    obs_area_px = float(plate_mask.sum())
    obs_area = obs_area_px * px2_to_um2

    weights = conductivity_ops.pore_conductance_weights(
        [p.area_um2 for p in pores], plate_thickness_um,
        entrance_correction=entrance_correction)
    obs_weight = float(sum(weights))

    uniformity = float("inf")          # until the gap can be measured

    def _fail(msg: str) -> PlateReconstruction:
        return PlateReconstruction(
            ok=False, observed_area_um2=obs_area, reconstructed_area_um2=float("nan"),
            visible_fraction=float("nan"), inset_um=float("nan"),
            gap_uniformity=uniformity, plate_tube_coverage=float("nan"),
            observed_weight=obs_weight, estimated_missing_weight=0.0,
            n_pores_observed=len(pores), warnings=warnings + [msg])

    if obs_area_px <= 0 or tube_mask.sum() <= 0:
        return _fail("No plate or tube region to work from.")
    if len(tube_polygon) < 3:
        return _fail("Reconstruction needs a sieve tube boundary; none was detected.")

    M = cv2.moments(outline_mask, binaryImage=True)
    centre = (M["m10"] / M["m00"], M["m01"] / M["m00"])

    uniformity = gap_uniformity(plate_polygon, tube_polygon, centre)
    inset_px, plate_prof, tube_prof = estimate_inset(
        plate_polygon, tube_polygon, centre, quantile=inset_quantile)
    cut_share, wall_gaps = _wall_gaps(outline_mask, tube_mask, cut_edges)
    cut_known = cut_share >= MIN_CUT_SHARE
    if cut_known:
        if wall_gaps.size == 0 or 1.0 - cut_share < MIN_WALL_SHARE:
            return _fail(
                f"A cut end takes up {cut_share * 100:.0f}% of the plate outline, so too "
                "little of it meets the wall to measure the inset on.")
        inset_px = float(np.quantile(wall_gaps, cut_inset_quantile))
        q10, q40 = np.quantile(wall_gaps, [0.10, 0.40])
        uniformity = float(q40 / max(q10, 1e-6))
        min_plate_tube_coverage = 0.0
        min_visible_fraction = min(min_visible_fraction, FORCED_MIN_VISIBLE_FRACTION)
        warnings.append(
            f"A cut end was found on the plate: {cut_share * 100:.0f}% of its outline "
            "borders open lumen. The plate is taken as cut through, so the "
            "spanning-plate check was skipped, the visible-fraction floor lowered, "
            "and the inset to the wall measured on the rest of the outline.")
    if not math.isfinite(inset_px):
        return _fail("Could not measure the plate-to-tube gap.")

    # Whether the plate spans the tube is a question about its outline, which
    # a cover inside it does not change.
    coverage = float(outline_mask.sum()) / float(tube_mask.sum())
    if coverage < min_plate_tube_coverage:
        warnings.append(
            f"The plate covers only {coverage * 100:.0f}% of the sieve tube, below "
            f"the {min_plate_tube_coverage * 100:.0f}% floor. A plate that small "
            "relative to its tube is not spanning it, usually because the tube was "
            "sectioned obliquely, so there is no inset to extrapolate from.")
        return PlateReconstruction(
            ok=False, observed_area_um2=obs_area, reconstructed_area_um2=float("nan"),
            visible_fraction=float("nan"), inset_um=inset_px * um_per_px,
            gap_uniformity=uniformity, plate_tube_coverage=coverage,
            observed_weight=obs_weight,
            estimated_missing_weight=0.0, n_pores_observed=len(pores),
            warnings=warnings)

    # Reconstruct: the tube, eroded inward by the observed inset. A true
    # morphological erosion rather than a radial one, so a non-convex tube keeps
    # its shape.
    k = max(1, int(round(inset_px)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
    recon_mask = cv2.erode(tube_mask, kernel)
    # The reconstruction must contain what was actually seen: erosion can bite
    # into an observed margin where the real inset varies.
    recon_mask = np.maximum(recon_mask, outline_mask)
    recon_area_px = float(recon_mask.sum())
    recon_area = recon_area_px * px2_to_um2
    visible = obs_area_px / recon_area_px if recon_area_px > 0 else 1.0

    recon_poly = _mask_to_poly(recon_mask)
    recon_prof = _radius_profile(recon_poly, centre)

    if coverage < WARN_PLATE_TUBE_COVERAGE:
        warnings.append(
            f"The plate covers {coverage * 100:.0f}% of the sieve tube, under the "
            f"{WARN_PLATE_TUBE_COVERAGE * 100:.0f}% at which reconstruction was "
            "reliable in testing. It may not span the tube, in which case the "
            "estimated area is too large. Check the shaded region against the "
            "image before using this.")
    if visible >= 0.995:
        warnings.append("Plate appears complete; no reconstruction was needed.")
    if visible < min_visible_fraction:
        warnings.append(
            f"Only {visible * 100:.0f}% of the estimated plate is visible, below the "
            f"{min_visible_fraction * 100:.0f}% floor. Too much is missing to estimate.")
        return PlateReconstruction(
            ok=False, observed_area_um2=obs_area, reconstructed_area_um2=recon_area,
            visible_fraction=visible, inset_um=inset_px * um_per_px,
            gap_uniformity=uniformity, plate_tube_coverage=coverage,
            observed_weight=obs_weight,
            estimated_missing_weight=0.0, n_pores_observed=len(pores),
            warnings=warnings)

    # Pore model over the reconstructed boundary's radial coordinate. With a
    # known cut end the remnant's centre is not the plate's: measure the radius
    # from the centre of the estimated intact plate, as for a drawn outline.
    if cut_known:
        Mr = cv2.moments(recon_mask, binaryImage=True)
        centre = (Mr["m10"] / Mr["m00"], Mr["m01"] / Mr["m00"])
        recon_prof = _radius_profile(recon_poly, centre)
    u_map = _normalised_radius_map(image_shape, centre, recon_prof)
    missing_mask = (recon_mask.astype(bool)) & (~plate_mask.astype(bool))
    missing_pores, missing_weight, missing_pore_area, unmodelled_px = _missing_totals(
        pores, plate_mask, missing_mask, u_map, weights, n_bands)

    if unmodelled_px > 0 and missing_mask.sum() > 0:
        frac = unmodelled_px / float(missing_mask.sum())
        if frac > 0.05:
            warnings.append(
                f"{frac * 100:.0f}% of the missing area lies in radial bands with no "
                "observed pores, so its contribution could not be modelled and is "
                "treated as zero. The estimate is a lower bound.")

    k_recon = conductivity_ops.conductivity_from_plate_term(
        obs_weight + missing_weight, recon_area, element_length_um)

    return PlateReconstruction(
        ok=True,
        observed_area_um2=obs_area,
        reconstructed_area_um2=recon_area,
        visible_fraction=visible,
        inset_um=inset_px * um_per_px,
        gap_uniformity=uniformity,
        plate_tube_coverage=coverage,
        observed_weight=obs_weight,
        estimated_missing_weight=missing_weight,
        k_reconstructed_um2=k_recon,
        reconstructed_polygon=_mask_to_poly(recon_mask, simplify=True),
        n_pores_observed=len(pores),
        estimated_missing_pores=missing_pores,
        estimated_missing_pore_area_um2=missing_pore_area,
        warnings=warnings,
    )


def _wall_gaps(outline_mask: np.ndarray, tube_mask: np.ndarray,
               cut_edges: Sequence) -> tuple[float, np.ndarray]:
    """The share of the plate outline that is cut end, and the wall distances of the rest.

    Returns ``(cut_share, gaps_px)``: ``gaps_px`` holds, for every outline
    point that is not on a cut edge, its distance to the sieve tube outline.
    ``(0.0, empty)`` when no cut edge was given.
    """
    edges = [e for e in (cut_edges or ()) if len(e) >= 2]
    if not edges:
        return 0.0, np.zeros(0)
    cnts, _ = cv2.findContours(outline_mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                               cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return 0.0, np.zeros(0)
    c = max(cnts, key=cv2.contourArea).reshape(-1, 2)
    on_cut = np.zeros(outline_mask.shape, np.uint8)
    for e in edges:
        cv2.polylines(on_cut, [_poly_i32(e)], False, 1, thickness=5)
    cut = on_cut[c[:, 1], c[:, 0]] > 0
    to_wall = cv2.distanceTransform(tube_mask.astype(np.uint8), cv2.DIST_L2, 5)
    return float(cut.mean()), to_wall[c[~cut, 1], c[~cut, 0]].astype(float)


def _without(mask: np.ndarray, polygons: Sequence, shape: tuple[int, int]) -> np.ndarray:
    """A copy of ``mask`` with the given polygons cut out of it."""
    out = mask.copy()
    for poly in polygons or ():
        if len(poly) >= 3:
            out[_mask_from_poly(poly, shape) > 0] = 0
    return out


def estimate_covered(
    plate_polygon,
    estimate_polygons: Sequence,
    left_out_polygons: Sequence,
    pores: Sequence[PoreMeasurement],
    image_shape: tuple[int, int],
    um_per_px: float,
    *,
    element_length_um: float = 0.0,
    plate_thickness_um: float = 0.0,
    entrance_correction: bool = False,
    n_bands: int = N_RADIAL,
    seen_area_um2: Optional[float] = None,
) -> PlateReconstruction:
    """The whole plate when covered parts are included with estimated pores.

    ``plate_polygon`` is the plate outline, ``estimate_polygons`` the covered
    parts to include, ``left_out_polygons`` every covered part that is not
    counted as seen plate (the ones to include among them).

    The geometry is taken as it lies, on masks, so that no area can be counted
    twice: the seen plate is the outline less every left-out part, and the
    whole plate is the seen plate plus the parts to include. A covered part
    inside the outline is therefore already plate area and adds none; one the
    outline goes around adds its area. In both cases only the pores are
    unknown, and they are estimated per radial band as for a cut-away part
    (:func:`_missing_totals`).

    ``reconstructed_area_um2`` is the whole-plate area. With ``seen_area_um2``
    (the plate area as measured, covered parts taken out) it is that area plus
    the parts to include, so that including a part inside the outline gives
    back the outline's own measured area exactly.
    """
    warnings: list[str] = []
    px2 = um_per_px * um_per_px
    outline = _mask_from_poly(plate_polygon, image_shape).astype(bool)
    est = np.zeros(image_shape, bool)
    for poly in estimate_polygons or ():
        if len(poly) >= 3:
            est |= _mask_from_poly(poly, image_shape).astype(bool)
    seen = _without(outline.astype(np.uint8), left_out_polygons, image_shape).astype(bool)
    whole = seen | est
    weights = conductivity_ops.pore_conductance_weights(
        [p.area_um2 for p in pores], plate_thickness_um, entrance_correction=entrance_correction)
    obs_weight = float(sum(weights))
    seen_px, whole_px = float(seen.sum()), float(whole.sum())
    nan = float("nan")
    if seen_px <= 0 or not est.any():
        return PlateReconstruction(
            ok=False, observed_area_um2=seen_px * px2, reconstructed_area_um2=nan,
            visible_fraction=nan, inset_um=nan, gap_uniformity=nan, plate_tube_coverage=nan,
            observed_weight=obs_weight, estimated_missing_weight=0.0,
            n_pores_observed=len(pores),
            warnings=["No seen plate or no covered part to estimate from."])
    # Relative radius within the convex hull of plate and covered parts, so
    # that a part the outline goes around has a radius too.
    hull = np.zeros(image_shape, np.uint8)
    ys, xs = np.nonzero(outline | est)
    cv2.fillConvexPoly(hull, cv2.convexHull(np.column_stack([xs, ys]).astype(np.int32)), 1)
    M = cv2.moments(hull, binaryImage=True)
    centre = (M["m10"] / M["m00"], M["m01"] / M["m00"])
    u_map = np.minimum(_normalised_radius_map(
        image_shape, centre, _radius_profile(_mask_to_poly(hull), centre)), 0.999)
    missing = est & ~seen
    n, weight, area, unmodelled = _missing_totals(pores, seen, missing, u_map, weights, n_bands)
    if missing.sum() and unmodelled / float(missing.sum()) > 0.05:
        warnings.append(f"{100 * unmodelled / float(missing.sum()):.0f}% of the covered area lies in "
                        "radial bands seen without pores; no pores are assumed there.")
    seen_area = float(seen_area_um2) if seen_area_um2 else seen_px * px2
    whole_area = seen_area + float(missing.sum()) * px2
    k = conductivity_ops.conductivity_from_plate_term(obs_weight + weight, whole_area,
                                                      element_length_um)
    return PlateReconstruction(
        ok=True, observed_area_um2=seen_area, reconstructed_area_um2=whole_area,
        visible_fraction=seen_area / whole_area, inset_um=nan, gap_uniformity=nan,
        plate_tube_coverage=nan, observed_weight=obs_weight, estimated_missing_weight=weight,
        k_reconstructed_um2=k, n_pores_observed=len(pores), estimated_missing_pores=n,
        estimated_missing_pore_area_um2=area, warnings=warnings)


def _mask_to_poly(mask: np.ndarray, *, simplify: bool = False):
    """Largest external contour of a mask, as a list of points.

    ``simplify`` reduces a pixel-stepped contour of ~900 vertices to a few dozen.
    Used for the outline that gets stored and drawn: the raw contour is one vertex
    per pixel step, which bloats the sidecar and makes a dashed stroke look solid.
    The radial profile still uses the unsimplified contour.
    """
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                               cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return []
    c = max(cnts, key=cv2.contourArea)
    if simplify:
        eps = 0.004 * cv2.arcLength(c, True)
        c = cv2.approxPolyDP(c, eps, True)
    return [(float(p[0][0]), float(p[0][1])) for p in c]


# --------------------------------------------------------------------------- #
# Validation: synthetic occlusion
# --------------------------------------------------------------------------- #
# Reconstruction cannot be validated on real partial plates, because their intact
# geometry is exactly what is unknown. So we manufacture the ground truth: take a
# complete, reviewed plate, cut a known fraction away, reconstruct, and compare
# against what was there. That is what sets the visible-fraction floor, rather
# than a guess.
def _clip_halfplane(poly, normal: tuple[float, float], offset: float):
    """Sutherland-Hodgman clip of a polygon to ``n . p <= offset``."""
    nx, ny = normal
    out = []
    n = len(poly)
    for i in range(n):
        cur = poly[i]
        prv = poly[i - 1]
        dc = nx * cur[0] + ny * cur[1] - offset
        dp = nx * prv[0] + ny * prv[1] - offset
        if dc <= 0:
            if dp > 0:                       # entering
                t = dp / (dp - dc)
                out.append((prv[0] + t * (cur[0] - prv[0]),
                            prv[1] + t * (cur[1] - prv[1])))
            out.append(tuple(cur))
        elif dp <= 0:                        # leaving
            t = dp / (dp - dc)
            out.append((prv[0] + t * (cur[0] - prv[0]),
                        prv[1] + t * (cur[1] - prv[1])))
    return out


def _poly_area(poly) -> float:
    if len(poly) < 3:
        return 0.0
    p = np.asarray(poly, dtype=float)
    x, y = p[:, 0], p[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y)))


def occlude_polygon(poly, remove_fraction: float, angle_rad: float = 0.0,
                    *, tol: float = 1e-4, max_iter: int = 60):
    """Cut ``remove_fraction`` of a polygon's area away with a straight chord.

    Mimics a microtome cutting through a plate. ``angle_rad`` sets the direction
    of the cut normal, so sweeping it tests whether reconstruction depends on
    which side was lost. Returns the surviving polygon.
    """
    remove_fraction = max(0.0, min(0.95, float(remove_fraction)))
    if remove_fraction <= 0 or len(poly) < 3:
        return [tuple(p) for p in poly]
    normal = (math.cos(angle_rad), math.sin(angle_rad))
    proj = [normal[0] * x + normal[1] * y for x, y in poly]
    lo, hi = min(proj), max(proj)
    full = _poly_area(poly)
    target = full * (1.0 - remove_fraction)
    kept = poly
    for _ in range(max_iter):                 # bisect on the cut offset
        mid = 0.5 * (lo + hi)
        kept = _clip_halfplane(poly, normal, mid)
        a = _poly_area(kept)
        if abs(a - target) <= tol * full:
            break
        if a > target:
            hi = mid
        else:
            lo = mid
    return kept


def pores_inside(pores: Sequence[PoreMeasurement], poly) -> list[PoreMeasurement]:
    """The pores whose centroid falls inside ``poly``.

    Used by the validation sweep to drop the pores that a cut would have taken
    with it, mirroring how a cut pore is edge-excluded in a real analysis.
    """
    if len(poly) < 3:
        return []
    cnt = np.array([[[float(x), float(y)]] for x, y in poly], dtype=np.float32)
    out = []
    for p in pores:
        x, y = p.centroid_px
        if cv2.pointPolygonTest(cnt, (float(x), float(y)), False) >= 0:
            out.append(p)
    return out


def reconstruct_from_intact(
    plate_polygon,
    intact_polygon,
    tube_polygon,
    pores: Sequence[PoreMeasurement],
    image_shape: tuple[int, int],
    um_per_px: float,
    *,
    element_length_um: float = 0.0,
    plate_thickness_um: float = 0.0,
    entrance_correction: bool = False,
    n_bands: int = N_RADIAL,
    unseen_polygons: Sequence = (),
) -> PlateReconstruction:
    """Reconstruction from a reviewer-drawn intact outline.

    The geometry is not estimated: the intact plate is what the reviewer traced
    (clipped to the tube when one exists, and never smaller than the visible
    plate). Only the conductance of the pores that could not be imaged is
    estimated, with the same radial model the estimator uses. No spanning or
    coverage gates apply, since the reviewer has answered that question.
    """
    warnings: list[str] = ["Intact outline drawn by the reviewer; plate geometry is theirs, "
                           "missing pore conductance is estimated."]
    px2_to_um2 = um_per_px * um_per_px
    outline_mask = _mask_from_poly(plate_polygon, image_shape)
    # Covered parts the reviewer left out: inside the outline, but not seen.
    plate_mask = _without(outline_mask, unseen_polygons, image_shape)
    intact_mask = _mask_from_poly(intact_polygon, image_shape)
    if len(tube_polygon or []) >= 3:
        intact_mask = intact_mask & _mask_from_poly(tube_polygon, image_shape)
    intact_mask = np.maximum(intact_mask, outline_mask)
    obs_px = float(plate_mask.sum()); intact_px = float(intact_mask.sum())
    obs_area = obs_px * px2_to_um2; intact_area = intact_px * px2_to_um2
    weights = conductivity_ops.pore_conductance_weights(
        [p.area_um2 for p in pores], plate_thickness_um, entrance_correction=entrance_correction)
    obs_weight = float(sum(weights))
    if obs_px <= 0 or intact_px <= 0:
        return PlateReconstruction(
            ok=False, observed_area_um2=obs_area, reconstructed_area_um2=float("nan"),
            visible_fraction=float("nan"), inset_um=float("nan"), gap_uniformity=float("nan"),
            plate_tube_coverage=float("nan"), observed_weight=obs_weight,
            estimated_missing_weight=0.0, n_pores_observed=len(pores),
            warnings=warnings + ["No plate or intact outline to work from."])
    visible = obs_px / intact_px
    M = cv2.moments(intact_mask, binaryImage=True)
    centre = (M["m10"] / M["m00"], M["m01"] / M["m00"])
    recon_poly = _mask_to_poly(intact_mask, simplify=True)
    u_map = _normalised_radius_map(image_shape, centre, _radius_profile(_mask_to_poly(intact_mask), centre))
    missing_mask = intact_mask.astype(bool) & ~plate_mask.astype(bool)
    missing_pores, missing_weight, missing_pore_area, unmodelled = _missing_totals(
        pores, plate_mask, missing_mask, u_map, weights, n_bands)
    if missing_mask.sum() and unmodelled / float(missing_mask.sum()) > 0.05:
        warnings.append(f"{100 * unmodelled / float(missing_mask.sum()):.0f}% of the missing area lies in "
                        "radial bands with no observed pores; treated as zero, so the estimate is a lower bound.")
    k = conductivity_ops.conductivity_from_plate_term(obs_weight + missing_weight, intact_area, element_length_um)
    return PlateReconstruction(
        ok=True, observed_area_um2=obs_area, reconstructed_area_um2=intact_area,
        visible_fraction=visible, inset_um=float("nan"), gap_uniformity=float("nan"),
        plate_tube_coverage=float("nan"), observed_weight=obs_weight,
        estimated_missing_weight=missing_weight, k_reconstructed_um2=k,
        reconstructed_polygon=recon_poly, n_pores_observed=len(pores),
        estimated_missing_pores=missing_pores,
        estimated_missing_pore_area_um2=missing_pore_area, warnings=warnings)
