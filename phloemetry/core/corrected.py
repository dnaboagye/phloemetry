"""The plate as it is reported once the two plate corrections are applied.

A result stores what was measured in the image: the visible plate, the visible
pores, their areas as projected. Two optional corrections sit beside those
measurements as records on each plate:

* the cut-through estimate (``plate.reconstruction``): the intact plate, with
  the pores the missing part is estimated to carry;
* the angle correction (``plate.tilt``): one factor, 1 / cos(theta), that
  undoes the foreshortening of every in-plane area.

A third record works like the cut-through estimate: ``plate.cover_estimate``,
the whole plate when a part covered by other material is included with
estimated pores (the reviewer's treatment "estimate"). A covered part inside
the plate outline is already plate area, so it adds pores and no area; one the
outline goes around adds its area and its pores. It applies only where the
cut-through estimate does not: the intact plate of that estimate already holds
the covered part as plate that was not seen.

A correction that is switched on and accepted for a plate is
applied to the reported results: plate area, pore count, total pore area,
porosity, pore areas and radii, and k all describe the corrected plate. The
stored measurements are not changed, so switching a correction off puts every
figure back. This module is the one place that turns measurements plus records
into the reported figures; the Results panel and every export read them here.

What each correction does to the figures:

=================  ==========================  ================================
figure             cut-through                 angle
=================  ==========================  ================================
plate area         the intact estimate         x factor
pore count         + estimated missing pores   unchanged
total pore area    + their estimated area      x factor
porosity           total pore area / plate     unchanged (both scale alike)
one pore's area    unchanged (seen pores)      x factor
one pore's radius  unchanged                   x sqrt(factor)
=================  ==========================  ================================

With both on, the factor applies to the intact estimate. Minimum, maximum,
median, mean and SD of pore area, and the mean pore radius, always describe the
pores that were seen (scaled by the angle factor): the pores estimated in a
missing part are a count and an area, not individual pores.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

from . import stats as stats_ops
from .schema import ImageAnalysisResult, PlateMeasurement, PoreStats

#: Names of the corrections, as they appear in ``corrections`` and in exports.
CUT_THROUGH = "cut-through"
COVERED = "covered part"
ANGLE = "angle"


def radius_of(area_um2: float) -> float:
    """Radius of the circle with the given area (µm)."""
    return math.sqrt(max(0.0, float(area_um2 or 0.0)) / math.pi)


def _intact(plate: PlateMeasurement):
    """The record the reported plate is built on beyond what was seen, or None.

    The cut-through record when it is on and accepted. Otherwise the whole
    plate of covered parts the reviewer chose to include with estimated pores
    (``plate.cover_estimate``). Never both: the intact plate of the cut-through
    estimate already holds a covered part as plate that was not seen, so adding
    the covered part on top would count it twice.
    """
    for rc in (getattr(plate, "reconstruction", None), getattr(plate, "cover_estimate", None)):
        if rc is not None and rc.ok and rc.reconstructed_area_um2:
            return rc
    return None


def _name(rc) -> str:
    return COVERED if getattr(rc, "source", "") == "covered" else CUT_THROUGH


def area_factor(plate: Optional[PlateMeasurement]) -> float:
    """What the angle correction multiplies the plate's areas by (1.0 when off)."""
    tl = getattr(plate, "tilt", None) if plate is not None else None
    if tl is None or not tl.ok:
        return 1.0
    f = getattr(tl, "area_factor", None)
    if f is None and tl.cos_theta:          # a record without the field
        f = 1.0 / tl.cos_theta
    return float(f) if f and f > 0 else 1.0


def applied(plate: PlateMeasurement) -> list[str]:
    """The corrections in effect on one plate, in the order they are applied."""
    out = []
    rc = _intact(plate)
    if rc is not None:
        out.append(_name(rc))
    if area_factor(plate) != 1.0:
        out.append(ANGLE)
    return out


@dataclass
class PlateFigures:
    """One plate as reported, with the measured figures beside it."""

    corrections: list[str]
    area_factor: float
    plate_area_um2: float
    pore_count: float               # seen and included, plus estimated missing
    missing_pores: float            # estimated in the cut-away part (0 when off)
    total_pore_area_um2: float
    porosity: float
    k_um2: Optional[float]
    k_plain_um2: Optional[float]
    measured_plate_area_um2: float
    measured_pore_count: int
    measured_total_pore_area_um2: float
    measured_porosity: float
    measured_k_um2: Optional[float]
    measured_k_plain_um2: Optional[float]


def plate_figures(plate: PlateMeasurement) -> PlateFigures:
    """The reported figures of one plate. With no correction they are the measured ones."""
    s = plate.stats
    area, count, pore_area = float(plate.area_um2), float(s.count), float(s.total_pore_area_um2)
    k, k_plain = plate.conductivity_k_um2, getattr(plate, "conductivity_k_plain_um2", None)
    missing = 0.0
    rc = _intact(plate)
    if rc is not None:
        area = float(rc.reconstructed_area_um2)
        missing = float(rc.estimated_missing_pores or 0.0)
        extra = getattr(rc, "estimated_missing_pore_area_um2", None)
        if extra is None:                   # a record without the field
            extra = missing * float(s.mean_area_um2)
        count += missing
        pore_area += float(extra)
        if rc.conductivity_k_um2 is not None:
            k = rc.conductivity_k_um2
            k_plain = getattr(rc, "conductivity_k_plain_um2", None)
    f = area_factor(plate)
    if f != 1.0:
        area *= f
        pore_area *= f
        tl = plate.tilt
        if tl.conductivity_k_um2 is not None:
            # Already on the intact estimate when that is accepted (tl.basis).
            k = tl.conductivity_k_um2
            k_plain = getattr(tl, "conductivity_k_plain_um2", None)
    return PlateFigures(
        corrections=applied(plate), area_factor=f, plate_area_um2=area,
        pore_count=count, missing_pores=missing, total_pore_area_um2=pore_area,
        porosity=(pore_area / area) if area > 0 else 0.0, k_um2=k, k_plain_um2=k_plain,
        measured_plate_area_um2=float(plate.area_um2), measured_pore_count=int(s.count),
        measured_total_pore_area_um2=float(s.total_pore_area_um2),
        measured_porosity=plate.porosity, measured_k_um2=plate.conductivity_k_um2,
        measured_k_plain_um2=getattr(plate, "conductivity_k_plain_um2", None))


def pore_factors(result: ImageAnalysisResult) -> dict[int, float]:
    """``pore id -> angle factor`` of the plate it lies on (1.0 for the rest)."""
    by_plate = {pl.id: area_factor(pl) for pl in result.plates}
    return {p.id: by_plate.get(p.plate_id, 1.0) for p in result.pores}


def pore_areas(result: ImageAnalysisResult) -> dict[int, float]:
    """``pore id -> reported area`` (µm²): the measured area times its plate's angle factor."""
    f = pore_factors(result)
    return {p.id: p.area_um2 * f[p.id] for p in result.pores}


@dataclass
class ViewFigures:
    """One sieve tube (a view from :func:`phloemetry.core.tubes.tube_views`) as reported."""

    corrections: list[str] = field(default_factory=list)
    plate_area_um2: float = 0.0
    pore_count: float = 0.0
    missing_pores: float = 0.0
    total_pore_area_um2: float = 0.0
    porosity: float = 0.0
    # Statistics of the pores that were seen and included, at their reported
    # (angle-corrected) areas. ``stats.count`` and ``stats.total_pore_area_um2``
    # leave out the pores estimated in a cut-away part; the fields above add them.
    stats: PoreStats = field(default_factory=PoreStats)
    mean_pore_radius_um: Optional[float] = None
    k_um2: Optional[float] = None
    k_plain_um2: Optional[float] = None
    measured_plate_area_um2: float = 0.0
    measured_pore_count: int = 0
    measured_total_pore_area_um2: float = 0.0
    measured_porosity: float = 0.0
    measured_k_um2: Optional[float] = None
    measured_k_plain_um2: Optional[float] = None

    @property
    def corrections_text(self) -> str:
        return " + ".join(self.corrections) if self.corrections else "none"

    @property
    def plate_radius_um(self) -> float:
        return radius_of(self.plate_area_um2)


def _sum_or_none(values) -> Optional[float]:
    vals = [v for v in values if v is not None]
    return float(sum(vals)) if vals else None


def view_figures(view: ImageAnalysisResult) -> ViewFigures:
    """The reported figures of one sieve tube: its plates pooled, its pores scaled.

    Takes a single-tube result or one view of a several-tube result. k is a
    property of one tube, so the sums over plates only mean something within a
    view.
    """
    figs = [plate_figures(pl) for pl in view.plates]
    areas = pore_areas(view)
    included = [areas[p.id] for p in view.pores if not p.excluded]

    class _P:                               # what compute_pore_stats reads
        __slots__ = ("area_um2", "excluded")

        def __init__(self, a, e):
            self.area_um2, self.excluded = a, e

    stats = stats_ops.compute_pore_stats([_P(areas[p.id], p.excluded) for p in view.pores])
    measured = view.image_stats
    plate_area = sum(f.plate_area_um2 for f in figs)
    # Pores estimated in a cut-away part belong to a plate; the angle factor of
    # that plate has already been applied to their area in plate_figures.
    extra_area = sum(f.total_pore_area_um2 - f.measured_total_pore_area_um2 * f.area_factor
                     for f in figs)
    missing = sum(f.missing_pores for f in figs)
    total_pore_area = float(sum(included)) + extra_area
    measured_plate = sum(f.measured_plate_area_um2 for f in figs)
    corrections = [c for c in (CUT_THROUGH, COVERED, ANGLE)
                   if any(c in f.corrections for f in figs)]
    radii = [radius_of(a) for a in included]
    return ViewFigures(
        corrections=corrections, plate_area_um2=plate_area,
        pore_count=stats.count + missing, missing_pores=missing,
        total_pore_area_um2=total_pore_area,
        porosity=(total_pore_area / plate_area) if plate_area > 0 else 0.0,
        stats=stats, mean_pore_radius_um=(sum(radii) / len(radii)) if radii else None,
        k_um2=_sum_or_none(f.k_um2 for f in figs),
        k_plain_um2=_sum_or_none(f.k_plain_um2 for f in figs),
        measured_plate_area_um2=measured_plate, measured_pore_count=int(measured.count),
        measured_total_pore_area_um2=float(measured.total_pore_area_um2),
        measured_porosity=(measured.total_pore_area_um2 / measured_plate) if measured_plate > 0 else 0.0,
        measured_k_um2=_sum_or_none(f.measured_k_um2 for f in figs),
        measured_k_plain_um2=_sum_or_none(f.measured_k_plain_um2 for f in figs))
