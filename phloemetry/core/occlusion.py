"""Material lying over a sieve plate (occlusions).

A sieve plate is often partly covered: a flap of cell wall folded over it, a
strand crossing it, a blob of cell content sitting on it. The covered part is
plate, but its pores cannot be seen, so the plate outline a reviewer draws (and
the one a plate model learns) goes around it. That leaves a notch or a band in
the outline, bright and solid, with plate on most of its border.

A plate that was cut through leaves a gap in the outline too, but that gap is
dark (the lumen behind it shows) and is handled by the cut-through estimate
(:mod:`phloemetry.core.reconstruct`). The two are told apart by brightness.

Nothing here changes a measurement by itself. :func:`find_occlusions` proposes
regions; what is done with one is the reviewer's choice (:data:`TREATMENTS`),
applied by :func:`apply_treatments`.

A cover can also sit in the middle of a plate, touching no wall. No outline can
go around that, and :func:`find_occlusions` (which looks at what the outline
leaves out) cannot see it. The reviewer draws it instead
(:func:`drawn_record`). A drawn cover lies inside the plate outline, so it is a
hole in the plate: the outline stays as it is and the measured plate area is
the outline's area less the covered parts that are left out. The same rule
serves both kinds: where the outline already goes around a cover, the
subtraction removes nothing.

Pores cannot be seen through a cover, so a pore the detector reports under one
is excluded while the cover stands (:func:`sync_pores`).
"""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np
from scipy import ndimage as ndi

from .schema import Calibration, MeasurementSource, PlateMeasurement, PlateOcclusion

#: What a reviewer can decide about a proposed occlusion.
#:
#: * ``ask``       not decided yet. Measured as ``exclude`` until it is.
#: * ``exclude``   the covered part is left out: plate area, porosity and k
#:                 describe the visible plate only.
#: * ``estimate``  as ``exclude`` for the measured figures, and the whole-plate
#:                 totals are reported beside them, with the covered part
#:                 assumed to carry pores like the visible part.
#: * ``complete``  the covered part is counted as plate without pores: the
#:                 plate outline is extended over it and no pores are added.
#: * ``dismissed`` not an occlusion (a false detection). The plate is left as
#:                 it was found and the region is not shown again.
TREATMENTS = ("ask", "exclude", "estimate", "complete", "dismissed")
#: Treatments under which the covered part is not counted as plate.
LEFT_OUT = ("ask", "exclude", "estimate")
#: Treatments under which the region is a cover at all.
ACTIVE = LEFT_OUT + ("complete",)
#: Why a pore under a cover is excluded. Pores carrying this reason are the
#: ones :func:`sync_pores` put there, and the only ones it brings back.
COVERED_REASON = "under covered part"

#: Smaller candidates are irregularities of the outline, not covers.
MIN_AREA_UM2 = 1.0
#: ... and so are ones below this share of the visible plate.
MIN_PLATE_SHARE = 0.03
#: Slivers thinner than this are removed before candidates are measured.
OPEN_UM = 0.4
#: Share of a candidate's border that must lie on the plate. A notch or a band
#: has plate on most sides; the strip between a plate and the tube wall has it
#: on one side only and is not a cover.
MIN_PLATE_BORDER = 0.55
#: Where the candidate's median grey must lie between the pore level (0) and
#: the level of the plate's web (1) to count as solid material over the plate.
MIN_BRIGHTNESS = 0.6


def _levels(gray: np.ndarray, plate: np.ndarray, pores: np.ndarray) -> Optional[tuple[float, float]]:
    """Median grey of the pores and of the plate between them, or None."""
    inside = plate & pores
    web = plate & ~cv2.dilate(pores.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    if inside.sum() < 20 or web.sum() < 20:
        return None
    lo, hi = float(np.median(gray[inside])), float(np.median(gray[web]))
    return (lo, hi) if hi - lo >= 8 else None


def find_occlusions(gray: np.ndarray, plate: np.ndarray, tube: np.ndarray,
                    pores: np.ndarray, cal: Calibration) -> list[np.ndarray]:
    """Parts of the tube that look like material covering the plate.

    ``plate`` is the visible plate (the outline around what can be seen),
    ``tube`` the sieve tube and ``pores`` the pore mask, all boolean and the
    size of ``gray``. Returns one boolean mask per proposed occlusion, largest
    first; an empty list when there is none or the plate gives no grey levels
    to judge by.
    """
    plate, tube, pores = plate.astype(bool), tube.astype(bool), pores.astype(bool)
    um = float(cal.um_per_px_x)
    if not plate.any() or um <= 0:
        return []
    levels = _levels(gray, plate, pores)
    if levels is None:
        return []
    lo, hi = levels
    from .segmentation import convex_hull_mask
    gap = convex_hull_mask(plate) & tube & ~plate
    k = max(3, int(round(OPEN_UM / um)) | 1)
    gap = cv2.morphologyEx(gap.astype(np.uint8), cv2.MORPH_OPEN,
                           cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0
    labels, n = ndi.label(gap)
    plate_um2 = plate.sum() * um * um
    r = max(1, int(round(0.08 / um)))
    ring_k = np.ones((2 * r + 1, 2 * r + 1), np.uint8)
    found = []
    for i in range(1, n + 1):
        m = labels == i
        area = m.sum() * um * um
        if area < MIN_AREA_UM2 or area < MIN_PLATE_SHARE * plate_um2:
            continue
        if (float(np.median(gray[m])) - lo) / (hi - lo) < MIN_BRIGHTNESS:
            continue                        # dark: a gap in the plate, not a cover
        ring = (cv2.dilate(m.astype(np.uint8), ring_k) > 0) & ~m
        if (ring & plate).sum() < MIN_PLATE_BORDER * max(1, ring.sum()):
            continue                        # beside the plate, not in it
        found.append((area, m))
    return [m for _a, m in sorted(found, key=lambda t: -t[0])]


def plate_with(plate: np.ndarray, occlusions: list[np.ndarray], cal: Calibration) -> np.ndarray:
    """The plate extended over the given occlusions (treatment ``complete``)."""
    out = plate.astype(bool).copy()
    for m in occlusions:
        out |= m.astype(bool)
    # The candidates were opened, which leaves a seam a pixel or two wide
    # between a cover and the plate around it.
    k = max(3, int(round(OPEN_UM / float(cal.um_per_px_x))) | 1)
    closed = cv2.morphologyEx(out.astype(np.uint8), cv2.MORPH_CLOSE,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0
    return ndi.binary_fill_holes(closed)


def whole_plate_estimate(visible_area_um2: float, covered_area_um2: float,
                         pore_count: int, pore_area_um2: float) -> dict:
    """Whole-plate totals when the covered part is assumed to be like the rest.

    The covered part gets the visible plate's pore density and porosity, so
    the porosity itself does not change; the plate area, the pore count and
    the total pore area grow by the same factor.
    """
    if visible_area_um2 <= 0:
        return {"plate_area_um2": covered_area_um2, "pore_count": float(pore_count),
                "pore_area_um2": pore_area_um2, "factor": 1.0}
    f = 1.0 + covered_area_um2 / visible_area_um2
    return {"plate_area_um2": visible_area_um2 + covered_area_um2,
            "pore_count": pore_count * f, "pore_area_um2": pore_area_um2 * f, "factor": f}


def _fill(polygon, shape: tuple[int, int]) -> np.ndarray:
    m = np.zeros(shape, np.uint8)
    if len(polygon) >= 3:
        cv2.fillPoly(m, [np.round(np.asarray(polygon, float)).astype(np.int32)], 1)
    return m.astype(bool)


def records_from_masks(masks: list[np.ndarray], cal: Calibration,
                       treatment: str = "ask") -> list[PlateOcclusion]:
    """Occlusion records (polygon, area) for the masks :func:`find_occlusions` returned."""
    from . import measure as measure_ops
    out = []
    for m in masks:
        mm = measure_ops.measure_mask(m, cal)
        if mm is None or len(mm.polygon) < 3:
            continue
        out.append(PlateOcclusion(id=len(out) + 1, polygon=mm.polygon, area_um2=mm.area_um2,
                                  treatment=treatment if treatment in TREATMENTS else "ask",
                                  source=MeasurementSource.AUTO))
    return out


def drawn_record(plate: PlateMeasurement, mask: np.ndarray, cal: Calibration,
                 treatment: str = "ask") -> Optional[PlateOcclusion]:
    """A covered part the reviewer drew, as a new record on ``plate``, or None.

    ``mask`` is the drawn region (already clipped to the sieve tube). The record
    is appended to ``plate.occlusions`` with the next free id and source
    ``manual``. Call :func:`apply_treatments` and :func:`sync_pores` afterwards.
    """
    from . import measure as measure_ops
    mm = measure_ops.measure_mask(mask, cal)
    if mm is None or len(mm.polygon) < 3:
        return None
    rec = PlateOcclusion(
        id=max((o.id for o in plate.occlusions), default=0) + 1, polygon=mm.polygon,
        area_um2=mm.area_um2, treatment=treatment if treatment in TREATMENTS else "ask",
        source=MeasurementSource.MANUAL)
    plate.occlusions.append(rec)
    return rec


def left_out_mask(plate: PlateMeasurement, shape: tuple[int, int]) -> np.ndarray:
    """The covered parts of ``plate`` that are not counted as plate, as one mask."""
    out = np.zeros(shape, bool)
    for o in plate.occlusions:
        if o.treatment in LEFT_OUT:
            out |= _fill(o.polygon, shape)
    return out


def apply_treatments(plate: PlateMeasurement, shape: tuple[int, int], cal: Calibration) -> bool:
    """Set the measured outline and area of ``plate`` from its occlusions' treatments.

    The outline is the visible plate, extended over every occlusion treated as
    ``complete``. The area is the outline's area less the parts of it covered
    by an occlusion that is left out (``ask``, ``exclude``, ``estimate``): for a
    cover in the middle of the plate that is a hole, for one the outline
    already goes around it is nothing. Perimeter and centroid follow the
    outline. Returns True when the outline changed. Pore statistics, k and the
    estimates built on them depend on the plate area and must be recomputed by
    the caller.
    """
    from . import measure as measure_ops
    if not plate.occlusions and not plate.visible_polygon:
        return False
    if not plate.visible_polygon:
        # First record on this plate: what it measures now is the plate as found.
        plate.visible_polygon = list(plate.polygon)
        plate.visible_area_um2 = float(plate.area_um2)
    visible = _fill(plate.visible_polygon, shape)
    # Only a cover that reaches beyond the outline extends it. One inside the
    # plate is already within the outline, which is then left exactly as it is.
    add = [m for m in (_fill(o.polygon, shape) for o in plate.occlusions
                       if o.treatment == "complete") if (m & ~visible).any()]
    outline = plate_with(visible, add, cal) if add else visible
    mm = measure_ops.measure_mask(outline, cal)
    if mm is None:
        return False
    # With nothing to add the stored outline is put back exactly, not a
    # re-traced copy of it, and so is the area that was measured for it.
    polygon = mm.polygon if add else list(plate.visible_polygon)
    changed = polygon != plate.polygon
    plate.polygon = polygon
    if add or changed:
        plate.perimeter_um, plate.centroid_px = mm.perimeter_um, mm.centroid_px
    found = getattr(plate, "visible_area_um2", None)
    area = mm.area_um2 if add or found is None else float(found)
    hole_px = int((left_out_mask(plate, shape) & outline).sum())
    um = float(cal.um_per_px_x) * float(cal.um_per_px_y)
    plate.area_um2 = max(0.0, area - hole_px * um)
    # Where each part lies: what is inside the outline as found is plate area
    # already, and only what is beyond it can add area.
    for o in plate.occlusions:
        o.inside_area_um2 = float((_fill(o.polygon, shape) & visible).sum()) * um
    if not plate.occlusions:
        # The last record is gone: the plate is as it was found again, and
        # nothing needs keeping beside it.
        plate.visible_polygon, plate.visible_area_um2 = [], None
    return changed


def sync_pores(plate: PlateMeasurement, pores) -> int:
    """Exclude the pores of ``plate`` that lie under a cover; bring back the rest.

    ``pores`` are the plate's own pores. An included pore whose centre is under
    an occlusion that stands (any treatment but ``dismissed``) is excluded with
    :data:`COVERED_REASON`: nothing can be seen through the cover, whatever the
    detector reported there. A pore excluded for that reason and no longer
    under a cover is included again. Pores excluded for any other reason are
    left alone. Returns how many pores changed.
    """
    covers = [np.round(np.asarray(o.polygon, float)).astype(np.int32)
              for o in plate.occlusions if o.treatment in ACTIVE and len(o.polygon) >= 3]

    def under(p) -> bool:
        pt = (float(p.centroid_px[0]), float(p.centroid_px[1]))
        return any(cv2.pointPolygonTest(c, pt, False) >= 0 for c in covers)

    n = 0
    for p in pores:
        if not p.excluded and under(p):
            p.excluded, p.exclude_reason = True, COVERED_REASON
            n += 1
        elif p.excluded and p.exclude_reason == COVERED_REASON and not under(p):
            p.excluded, p.exclude_reason = False, ""
            n += 1
    return n


def remove(plate: PlateMeasurement, occlusion_id: int) -> bool:
    """Take one occlusion record off ``plate`` (a drawn one the reviewer withdrew)."""
    keep = [o for o in plate.occlusions if o.id != occlusion_id]
    gone = len(keep) != len(plate.occlusions)
    plate.occlusions = keep
    return gone


def at(result, point) -> Optional[tuple[PlateMeasurement, PlateOcclusion]]:
    """The standing occlusion under ``point`` (image pixels), with its plate, if any."""
    pt = (float(point[0]), float(point[1]))
    for pl in result.plates:
        for o in getattr(pl, "occlusions", []) or []:
            if o.treatment in ACTIVE and len(o.polygon) >= 3:
                c = np.round(np.asarray(o.polygon, float)).astype(np.int32)
                if cv2.pointPolygonTest(c, pt, False) >= 0:
                    return pl, o
    return None


def set_treatment(plate: PlateMeasurement, treatment: str,
                  occlusion_id: Optional[int] = None) -> None:
    """Record a decision for one occlusion of ``plate``, or for all of them."""
    if treatment not in TREATMENTS:
        raise ValueError(f"unknown occlusion treatment: {treatment!r}")
    for o in plate.occlusions:
        if occlusion_id is None or o.id == occlusion_id:
            o.treatment = treatment


def pending(result) -> list[PlateMeasurement]:
    """Plates of ``result`` with an occlusion nobody has decided about yet."""
    return [pl for pl in result.plates
            if any(o.treatment == "ask" for o in getattr(pl, "occlusions", []) or [])]


def whole_plate(plate: PlateMeasurement) -> Optional[dict]:
    """Whole-plate totals for the occlusions treated as ``estimate``, or None.

    Read from the plate's ``cover_estimate`` record (pipeline.
    compute_plate_cover_estimate), where the areas are worked out on masks and
    the pores per radial band. ``area_added_um2`` is what the covered parts add
    to the plate area: nothing for a part inside the plate outline, its area
    for one the outline goes around. Without the record (a result that was not
    recomputed) the covered part is given the seen plate's pore density.
    """
    covered = plate.covered_area_um2("estimate")
    if covered <= 0:
        return None
    ce = getattr(plate, "cover_estimate", None)
    outline = float(plate.visible_area_um2 if plate.visible_area_um2 is not None else plate.area_um2)
    if ce is not None and ce.ok and ce.reconstructed_area_um2:
        extra_n = float(ce.estimated_missing_pores or 0.0)
        extra_a = float(ce.estimated_missing_pore_area_um2 or 0.0)
        whole = float(ce.reconstructed_area_um2)
        return {"plate_area_um2": whole, "pore_count": plate.stats.count + extra_n,
                "pore_area_um2": plate.stats.total_pore_area_um2 + extra_a,
                "factor": whole / plate.area_um2 if plate.area_um2 > 0 else 1.0,
                "covered_area_um2": covered, "estimated_pores": extra_n,
                "estimated_pore_area_um2": extra_a,
                "area_added_um2": max(0.0, whole - outline)}
    out = dict(whole_plate_estimate(plate.area_um2, covered, plate.stats.count,
                                    plate.stats.total_pore_area_um2), covered_area_um2=covered)
    out["estimated_pores"] = out["pore_count"] - plate.stats.count
    out["estimated_pore_area_um2"] = out["pore_area_um2"] - plate.stats.total_pore_area_um2
    out["area_added_um2"] = max(0.0, out["plate_area_um2"] - outline)
    return out


def standing_mask(plate: PlateMeasurement, shape: tuple[int, int]) -> np.ndarray:
    """Every covered part of ``plate`` that stands (any treatment but dismissed)."""
    out = np.zeros(shape, bool)
    for o in plate.occlusions:
        if o.treatment in ACTIVE:
            out |= _fill(o.polygon, shape)
    return out
