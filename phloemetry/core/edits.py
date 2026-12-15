"""Keeping the reviewer's pore edits when a tube or plate is redrawn.

Redrawing a sieve tube or a sieve plate re-runs the pore detector inside the
new outline, because what the old outline held says nothing about a region it
left out. The detector knows nothing of what the reviewer did to the pores
before: pores they added, pores they excluded or included by hand, and pores
they deleted. This module puts those edits back on top of the fresh detection.

The rule is that the reviewer's word about a pore stands:

* a pore the reviewer added (``source`` ``manual``) or switched on or off
  (``source`` ``corrected``) is kept as it is;
* a freshly detected pore that coincides with a kept pore is dropped, so the
  kept one is not counted twice;
* a freshly detected pore that coincides with a pore the reviewer deleted is
  dropped too. The footprints of deleted pores are remembered on the result
  (``ImageAnalysisResult.removed_pores``).

Two pores coincide when the centre of one lies inside the other, or when at
least half of the detected pore lies on the other.

A kept pore that the new outline leaves outside is not thrown away. It is
excluded with the reason "outside plate" and is included again when a later
outline takes it back in.

A plate the reviewer drew outlives a tube redraw in the same way
(:func:`drawn_plate_in`): it stays the plate, cut back to the new tube where it
reaches beyond it, and the pores are detected inside it. Only when less than
half of it lies in the new tube is the tube taken to be somewhere else and the
plate found afresh.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import cv2
import numpy as np

from .occlusion import COVERED_REASON
from .schema import MeasurementSource, PoreMeasurement

#: Why a kept pore is excluded when the redrawn outline leaves it outside.
OUTSIDE_REASON = "outside plate"
#: Exclusions that follow from where a pore lies, not from a decision about the
#: pore itself. They are worked out again after every redraw.
SITUATIONAL = (OUTSIDE_REASON, COVERED_REASON)
#: Share of a detected pore that must lie on a kept or deleted one to coincide.
MIN_OVERLAP = 0.5
#: Share of a drawn plate that must lie in a redrawn tube for the plate to be kept.
MIN_PLATE_SHARE = 0.5


def is_user_edit(pore: PoreMeasurement) -> bool:
    """Whether the reviewer added this pore or changed its state."""
    return pore.source in (MeasurementSource.MANUAL, MeasurementSource.CORRECTED)


def _contour(polygon) -> np.ndarray:
    return np.round(np.asarray(polygon, float)).astype(np.int32).reshape(-1, 2)


def _centre(polygon) -> tuple[float, float]:
    c = _contour(polygon)
    m = cv2.moments(c)
    if m["m00"]:
        return m["m10"] / m["m00"], m["m01"] / m["m00"]
    return float(c[:, 0].mean()), float(c[:, 1].mean())


def _inside(contour: np.ndarray, point) -> bool:
    return len(contour) >= 3 and cv2.pointPolygonTest(
        contour, (float(point[0]), float(point[1])), False) >= 0


def coincides(polygon, taken: np.ndarray, centres: Sequence[tuple[float, float]]) -> bool:
    """Whether ``polygon`` coincides with one of the footprints filled in ``taken``.

    ``centres`` are the centres of those footprints.
    """
    c = _contour(polygon)
    if len(c) < 3:
        return False
    h, w = taken.shape
    x0, y0 = max(int(c[:, 0].min()), 0), max(int(c[:, 1].min()), 0)
    x1, y1 = min(int(c[:, 0].max()) + 1, w), min(int(c[:, 1].max()) + 1, h)
    if x1 <= x0 or y1 <= y0:
        return False
    own = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillPoly(own, [c - (x0, y0)], 1)
    n = int(own.sum())
    if n and (own.astype(bool) & taken[y0:y1, x0:x1].astype(bool)).sum() >= MIN_OVERLAP * n:
        return True
    cx, cy = _centre(polygon)
    xi, yi = int(round(cx)), int(round(cy))
    if 0 <= yi < h and 0 <= xi < w and taken[yi, xi]:
        return True
    return any(_inside(c, pt) for pt in centres)


def footprint_mask(polygons, shape: tuple[int, int]) -> np.ndarray:
    m = np.zeros(shape, np.uint8)
    for poly in polygons:
        c = _contour(poly)
        if len(c) >= 3:
            cv2.fillPoly(m, [c], 1)
    return m


@dataclass
class Carried:
    """What :func:`carry_pore_edits` did."""

    pores: list[PoreMeasurement] = field(default_factory=list)   # detected, then kept
    kept: list[PoreMeasurement] = field(default_factory=list)    # the reviewer's pores
    outside: int = 0            # kept pores the new outline leaves outside
    superseded: int = 0         # detections dropped for a kept pore
    removed_again: int = 0      # detections dropped for a deleted pore

    def summary(self) -> str:
        """One sentence for the status bar, empty when no edit was involved."""
        parts = []
        if self.kept:
            parts.append(f"kept {len(self.kept)} pore(s) you added or changed")
        if self.removed_again:
            parts.append(f"left out {self.removed_again} pore(s) you had deleted")
        text = ("; ".join(parts)).capitalize()
        if self.outside:
            text += (f" ({self.outside} now outside the outline, excluded)" if text
                     else f"{self.outside} of your pore(s) now outside the outline, excluded")
        return text + "." if text else ""


def carry_pore_edits(detected: Sequence[PoreMeasurement],
                     previous: Sequence[PoreMeasurement],
                     removed: Sequence, limit_polygon,
                     shape: tuple[int, int], *, start_id: int = 1,
                     plate_id: int | None = None) -> Carried:
    """Put the reviewer's pore edits back on a fresh detection.

    ``detected`` are the pores the detector just found in the redrawn region,
    ``previous`` the pores the region held before, ``removed`` the footprints
    of pores the reviewer deleted, and ``limit_polygon`` the outline a pore
    must lie in to count (the plate the reviewer drew, or the tube). Ids are
    given afresh from ``start_id``: the detected pores first, then the kept
    ones.
    """
    kept = [p.model_copy(deep=True) for p in previous if is_user_edit(p)]
    limit = _contour(limit_polygon)
    outside = 0
    for p in kept:
        if p.excluded and p.exclude_reason in SITUATIONAL:
            p.excluded, p.exclude_reason = False, ""
        if not _inside(limit, p.centroid_px):
            outside += 1
            if not p.excluded:
                p.excluded, p.exclude_reason = True, OUTSIDE_REASON

    kept_polys = [p.polygon for p in kept if len(p.polygon) >= 3]
    gone_polys = [poly for poly in removed if len(poly) >= 3]
    kept_mask, gone_mask = footprint_mask(kept_polys, shape), footprint_mask(gone_polys, shape)
    kept_centres = [tuple(p.centroid_px) for p in kept if len(p.polygon) >= 3]
    gone_centres = [_centre(poly) for poly in gone_polys]

    out = Carried(kept=kept, outside=outside)
    fresh = []
    for d in detected:
        if kept_polys and coincides(d.polygon, kept_mask, kept_centres):
            out.superseded += 1
        elif gone_polys and coincides(d.polygon, gone_mask, gone_centres):
            out.removed_again += 1
        else:
            fresh.append(d)
    pid = start_id
    for p in fresh + kept:
        p.id = pid
        if plate_id is not None:
            p.plate_id = plate_id
        pid += 1
    out.pores = fresh + kept
    return out


def forget_removed(removed: list, polygon, shape: tuple[int, int]) -> list:
    """The deleted footprints that do not coincide with a pore just added.

    Adding a pore where one was deleted takes the deletion back.
    """
    if not removed:
        return []
    mask = footprint_mask([polygon], shape)
    centre = [_centre(polygon)]
    return [poly for poly in removed if not coincides(poly, mask, centre)]


def hull_with(plate_polygon, pores: Sequence[PoreMeasurement], region_polygon,
              shape: tuple[int, int]) -> np.ndarray:
    """A hull plate grown to take in the included ``pores``, within the region.

    Where the plate is the convex hull of the pores, a pore the reviewer added
    and the detector does not find belongs to that hull like any other. Only
    what the pores add beyond the plate's own convex hull is added, so a plate
    whose cut end follows its real edge (:mod:`phloemetry.core.cut_edge`) keeps
    that edge and is not filled out to a chord.
    """
    from .segmentation import convex_hull_mask
    region = footprint_mask([region_polygon], shape).astype(bool)
    plate = footprint_mask([plate_polygon], shape).astype(bool)
    polys = [p.polygon for p in pores if not p.excluded and len(p.polygon) >= 3]
    if not polys:
        return plate & region
    added = footprint_mask(polys, shape).astype(bool)
    grown = convex_hull_mask(plate | added) & ~convex_hull_mask(plate)
    return (plate | grown | added) & region


def drawn_plate_in(plate_polygon, tube_polygon, shape: tuple[int, int]):
    """The part of a drawn plate that lies in a redrawn tube.

    Returns ``(mask, unchanged)``: the plate inside the tube and whether the
    tube leaves the plate as it was. Returns None when less than
    :data:`MIN_PLATE_SHARE` of the plate lies in the tube.
    """
    full = footprint_mask([plate_polygon], shape).astype(bool)
    n = int(full.sum())
    if not n:
        return None
    inside = full & footprint_mask([tube_polygon], shape).astype(bool)
    kept = int(inside.sum())
    if kept < MIN_PLATE_SHARE * n:
        return None
    return inside, kept == n
