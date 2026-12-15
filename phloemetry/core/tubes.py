"""Several sieve tubes in one image.

A result holds flat lists of tubes, plates and pores, linked by id
(``plate.tube_id``, ``pore.plate_id``). Most micrographs frame one sieve tube,
and everything written before this module read ``tubes[0]`` and summed over the
plates. That is wrong as soon as an image holds two tubes: conductivity is a
property of one tube, and two tubes side by side do not add.

The functions here are the one place that knows how to take a result apart by
tube and how to edit one tube without touching the others. The GUI, the
exports and the tests all go through them. A result with a single tube passes
through :func:`tube_views` unchanged (the same object comes back), so nothing
about single-tube images moves.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from . import measure as measure_ops
from . import stats as stats_ops
from .schema import ImageAnalysisResult, PlateMeasurement, PoreMeasurement


def tube_views(result: ImageAnalysisResult) -> list[ImageAnalysisResult]:
    """One result per sieve tube: that tube, its plate and the plate's pores.

    * One tube (or none): ``[result]``, the object itself.
    * Several tubes: a shallow copy per tube, in ``result.tubes`` order, each
      with ``image_stats`` recomputed over its own pores.
    * A plate whose ``tube_id`` names no tube joins the only tube when there is
      exactly one, and otherwise gets a view of its own without a tube.
    * A pore whose ``plate_id`` names no plate is counted in the first view,
      as the image-level statistics always counted it.
    """
    tube_ids = {t.id for t in result.tubes}
    groups: list[tuple[list, list[PlateMeasurement]]] = [
        ([t], [pl for pl in result.plates if pl.tube_id == t.id]) for t in result.tubes]
    orphans = [pl for pl in result.plates if pl.tube_id not in tube_ids]
    if orphans:
        if len(groups) == 1:
            groups[0][1].extend(orphans)
        else:
            groups.extend(([], [pl]) for pl in orphans)
    if len(groups) <= 1:
        return [result]

    plate_group = {pl.id: gi for gi, (_t, pls) in enumerate(groups) for pl in pls}
    pores: list[list[PoreMeasurement]] = [[] for _ in groups]
    for p in result.pores:
        pores[plate_group.get(p.plate_id, 0)].append(p)
    return [result.model_copy(update={
        "tubes": tubes, "plates": plates, "pores": prs,
        "image_stats": stats_ops.compute_pore_stats(prs)})
        for (tubes, plates), prs in zip(groups, pores)]


def has_several_tubes(result: Optional[ImageAnalysisResult]) -> bool:
    return result is not None and len(tube_views(result)) > 1


def view_tube_id(view: ImageAnalysisResult) -> Optional[int]:
    """The id of the tube a view from :func:`tube_views` is about, if any."""
    return view.tubes[0].id if view.tubes else None


def plates_of(result: ImageAnalysisResult, tube_id: Optional[int]) -> list[PlateMeasurement]:
    return [pl for pl in result.plates if pl.tube_id == tube_id]


def next_id(items) -> int:
    """The next free id in a list of tubes, plates or pores."""
    return max((it.id for it in items), default=0) + 1


def tube_at(result: ImageAnalysisResult, point) -> Optional[int]:
    """Id of the tube whose outline contains ``point`` (image pixels), if any.

    Where outlines overlap, the smaller tube wins: it is the more specific one.
    """
    import cv2
    hits = []
    for t in result.tubes:
        if len(t.polygon) < 3:
            continue
        contour = np.array([[int(round(x)), int(round(y))] for x, y in t.polygon], dtype=np.int32)
        if cv2.pointPolygonTest(contour, (float(point[0]), float(point[1])), False) >= 0:
            hits.append((t.area_um2, t.id))
    return min(hits)[1] if hits else None


def tube_overlapping(result: ImageAnalysisResult, polygon, shape: tuple[int, int],
                     *, min_share: float = 0.2) -> Optional[int]:
    """Id of the tube a drawn ``polygon`` belongs to, or None if it is a new one.

    The tube with the largest area in common wins, provided the common area is
    at least ``min_share`` of the smaller of the two shapes. A redraw of a tube
    overlaps the old outline almost entirely; a new tube drawn beside it shares
    at most a sliver along the wall, which the threshold ignores.
    """
    drawn = measure_ops.polygon_to_mask(polygon, shape)
    n_drawn = int(drawn.sum())
    if n_drawn == 0:
        return None
    best, best_common = None, 0
    for t in result.tubes:
        if len(t.polygon) < 3:
            continue
        mask = measure_ops.polygon_to_mask(t.polygon, shape)
        common = int((mask & drawn).sum())
        if common > best_common and common >= min_share * min(n_drawn, int(mask.sum())):
            best, best_common = t.id, common
    return best


def other_tubes_mask(result: ImageAnalysisResult, tube_id: Optional[int],
                     shape: tuple[int, int]) -> np.ndarray:
    """Pixels inside any tube other than ``tube_id``."""
    out = np.zeros(shape, dtype=bool)
    for t in result.tubes:
        if t.id != tube_id and len(t.polygon) >= 3:
            out |= measure_ops.polygon_to_mask(t.polygon, shape)
    return out


def remove_tube(result: ImageAnalysisResult, tube_id: int) -> int:
    """Delete a tube with its plate and that plate's pores. Returns pores removed."""
    plate_ids = {pl.id for pl in result.plates if pl.tube_id == tube_id}
    before = len(result.pores)
    result.pores = [p for p in result.pores if p.plate_id not in plate_ids]
    result.plates = [pl for pl in result.plates if pl.id not in plate_ids]
    result.tubes = [t for t in result.tubes if t.id != tube_id]
    return before - len(result.pores)


def drop_plates_of(result: ImageAnalysisResult, tube_id: Optional[int]) -> list[int]:
    """Remove a tube's plates and their pores, keeping the tube. Returns the plate ids."""
    plate_ids = [pl.id for pl in result.plates if pl.tube_id == tube_id]
    gone = set(plate_ids)
    result.pores = [p for p in result.pores if p.plate_id not in gone]
    result.plates = [pl for pl in result.plates if pl.id not in gone]
    return plate_ids
