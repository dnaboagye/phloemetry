"""Classical segmentation of the central sieve tube and its sieve plate.

Model (confirmed from reference imagery)
----------------------------------------
* Each micrograph frames **one central sieve tube**: a cell whose bright wall
  ring encloses a darker lumen.
* That tube is **identified by its sieve plate** — the region bearing the dark
  sieve pores. Neighbouring cells may be partly visible but are not analyzed.

Pipeline
--------
1. Detect dark pores everywhere (``pores.detect_dark_blob_mask``).
2. Segment bright **walls** (Otsu). The non-wall connected regions are candidate
   cell lumina.
3. Choose the cell containing the most pore area as **the sieve tube**; fill it.
   If wall gaps merge the central cell with the image border (no clean cell),
   fall back to the convex hull of the pore cluster.
4. The **sieve plate** defaults to the convex hull of the tube's pores (the
   porous end-wall region); the user can redraw it.

Everything here is a first estimate meant to be reviewed/corrected in the GUI.
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.segmentation import watershed

from .schema import Calibration, SegmentationParams


def segment_walls(gray: np.ndarray, cal: Calibration) -> np.ndarray:
    """Bright cell-wall material via Otsu, with light morphological cleanup."""
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    walls = binary > 0
    r = max(1, int(round(0.15 * cal.px_per_um)))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    walls = cv2.morphologyEx(walls.astype(np.uint8), cv2.MORPH_CLOSE, k)
    return walls.astype(bool)


def _touches_border(mask: np.ndarray) -> bool:
    return bool(mask[0, :].any() or mask[-1, :].any() or mask[:, 0].any() or mask[:, -1].any())


def convex_hull_mask(mask: np.ndarray) -> np.ndarray:
    """Filled convex hull of all foreground pixels (empty if none)."""
    m = (mask.astype(np.uint8) > 0)
    if not m.any():
        return np.zeros(mask.shape, dtype=bool)
    ys, xs = np.nonzero(m)
    pts = np.column_stack([xs, ys]).astype(np.int32)
    hull = cv2.convexHull(pts)
    out = np.zeros(mask.shape, dtype=np.uint8)
    cv2.fillConvexPoly(out, hull, 1)
    return out.astype(bool)


def regular_tube(mask: np.ndarray, cal: Calibration, *, open_um: float = 1.5) -> np.ndarray:
    """A learned tube mask as a smooth outline: spurs trimmed, then its convex hull.

    A sieve tube images as a round, oval or polygonal cell. Of 147 reviewed
    tube outlines, 139 fill at least 97 % of their own convex hull (median
    99.5 %). A network mask is ragged by comparison (down to 69 %): inlets where
    it lost confidence, spurs where it leaked through a gap in the wall. Neither
    is tube shape, so the outline handed on is the convex hull of the mask after
    an opening of radius ``open_um`` has removed anything thinner than twice
    that. The opening only decides which pixels the hull is drawn around; if it
    would erase the mask (a very small tube) the hull of the whole mask is used.

    On the reviewed set this raised mean tube IoU from 0.895 to 0.900 (locked
    test images 0.844 to 0.850), with the largest single loss 0.03. A tube that
    really is concave comes out filled in and needs the Tube tool.
    """
    m = np.asarray(mask, dtype=bool)
    if not m.any():
        return m
    r = max(1, int(round(open_um * cal.px_per_um)))
    box = _bbox(m, pad=0)
    crop = cv2.copyMakeBorder(m[box].astype(np.uint8), r + 1, r + 1, r + 1, r + 1,
                              cv2.BORDER_CONSTANT)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    opened = cv2.morphologyEx(crop, cv2.MORPH_OPEN, k)[r + 1:-(r + 1), r + 1:-(r + 1)] > 0
    if opened.any():
        labels, n = ndi.label(opened)
        if n > 1:
            sizes = np.bincount(labels.ravel())
            sizes[0] = 0
            opened = labels == int(sizes.argmax())
        core = np.zeros(m.shape, dtype=bool)
        core[box] = opened
    else:
        core = m
    return convex_hull_mask(core)


def clean_region_mask(mask: np.ndarray, cal: Calibration, *,
                      min_area_um2: float = 4.0, close_um: float = 0.5) -> np.ndarray | None:
    """Tidy a learned region probability mask into a single solid region.

    Keeps the largest connected component, closes small gaps, and fills interior
    holes (so pore holes inside a plate/tube do not punch through the region).
    Returns ``None`` if nothing survives the minimum-area gate. Used to turn the
    model's tube/plate channels into usable masks.
    """
    m = np.asarray(mask, dtype=bool)
    if not m.any():
        return None
    r = max(1, int(round(close_um * cal.px_per_um)))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, k).astype(bool)
    labels, n = ndi.label(m)
    if n == 0:
        return None
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0                                    # ignore background
    best = int(sizes.argmax())
    comp = ndi.binary_fill_holes(labels == best)
    area_um2 = int(comp.sum()) * cal.area_um2_per_px2
    if area_um2 < min_area_um2:
        return None
    return comp


def select_region_component(mask: np.ndarray, anchor: np.ndarray | None, cal: Calibration, *,
                            min_area_um2: float = 8.0, close_um: float = 0.5,
                            min_anchor_share: float = 0.0) -> np.ndarray | None:
    """The connected part of a learned region mask that belongs to ``anchor``.

    A whole-frame region model marks every plate-bearing tube it sees, so the
    largest component is not necessarily the one being analysed. This keeps the
    component that overlaps ``anchor`` (the chosen pore field) most, closes
    small gaps and fills holes. Returns ``None`` if nothing of at least
    ``min_area_um2`` survives.

    With ``min_anchor_share`` > 0 the chosen component must hold at least that
    share of the anchor, otherwise ``None`` is returned: a region mask that
    misses the pore field has marked some other cell, and the caller should
    fall back to another route. With the default 0, or without an anchor, the
    largest component is taken when nothing overlaps.
    """
    m = np.asarray(mask, dtype=bool)
    if not m.any():
        return None
    r = max(1, int(round(close_um * cal.px_per_um)))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, k).astype(bool)
    labels, n = ndi.label(m)
    if n == 0:
        return None
    idx = np.arange(1, n + 1)
    best = 0
    if anchor is not None and np.any(anchor):
        anchor = np.asarray(anchor, dtype=bool)
        overlap = ndi.sum(anchor, labels, idx)
        if overlap.max() > 0:
            best = int(idx[int(np.argmax(overlap))])
        if min_anchor_share > 0 and overlap.max() < min_anchor_share * anchor.sum():
            return None
    if not best:
        best = int(idx[int(np.argmax(ndi.sum(m, labels, idx)))])
    comp = ndi.binary_fill_holes(labels == best)
    if int(comp.sum()) * cal.area_um2_per_px2 < min_area_um2:
        return None
    return comp


def thick_walls(gray: np.ndarray, cal: Calibration, min_thickness_um: float) -> np.ndarray:
    """Bright walls thicker than ``min_thickness_um`` (the cell walls).

    A morphological opening removes the thin bright inter-pore mesh inside a plate
    while keeping the thick cell walls that separate one cell from the next. Used
    as a barrier so pore clustering merges pores within a cell but not across the
    wall into a neighbouring cell.
    """
    walls = segment_walls(gray, cal)
    r = max(1, int(round(0.5 * min_thickness_um * cal.px_per_um)))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    return cv2.morphologyEx(walls.astype(np.uint8), cv2.MORPH_OPEN, k).astype(bool)


def pore_fields(pore_mask: np.ndarray, cal: Calibration, bridge_um: float,
                barrier: np.ndarray | None = None) -> list[np.ndarray]:
    """Every pore *field* in ``pore_mask``, best first.

    Pores of one sieve plate sit close together; dilating by ``bridge_um`` merges
    them into fields. When ``barrier`` (thick cell walls) is given, bridges are
    cut at the walls so a field cannot leak into a neighbouring cell. Each
    returned mask is the subset of ``pore_mask`` in one field.

    Fields are ranked by pore area, biased toward the image centre (the user
    frames the sieve tube of interest centrally), so the first one is the
    central plate even if an off-centre field has somewhat more pore area.
    """
    if not pore_mask.any():
        return []
    r = max(1, int(round(bridge_um * cal.px_per_um)))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    fields = cv2.dilate(pore_mask.astype(np.uint8), k)
    if barrier is not None:
        fields[barrier] = 0
    # Opening severs thin necks (leaks across a broken wall into false positives)
    # while preserving the dense plate core, which is far wider than the neck.
    fields = cv2.morphologyEx(fields, cv2.MORPH_OPEN, k).astype(bool)
    labels, n = ndi.label(fields)
    if n == 0:
        return []
    h, w = pore_mask.shape
    cy0, cx0 = h / 2.0, w / 2.0
    diag = float(np.hypot(h, w))
    scored: list[tuple[float, int]] = []
    owned = np.where(pore_mask, labels, 0)
    ys, xs = np.nonzero(owned)
    labs = owned[ys, xs]
    areas = np.bincount(labs, minlength=n + 1)
    cys = np.bincount(labs, weights=ys, minlength=n + 1)
    cxs = np.bincount(labs, weights=xs, minlength=n + 1)
    for lab in range(1, n + 1):
        area = float(areas[lab])
        if area <= 0:
            continue
        dist = np.hypot(cys[lab] / area - cy0, cxs[lab] / area - cx0) / diag
        scored.append((area * float(np.exp(-2.0 * dist)), lab))
    # Highest score first; on a tie the lower label (the earlier field in scan
    # order) wins, as it always has.
    scored.sort(key=lambda t: (-t[0], t[1]))
    return [owned == lab for _score, lab in scored]


def largest_pore_cluster(pore_mask: np.ndarray, cal: Calibration, bridge_um: float,
                         barrier: np.ndarray | None = None) -> np.ndarray:
    """The pore field of the central plate: the first of :func:`pore_fields`."""
    found = pore_fields(pore_mask, cal, bridge_um, barrier)
    return found[0] if found else np.zeros(pore_mask.shape, dtype=bool)


def _bbox(mask: np.ndarray, pad: int) -> tuple[slice, slice]:
    ys, xs = np.nonzero(mask)
    h, w = mask.shape
    return (slice(max(0, ys.min() - pad), min(h, ys.max() + pad + 1)),
            slice(max(0, xs.min() - pad), min(w, xs.max() + pad + 1)))


def split_region(region: np.ndarray, seeds: list[np.ndarray], gray: np.ndarray,
                 cal: Calibration) -> list[np.ndarray]:
    """Divide ``region`` among ``seeds`` along the brightest ridge between them.

    Used where a learned tube mask covers two neighbouring sieve tubes and the
    plate of each is known (the seeds). A marker watershed on the smoothed
    image grows each plate outward through its own lumen until it meets its
    neighbour on the brightest line between them, which is the shared cell
    wall. Returns one mask per seed, in order; together they tile the region.

    The seeds decide *that* there are several tubes. Brightness only places the
    cut: measured on the reviewed set, the pore-free parts of a single plate
    are as bright as a cell wall, so brightness cannot be the test for whether
    two pore fields are in different cells.
    """
    seeds = [np.asarray(sd, dtype=bool) & region for sd in seeds]
    if not region.any() or not any(sd.any() for sd in seeds):
        return [np.zeros(region.shape, dtype=bool) for _ in seeds]
    box = _bbox(region, pad=2)
    reg = region[box]
    markers = np.zeros(reg.shape, dtype=np.int32)
    for i, sd in enumerate(seeds):
        markers[sd[box]] = i + 1
    sigma = max(1.0, 0.15 * cal.px_per_um)
    elev = cv2.GaussianBlur(gray[box].astype(np.float32), (0, 0), sigma)
    lab = watershed(elev, markers, mask=reg)
    out = []
    for i in range(len(seeds)):
        m = np.zeros(region.shape, dtype=bool)
        m[box] = lab == i + 1
        out.append(m)
    return out


def _merge_weak_boundaries(cells: np.ndarray, walls: np.ndarray,
                           wall_frac: float = 0.35) -> np.ndarray:
    """Merge adjacent watershed cells whose shared boundary is *not* a bright wall.

    Watershed can split one real cell at a narrow dark neck. Since real cells are
    separated only by bright walls, we merge any two adjacent labels whose common
    border lies mostly off the (dilated) wall mask. This recombines artificial
    splits while keeping genuinely wall-separated neighbours distinct.
    """
    n = int(cells.max())
    if n <= 1:
        return cells
    parent = np.arange(n + 1)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    wall_d = cv2.dilate(walls.astype(np.uint8), k) > 0

    keys, walls_on = [], []
    for dy, dx in ((0, 1), (1, 0)):
        a = cells[: cells.shape[0] - dy, : cells.shape[1] - dx]
        b = cells[dy:, dx:]
        wd = wall_d[: wall_d.shape[0] - dy, : wall_d.shape[1] - dx] | wall_d[dy:, dx:]
        m = (a != b) & (a > 0) & (b > 0)
        aa, bb = a[m], b[m]
        keys.append(np.minimum(aa, bb).astype(np.int64) * (n + 1) + np.maximum(aa, bb))
        walls_on.append(wd[m])
    if not keys:
        return cells
    allk = np.concatenate(keys)
    allw = np.concatenate(walls_on).astype(np.float64)
    uk, inv = np.unique(allk, return_inverse=True)
    tot = np.bincount(inv)
    wsum = np.bincount(inv, weights=allw)
    for key, frac in zip(uk, wsum / np.maximum(tot, 1)):
        if frac < wall_frac:
            ra, rb = find(int(key // (n + 1))), find(int(key % (n + 1)))
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)
    lut = np.array([find(i) for i in range(n + 1)], dtype=np.int32)
    return lut[cells]


def segment_cells(gray: np.ndarray, cal: Calibration, params: SegmentationParams) -> np.ndarray:
    """Partition the field into cells separated by the bright walls.

    A distance-transform watershed with fine seeds splits dark space (including
    cells connected through wall gaps), then artificial splits are recombined by
    merging cells whose shared boundary is not a bright wall.
    """
    walls = segment_walls(gray, cal)
    nonwall = ~walls
    dist = ndi.distance_transform_edt(nonwall)
    min_sep = max(8, int(round(0.5 * params.min_tube_diameter_um * cal.px_per_um)))
    peaks = peak_local_max(dist, min_distance=min_sep, labels=nonwall)
    if len(peaks) == 0:
        return ndi.label(nonwall)[0].astype(np.int32)
    seed_mask = np.zeros(gray.shape, dtype=bool)
    seed_mask[tuple(peaks.T)] = True
    markers, _ = ndi.label(seed_mask)
    cells = watershed(-dist, markers, mask=nonwall).astype(np.int32)
    return _merge_weak_boundaries(cells, walls)


def central_cell(cells: np.ndarray, cal: Calibration, params: SegmentationParams) -> np.ndarray | None:
    """Return the filled mask of the most central plausibly-sized cell (the tube).

    The sieve tube is the central cell, so we take the cell at the image centre
    (or, if that point falls on a wall, the in-size-range cell whose centroid is
    nearest the centre).
    """
    h, w = cells.shape
    lo_px, hi_px = (a / cal.area_um2_per_px2 for a in params.tube_area_bounds_um2()) \
        if cal.area_um2_per_px2 > 0 else (0.0, float("inf"))
    cy0, cx0 = h / 2.0, w / 2.0
    diag = float(np.hypot(h, w))

    best_comp, best_score = None, -1.0
    for lab in range(1, int(cells.max()) + 1):
        comp = cells == lab
        area = int(comp.sum())
        if area == 0 or not (lo_px <= area <= hi_px):
            continue
        # Skip the surrounding background / partial cells at the frame edge; a
        # complete sieve tube is fully within the field of view.
        if _touches_border(comp):
            continue
        ys, xs = np.nonzero(comp)
        dist_c = np.hypot(ys.mean() - cy0, xs.mean() - cx0) / diag
        # Prefer large, central cells (the sieve tube dominates the frame centre).
        score = area * float(np.exp(-2.0 * dist_c))
        if score > best_score:
            best_comp, best_score = comp, score
    if best_comp is None:
        return None
    return ndi.binary_fill_holes(best_comp)


def _scaled_hull(mask: np.ndarray, factor: float) -> np.ndarray:
    """Convex hull of ``mask`` scaled about its centroid by ``factor`` (filled)."""
    ys, xs = np.nonzero(mask)
    if len(xs) < 3:
        return mask.astype(bool)
    pts = np.column_stack([xs, ys]).astype(np.int32)
    hull = cv2.convexHull(pts).reshape(-1, 2).astype(np.float64)
    c = hull.mean(axis=0)
    scaled = ((hull - c) * factor + c).astype(np.int32)
    out = np.zeros(mask.shape, dtype=np.uint8)
    cv2.fillConvexPoly(out, scaled, 1)
    return out.astype(bool)


def find_tube_cell(gray: np.ndarray, cluster_pore_mask: np.ndarray,
                   cal: Calibration, params: SegmentationParams) -> np.ndarray | None:
    """Return a **complete** (convex) sieve-tube mask enclosing the pore field.

    See :func:`find_tube_cell_ex` for the same result with the route reported.
    """
    return find_tube_cell_ex(gray, cluster_pore_mask, cal, params)[0]


def find_tube_cell_ex(gray: np.ndarray, cluster_pore_mask: np.ndarray,
                      cal: Calibration, params: SegmentationParams
                      ) -> tuple[np.ndarray | None, str | None]:
    """Like :func:`find_tube_cell`, also returning how the tube was found.

    The route matters to callers that have a learned tube to fall back on:
    ``"wall_cell"`` means a closed bright-wall cell enclosed the anchor mask,
    which on the reviewed set is right whenever it fires (IoU 0.81 to 1.00);
    ``"field_hull"`` means the pore field's hull scaled up 25%, which is the
    route that under-sizes the tube by half. ``None`` means no anchor at all.

    Sieve tubes image as complete ovals/polygons (never arcs), so the result is
    always a filled convex shape, clamped to plausible tube sizes:

    1. If a clean bright-wall cell contains the pore field (does not touch the
       border and its area is within the tube size range), use that cell's convex
       hull — this recovers the true cell outline when walls form a closed loop.
    2. Otherwise (walls broken / cell opens to the image edge), scale the convex
       hull of the pore field up to a plausible tube area. This guarantees a
       complete, correctly-sized starting outline the user can refine.
    """
    if not cluster_pore_mask.any():
        return None, None

    lo_px, hi_px = (a / cal.area_um2_per_px2 for a in params.tube_area_bounds_um2()) \
        if cal.area_um2_per_px2 > 0 else (0.0, float("inf"))

    cluster_area = max(1.0, float(cluster_pore_mask.sum()))
    walls = segment_walls(gray, cal)
    labels, n = ndi.label(~walls)
    best_mask, best_overlap = None, 0.0
    for lab in range(1, n + 1):
        comp = labels == lab
        overlap = float((cluster_pore_mask & comp).sum())
        if overlap > best_overlap:
            best_mask, best_overlap = comp, overlap

    # Use the enclosing cell only when it actually contains most of the pore field
    # (i.e. an open lumen, not a dense plate whose bright inter-pore mesh reads as
    # wall and shreds the lumen into per-pore holes).
    if (best_mask is not None and not _touches_border(best_mask)
            and best_overlap >= 0.5 * cluster_area):
        hull = convex_hull_mask(ndi.binary_fill_holes(best_mask))
        if lo_px <= hull.sum() <= hi_px:
            return hull, "wall_cell"

    # Fallback: the plate fills most of the tube, so the tube is the pore field's
    # convex hull expanded modestly to the cell wall, clamped to plausible size.
    field_hull = convex_hull_mask(cluster_pore_mask)
    field_area = max(1.0, float(field_hull.sum()))
    target = min(max(field_area * 1.25, lo_px), hi_px) if hi_px > lo_px else field_area * 1.25
    factor = max(1.0, (target / field_area) ** 0.5)
    return _scaled_hull(field_hull, factor), "field_hull"
