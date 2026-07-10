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


def largest_pore_cluster(pore_mask: np.ndarray, cal: Calibration, bridge_um: float) -> np.ndarray:
    """Return the subset of ``pore_mask`` belonging to the largest pore *field*.

    Pores of one sieve plate sit close together; dilating by ``bridge_um`` merges
    them into fields, and the field with the most pore area is the central plate.
    This reliably locks onto the main plate instead of a stray neighbouring pore.
    """
    if not pore_mask.any():
        return np.zeros(pore_mask.shape, dtype=bool)
    r = max(1, int(round(bridge_um * cal.px_per_um)))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    fields = cv2.dilate(pore_mask.astype(np.uint8), k)
    labels, n = ndi.label(fields)
    if n == 0:
        return np.zeros(pore_mask.shape, dtype=bool)
    # Score each field by pore area, biased toward the image centre (the user
    # analyses the *central* sieve tube). A field near the centre is preferred
    # even if an off-centre field has somewhat more pore area.
    h, w = pore_mask.shape
    cy0, cx0 = h / 2.0, w / 2.0
    diag = float(np.hypot(h, w))
    best_lab, best_score = 0, -1.0
    for lab in range(1, n + 1):
        field = pore_mask & (labels == lab)
        area = float(field.sum())
        if area <= 0:
            continue
        ys, xs = np.nonzero(field)
        dist = np.hypot(ys.mean() - cy0, xs.mean() - cx0) / diag
        score = area * float(np.exp(-2.0 * dist))
        if score > best_score:
            best_lab, best_score = lab, score
    return pore_mask & (labels == best_lab)


def find_tube_cell(gray: np.ndarray, cluster_pore_mask: np.ndarray,
                   cal: Calibration, params: SegmentationParams) -> np.ndarray | None:
    """Return the filled mask of the sieve tube enclosing the given pore field.

    Prefers the bright-wall cell that best contains the pore cluster, but only if
    it is a clean, enclosed cell (does not touch the image border and is not an
    implausibly large merged background region). Otherwise falls back to a dilated
    convex hull of the pore cluster — a sane, user-editable starting outline.
    """
    if not cluster_pore_mask.any():
        return None

    hull = convex_hull_mask(cluster_pore_mask)
    r = max(1, int(round(0.6 * cal.px_per_um)))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    fallback = cv2.dilate(hull.astype(np.uint8), k).astype(bool)

    walls = segment_walls(gray, cal)
    nonwall = ~walls
    labels, n = ndi.label(nonwall)
    if n == 0:
        return fallback

    # Cell overlapping the cluster the most.
    best_mask, best_overlap = None, 0.0
    for lab in range(1, n + 1):
        comp = labels == lab
        overlap = float((cluster_pore_mask & comp).sum())
        if overlap > best_overlap:
            best_mask, best_overlap = comp, overlap

    if best_mask is None:
        return fallback
    filled = ndi.binary_fill_holes(best_mask)
    frac = filled.sum() / filled.size
    # Reject if the "cell" is actually background merged through wall gaps.
    if _touches_border(best_mask) or frac > 0.5:
        return fallback
    return filled
