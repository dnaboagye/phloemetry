"""The cut end of a sieve plate, followed along its real edge.

Where the plate is the convex hull of its pores, a plate that was cut through
is drawn wrongly in two ways. Where the cut runs straight, the hull ends in a
chord across the outermost pores, short of the torn edge the plate really has.
Where the cut bites into the plate, the hull spans the bite: its chord runs
from one horn of the remnant to the other, across open lumen. This module
moves the outline to the real edge in both cases (:func:`find_cut_end`). The
rest of the outline, where the plate meets the cell wall, is left as it was.

**The cut-out inside the hull** is found from the pores and the image together
(:func:`_cut_out`):

1. The pores are closed with a disc of :data:`BAY_PORE_WIDTHS` pore widths.
   What the closing does not reach inside the hull is a concavity of the pore
   field: wider than any bar between two sieve areas, and open to the outline.
2. A concavity is a cut-out when it is open lumen: at least
   :data:`MIN_LUMEN_SHARE` of its pore-free core is dark, as dark as the pores
   (:data:`LUMEN_LEVEL`), in regions larger than any pore. A concavity that is
   not dark is material lying over the plate (debris, a film, a fold of wall)
   and stays plate. A concavity that is
   lumen only in part loses the lumen and keeps the rest. A plate whose
   material is hardly brighter than its pores (:data:`MIN_CARVE_CONTRAST`) is
   not carved at all: a pore-free bar between two sieve areas would read as
   lumen there.
3. The plate's own rim reaches past its outermost pores. Up to
   :data:`RIM_PORE_WIDTHS` pore widths from the closed pore field, what is not
   dark and joins on to the plate stays plate, so the outline lies where the
   image turns dark.
4. Pores across open lumen from the plate are not on it (a deeper plate seen
   through the lumen, a speck on the far wall). A small group of pores is
   dropped when most of the straight line from it to the main pore field is
   open lumen (:func:`_main_pores`); the hull is then drawn from the rest. A
   single speck far from the pore field is dropped whatever lies between.

The edge beyond the hull, where the cut runs straight, is traced as follows.

The edge is found the way a magnetic lasso finds one (live-wire, or
intelligent scissors): as the cheapest path over a cost image in which strong
edges are cheap. It runs without anchor points from the user because the hull
gives it its guide:

1. Rays are cast from the centre of the plate. On each ray the search starts
   where the hull ends and stops at the sieve tube outline, or after a reach
   set by the size of the plate.
2. A point on a ray is an edge candidate when the image falls from bright to
   dark going outward by a set share of the plate's own contrast (plate
   material against pore), when open lumen lies just beyond it, inside the
   tube, with none between it and the hull, and when what does lie between is
   no brighter than plate material (a cell wall is brighter). Open lumen is a
   dark region larger than any pore.
3. Over each stretch of neighbouring rays that have a candidate, the path is
   the one of least total cost: strong edges are cheap, and so are staying
   near the hull and keeping to a steady distance from one ray to the next.
4. A stretch is dropped when it is short, or when it reaches out further than
   half its own width (a wedge through a wall, not a plate edge). The whole
   trace is dropped when it adds less than 3 % to the plate, so a plate that
   is not cut keeps the outline it had.

**The tube of a cut plate.** A tube the app draws around a cut plate is often
the plate remnant only, because the rest of the cell is open lumen and looks
like any other cell. The open lumen that the cut end borders is the rest of the
plate's cell. :func:`find_cut_end` reports it, and :func:`tube_with_lumen`
completes the tube from it.

The traced end always contains the hull; the cut-out is taken from the plate
after it. The trace stays inside the sieve tube outline unless ``beyond_tube``
is set. That is for a tube outline the app drew itself:
around a plate that was cut, such an outline can run along the cut end, through
the open lumen and over a pore-free flap of the plate, instead of on a wall.
The outline is then no limit. What limits the search instead is whose lumen
lies behind the edge: only a dark region that reaches into the tube counts as
this plate's own lumen. The lumen of the next cell lies behind a wall, does not
reach into the tube, and is not followed. The caller widens the tube to hold
the plate it gets back.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np
from scipy import ndimage as ndi

from .schema import Calibration

#: Gaussian smoothing of the image before edges are measured (µm).
SIGMA_UM = 0.08
#: Half the distance over which the bright-to-dark step is measured (µm).
HALF_STEP_UM = 0.12
#: How far past the hull the edge is looked for: this share of the plate's
#: equivalent radius, kept between the two limits (µm).
REACH_FRACTION, REACH_MIN_UM, REACH_MAX_UM = 0.6, 2.0, 6.0
#: The step a candidate must show, as a share of the plate-to-pore contrast.
MIN_EDGE = 0.3
#: Least plate-to-pore contrast (grey levels) for the levels to mean anything.
MIN_CONTRAST = 15.0
#: Open lumen: a dark region of at least this area, and at least this many
#: times the largest pore.
MIN_LUMEN_UM2, LUMEN_PORE_FACTOR = 1.0, 2.0
#: Material between hull and edge may be this share of the contrast brighter
#: than plate material; brighter is taken for a wall. Not applied to the first
#: 0.3 µm, where a charged edge would trip it.
WALL_MARGIN, WALL_FREE_UM = 0.5, 0.3
#: Path cost: staying on the hull, distance from the hull (over the whole
#: reach), and each pixel of change in distance between neighbouring rays.
NO_EDGE_COST, DISTANCE_COST, JUMP_COST = 1.0, 0.25, 0.04
#: Largest change in distance between neighbouring rays (pixels).
MAX_JUMP = 3
#: A stretch of the hull must be at least this long to be traced (µm), and may
#: reach out no further than this share of its length.
MIN_ARC_UM, MAX_ASPECT = 1.5, 0.5
#: Gaps this short between two stretches are bridged (µm of hull).
BRIDGE_UM = 0.3
#: The trace must add this share to the plate to be used at all.
MIN_GAIN = 0.03
#: Radius of the opening that removes one-ray spikes from the result (µm).
OPEN_UM = 0.12
#: Radius of the closing that joins a traced stretch to the hull beside it (µm).
JOIN_UM = 0.5
#: With ``beyond_tube``: a dark region is the plate's own lumen when at least
#: this much of it lies inside the tube outline (µm²).
OWN_LUMEN_UM2 = 0.5
#: A lumen region is "behind the cut end" when the plate borders it along at
#: least this much of its outline (µm).
LUMEN_BORDER_UM = 1.5
#: A tube completed from plate and lumen must fill this share of its own convex
#: hull. Two cells joined through a gap in a wall do not.
MIN_TUBE_SOLIDITY = 0.8
#: An outline point is on the cut end when open lumen lies within the first
#: distance of it (µm). The marked points are closed along the outline with a
#: half-width of the second (µm), which joins stretches up to twice that apart.
#: A hand-drawn outline can lie a little inside the bright rim of a cut edge.
EDGE_REACH_UM, EDGE_BRIDGE_UM = 0.4, 0.5
#: The cut-out inside the hull. Radius of the closing of the pore field, in
#: pore widths (the median equivalent diameter of the pores): gaps up to twice
#: this between pores are plate.
BAY_PORE_WIDTHS = 2.0
# Open lumen is no brighter than this share of the way from the pore level to
# the level of the plate material. The lumen of a cut-out sits at or below the pore
# level; a pore-free bar of plate between two sieve areas can be nearly as dark on
# dark micrographs and must not read as lumen.
LUMEN_LEVEL = 0.3
# The cut-out is looked for only when the plate material is at least this many
# grey levels brighter than the pores. Below it a bar of plate and open lumen
# cannot be told apart, and the hull is kept.
MIN_CARVE_CONTRAST = 28.0
#: A concavity counts when it is at least this share of the hull and reaches at
#: least this many pore widths in from the hull's outline.
MIN_BAY, MIN_BAY_DEPTH = 0.03, 1.0
#: Share of a concavity's pore-free core that must be open lumen for the whole
#: concavity to be a cut-out.
MIN_LUMEN_SHARE = 0.5
#: How far the plate's rim may reach past the closed pore field (pore widths).
RIM_PORE_WIDTHS = 1.5
#: Stray pores: groups are pores within this many pore widths of one another;
#: a group under this share of the largest is dropped when at least
#: :data:`STRAY_LUMEN` of the line from it to the largest is open lumen.
STRAY_LINK, STRAY_SHARE, STRAY_LUMEN = 3.0, 0.25, 0.5
#: A speck is dropped whatever lies between: a group under this share of the
#: largest, at least this many pore widths from it.
SPECK_SHARE, SPECK_GAP = 0.01, 8.0
#: A part of the carved plate is kept when it holds this share of the pore area.
MIN_PART_PORE_SHARE = 0.05


@dataclass
class CutEnd:
    """What :func:`find_cut_end` found on one plate."""

    plate: Optional[np.ndarray] = None    # the plate with its cut end traced; None: keep the hull
    lumen: Optional[np.ndarray] = None    # the open lumen behind the cut end; None: there is none
    cut_out: Optional[np.ndarray] = None  # open lumen taken out of the hull; None: there was none


def _cheapest_path(cost: np.ndarray) -> Optional[np.ndarray]:
    """Column index per row of the cheapest top-to-bottom path through ``cost``.

    Neighbouring rows may differ by at most :data:`MAX_JUMP` columns, each
    column of change costing :data:`JUMP_COST`. None when no path is finite.
    """
    n, width = cost.shape
    acc = cost[0].copy()
    back = np.zeros((n, width), np.int8)
    for i in range(1, n):
        best = np.full(width, np.inf, np.float32)
        arg = np.zeros(width, np.int8)
        for d in range(-MAX_JUMP, MAX_JUMP + 1):
            shifted = np.full(width, np.inf, np.float32)
            if d > 0:
                shifted[d:] = acc[:width - d]
            elif d < 0:
                shifted[:d] = acc[-d:]
            else:
                shifted = acc.copy()
            shifted += JUMP_COST * abs(d)
            better = shifted < best
            best[better] = shifted[better]
            arg[better] = d
        acc = best + cost[i]
        back[i] = arg
    j = int(np.argmin(acc))
    if not np.isfinite(acc[j]):
        return None
    path = np.zeros(n, int)
    for i in range(n - 1, -1, -1):
        path[i] = j
        j -= int(back[i][j])
    return path


def trace_cut_end(gray: np.ndarray, plate_mask: np.ndarray, tube_mask: np.ndarray,
                  pore_mask: np.ndarray, cal: Calibration, *,
                  beyond_tube: bool = False) -> Optional[np.ndarray]:
    """The plate with its cut end moved out to the real edge, or None.

    ``plate_mask`` is the plate as found (the hull of the pores), ``pore_mask``
    its pores, ``gray`` the image as loaded. None means the outline is to stay
    as it is: nothing to follow, or too little gained. With ``beyond_tube`` the
    result may reach past ``tube_mask``, up to lumen that reaches into the tube
    (see the module text); without it the result lies inside the tube.
    """
    return find_cut_end(gray, plate_mask, tube_mask, pore_mask, cal,
                        beyond_tube=beyond_tube).plate


def _disc(radius_px: float) -> np.ndarray:
    r = max(1, int(round(radius_px)))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def pore_width_px(pore_mask: np.ndarray) -> float:
    """The median equivalent diameter of the pores in a mask, in pixels."""
    labels, n = ndi.label(pore_mask)
    if not n:
        return 0.0
    areas = ndi.sum(pore_mask, labels, range(1, n + 1))
    return float(np.sqrt(4.0 * np.median(areas) / np.pi))


@dataclass
class _Levels:
    """The smoothed image and the plate's two grey levels."""

    g: np.ndarray
    low: float          # the pores (they show the lumen)
    high: float         # the material between them
    dark: np.ndarray    # as dark as open lumen
    min_lumen: float    # least area of an open-lumen region (pixels)
    closed: np.ndarray  # the pore field: the pores closed over the gaps between them

    @property
    def contrast(self) -> float:
        return self.high - self.low


def _pore_field(pores: np.ndarray, width: float) -> np.ndarray:
    """The pores closed with a disc of :data:`BAY_PORE_WIDTHS` pore widths, holes filled."""
    radius = BAY_PORE_WIDTHS * width
    pad = int(radius) + 2
    closed = cv2.morphologyEx(np.pad(pores.astype(np.uint8), pad), cv2.MORPH_CLOSE,
                              _disc(radius))[pad:-pad, pad:-pad] > 0
    return ndi.binary_fill_holes(closed)


def _levels(gray: np.ndarray, hull: np.ndarray, pores: np.ndarray, um: float,
            width: float) -> Optional[_Levels]:
    """The grey levels of the plate, measured on its pore field.

    The material is taken between the pores, not over the whole hull: a hull
    that spans a cut-out is mostly lumen there, and would read as dark as the
    pores.
    """
    g = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), max(0.8, SIGMA_UM / um))
    inside = pores & hull
    closed = _pore_field(inside, width) & hull
    material = closed & ~cv2.dilate(pores.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    if inside.sum() < 20 or material.sum() < 20:
        return None
    low, high = float(np.median(g[inside])), float(np.median(g[material]))
    if high - low < MIN_CONTRAST:
        return None
    labels, n = ndi.label(pores)
    largest = float(ndi.sum(pores, labels, range(1, n + 1)).max()) if n else 0.0
    return _Levels(g, low, high, g < low + LUMEN_LEVEL * (high - low),
                   max(MIN_LUMEN_UM2 / um ** 2, LUMEN_PORE_FACTOR * largest), closed)


def _open_lumen(dark: np.ndarray, min_area: float) -> np.ndarray:
    """The parts of a dark mask that are large enough to be open lumen."""
    labels, n = ndi.label(dark)
    if not n:
        return np.zeros_like(dark)
    areas = ndi.sum(dark, labels, range(1, n + 1))
    return np.isin(labels, 1 + np.nonzero(areas >= min_area)[0])


def _main_pores(pores: np.ndarray, lumen: np.ndarray, width: float) -> np.ndarray:
    """The pores without small groups that lie across open lumen from the rest."""
    grown = cv2.dilate(pores.astype(np.uint8), _disc(STRAY_LINK * width / 2.0)) > 0
    groups, n = ndi.label(grown)
    if n <= 1:
        return pores
    areas = ndi.sum(pores, groups, range(1, n + 1))
    main = pores & (groups == int(np.argmax(areas)) + 1)
    _dist, (iy, ix) = ndi.distance_transform_edt(~main, return_indices=True)
    keep = pores.copy()
    for i in range(1, n + 1):
        if areas[i - 1] >= STRAY_SHARE * areas.max():
            continue
        group = pores & (groups == i)
        ys, xs = np.nonzero(group)
        k = int(np.argmin(_dist[ys, xs]))
        y0, x0 = int(ys[k]), int(xs[k])
        y1, x1 = int(iy[y0, x0]), int(ix[y0, x0])
        steps = max(2, int(np.hypot(y1 - y0, x1 - x0)))
        ly = np.round(np.linspace(y0, y1, steps)).astype(int)
        lx = np.round(np.linspace(x0, x1, steps)).astype(int)
        between = ~pores[ly, lx]
        speck = areas[i - 1] < SPECK_SHARE * areas.max() and steps >= SPECK_GAP * width
        if speck or (between.any() and lumen[ly, lx][between].mean() >= STRAY_LUMEN):
            keep &= ~group
    return keep


def _cut_out(lv: _Levels, hull: np.ndarray, pores: np.ndarray, width: float,
             um: float) -> Optional[np.ndarray]:
    """The open lumen that a hull spans where the cut bites into the plate, or None."""
    radius = BAY_PORE_WIDTHS * width
    closed = _pore_field(pores, width)
    bays, n = ndi.label(hull & ~closed)
    if not n:
        return None
    lumen = _open_lumen(lv.dark & hull & ~closed, lv.min_lumen)
    if not lumen.any():
        return None
    floor = MIN_BAY * hull.sum()
    inner = ndi.distance_transform_edt(hull)
    from_pores = ndi.distance_transform_edt(~pores)
    whole = np.zeros_like(hull)
    part = np.zeros_like(hull)
    for i in range(1, n + 1):
        bay = bays == i
        if bay.sum() < floor or inner[bay].max() < MIN_BAY_DEPTH * width:
            continue
        core = bay & (from_pores >= radius)
        if not core.any():
            core = bay
        if (lumen & core).sum() >= MIN_LUMEN_SHARE * core.sum():
            whole |= bay
        elif (lumen & bay).sum() >= floor:
            part |= cv2.morphologyEx((lumen & bay).astype(np.uint8), cv2.MORPH_CLOSE,
                                     _disc(0.3 / um)) > 0
    if not whole.any() and not part.any():
        return None
    # The rim of the plate: not dark, near the pore field, and joined on to it.
    small = _disc(OPEN_UM / um)
    rim = whole & ~lv.dark & (ndi.distance_transform_edt(~closed) <= RIM_PORE_WIDTHS * width)
    rim = cv2.morphologyEx(rim.astype(np.uint8), cv2.MORPH_OPEN, small) > 0
    joined, n_joined = ndi.label(rim | closed)
    if n_joined:
        on_plate = np.unique(joined[closed & hull])
        rim &= np.isin(joined, on_plate[on_plate > 0])
    out = (whole & ~rim) | (part & hull & ~closed)
    out = cv2.morphologyEx(out.astype(np.uint8), cv2.MORPH_OPEN, small) > 0
    return out if out.sum() >= floor else None


def find_cut_end(gray: np.ndarray, plate_mask: np.ndarray, tube_mask: np.ndarray,
                 pore_mask: np.ndarray, cal: Calibration, *,
                 beyond_tube: bool = False) -> CutEnd:
    """The plate with its cut end on the real edge, and the lumen behind the cut.

    ``plate_mask`` is the plate as found (the hull of the pores). Three things
    are done to it (see the module text): pores across open lumen from the
    plate are dropped and the hull drawn from the rest, the hull's cut end is
    moved out to the torn edge, and open lumen that the hull spans is taken out
    of it. ``plate`` is None when none of them changed the outline.

    The lumen is every open-lumen region the plate borders along its cut end,
    whether or not the outline changed. It is what :func:`tube_with_lumen`
    completes a tube from.
    """
    um = float(cal.um_per_px)
    tube = tube_mask.astype(bool)
    pores = pore_mask.astype(bool)
    given = plate_mask.astype(bool) & tube
    if gray is None or given.sum() < 50 or not pores.any():
        return CutEnd()
    width = pore_width_px(pores & given)
    lv = _levels(gray, given, pores, um, width) if width > 0 else None
    if lv is None or lv.contrast < MIN_CARVE_CONTRAST:
        return _trace_cut_end(gray, plate_mask, tube_mask, pore_mask, cal, beyond_tube=beyond_tube)

    from .segmentation import convex_hull_mask
    kept = _main_pores(pores & given, _open_lumen(lv.dark & given, lv.min_lumen), width)
    hull = given
    if (pores & given & ~kept).any():
        hull = convex_hull_mask(kept) & given
    found = _trace_cut_end(gray, hull, tube_mask, kept, cal, beyond_tube=beyond_tube)
    base = found.plate if found.plate is not None else hull
    cut = _cut_out(lv, hull, kept, width, um)
    if cut is None:
        if found.plate is None and hull is not given:
            found.plate = hull
        return found

    plate = base & ~cut
    parts, n = ndi.label(plate)
    if n > 1:
        share = ndi.sum(kept, parts, range(1, n + 1))
        plate = np.isin(parts, 1 + np.nonzero(share >= MIN_PART_PORE_SHARE * share.sum())[0])
    # Inlets narrower than a pore are gaps between torn pores, not the cut.
    plate = (cv2.morphologyEx(plate.astype(np.uint8), cv2.MORPH_CLOSE, _disc(0.4 * width)) > 0) & base
    plate = ndi.binary_fill_holes(plate)
    if not plate.any():
        return found
    # The lumen behind the cut-out: the dark regions it is part of.
    dark = lv.dark & ~plate
    labels, n = ndi.label(dark)
    behind = np.zeros_like(plate)
    if n:
        hit = np.unique(labels[cut & dark])
        hit = hit[hit > 0]
        areas = ndi.sum(dark, labels, hit) if hit.size else np.zeros(0)
        behind = np.isin(labels, hit[areas >= lv.min_lumen])
        if not beyond_tube:
            behind &= tube
    lumen = behind if found.lumen is None else (behind | found.lumen)
    return CutEnd(plate=plate, lumen=lumen if lumen.any() else None, cut_out=cut & ~plate)


def _trace_cut_end(gray: np.ndarray, plate_mask: np.ndarray, tube_mask: np.ndarray,
                   pore_mask: np.ndarray, cal: Calibration, *,
                   beyond_tube: bool = False) -> CutEnd:
    """The hull with its cut end traced outward, and the lumen behind that end.

    The lumen is every open-lumen region the plate borders along at least
    :data:`LUMEN_BORDER_UM` of its outline, whether or not the trace changed
    the plate.
    """
    um = float(cal.um_per_px)
    tube = tube_mask.astype(bool)
    pores = pore_mask.astype(bool)
    hull = plate_mask.astype(bool) & tube
    if gray is None or hull.sum() < 50 or not pores.any():
        return CutEnd()
    g = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), max(0.8, SIGMA_UM / um))

    # The plate's own two grey levels: its pores (they show the lumen) and the
    # material between them.
    inside = pores & hull
    material = hull & ~cv2.dilate(pores.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    if inside.sum() < 20 or material.sum() < 20:
        return CutEnd()
    low, high = float(np.median(g[inside])), float(np.median(g[material]))
    contrast = high - low
    if contrast < MIN_CONTRAST:
        return CutEnd()

    # Open lumen outside the hull: dark, and too large to be a pore.
    dark = (g < low + 0.5 * contrast) & ~hull
    labels, n = ndi.label(dark)
    if not n:
        return CutEnd()
    areas = ndi.sum(dark, labels, range(1, n + 1))
    pore_labels, n_pores = ndi.label(pores)
    largest_pore = float(ndi.sum(pores, pore_labels, range(1, n_pores + 1)).max())
    min_lumen = max(MIN_LUMEN_UM2 / um ** 2, LUMEN_PORE_FACTOR * largest_pore)
    big = 1 + np.nonzero(areas >= min_lumen)[0]
    lumen = np.isin(labels, big)
    if beyond_tube:
        # This plate's own lumen: dark regions that reach into the tube.
        in_tube = ndi.sum(tube, labels, big)
        own = np.isin(labels, big[in_tube >= OWN_LUMEN_UM2 / um ** 2])
    else:
        own = lumen & tube
    if not own.any():
        return CutEnd()

    # Everything below is on rays from the centre of the plate: row = ray,
    # column = distance in pixels.
    ys, xs = np.nonzero(hull)
    cx, cy = float(xs.mean()), float(ys.mean())
    r_mean = float(np.sqrt(hull.sum() / np.pi))
    reach = int(np.clip(REACH_FRACTION * r_mean * um, REACH_MIN_UM, REACH_MAX_UM) / um)
    width = int(np.hypot(xs - cx, ys - cy).max() + reach + 12)
    n_rays = int(np.clip(2 * np.pi * r_mean, 360, 3000))
    theta = np.linspace(0, 2 * np.pi, n_rays, endpoint=False)
    radii = np.arange(width, dtype=np.float32)
    map_x = (cx + np.cos(theta)[:, None] * radii[None]).astype(np.float32)
    map_y = (cy + np.sin(theta)[:, None] * radii[None]).astype(np.float32)
    gp = cv2.remap(g, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    def on_rays(mask: np.ndarray) -> np.ndarray:
        return cv2.remap(mask.astype(np.uint8), map_x, map_y, cv2.INTER_NEAREST,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0

    hull_p, tube_p, lumen_p, usable = on_rays(hull), on_rays(tube), on_rays(lumen), on_rays(own)
    label_p = cv2.remap(labels.astype(np.float32), map_x, map_y, cv2.INTER_NEAREST,
                        borderMode=cv2.BORDER_CONSTANT, borderValue=0).astype(np.int32)
    col = np.arange(width)[None]
    rows = np.arange(n_rays)
    r_hull = np.where(hull_p.any(1), (hull_p * col).max(1), 0)
    outside = (~tube_p) & (col >= r_hull[:, None])
    r_tube = np.where(outside.any(1), outside.argmax(1) - 1, width - 1)
    w = max(2, int(round(HALF_STEP_UM / um)))
    r_limit = r_hull + reach if beyond_tube else np.minimum(r_hull + reach, r_tube)
    r_limit = np.minimum(r_limit, width - 2 * w - 2)
    r_hull = np.minimum(r_hull, width - 1)

    edge = np.zeros_like(gp)
    edge[:, w:width - w] = (gp[:, :width - 2 * w] - gp[:, 2 * w:]) / contrast
    beyond = np.zeros_like(lumen_p)
    beyond[:, :width - 2 * w] = usable[:, w:width - w] | usable[:, 2 * w:]
    span = (col >= r_hull[:, None]) & (col <= r_limit[:, None])
    running = np.cumsum(gp, axis=1)
    crossed = np.maximum(col - r_hull[:, None], 1)
    between = (running - running[rows, r_hull][:, None]) / crossed
    plain = (between <= high + WALL_MARGIN * contrast) | (crossed <= max(2, int(WALL_FREE_UM / um)))
    # The edge wanted is the first one: no open lumen between it and the hull.
    lumen_run = np.cumsum(lumen_p, axis=1)
    first = (lumen_run - lumen_run[rows, r_hull][:, None]) <= w
    candidate = span & (edge >= MIN_EDGE) & beyond & plain & first
    free = candidate.any(1)
    if not free.any():
        return CutEnd()

    # Length of hull outline that each ray stands for (pixels).
    hx, hy = r_hull * np.cos(theta), r_hull * np.sin(theta)
    along = np.hypot(np.roll(hx, -1) - hx, np.roll(hy, -1) - hy)

    # The lumen behind the cut end: regions the plate borders for long enough.
    first_edge = candidate.argmax(1)
    behind = np.zeros(n_rays, np.int32)
    for step_out in (w, 2 * w):
        at = np.minimum(first_edge + step_out, width - 1)
        hit = free & (behind == 0) & usable[rows, at]
        behind[hit] = label_p[rows, at][hit]
    border = np.bincount(behind[behind > 0], weights=along[behind > 0], minlength=n + 1) * um
    cut_lumen = np.isin(labels, np.nonzero(border >= LUMEN_BORDER_UM)[0]) & own
    found = CutEnd(lumen=cut_lumen if cut_lumen.any() else None)

    cost = np.full(gp.shape, np.inf, np.float32)
    away = (col - r_hull[:, None]) / max(1, reach)
    cell = np.where(candidate, 1.0 - np.clip(edge, 0, 1), NO_EDGE_COST + 0.3) + DISTANCE_COST * away
    cost[span] = cell[span]
    cost[rows, r_hull] = np.minimum(cost[rows, r_hull], NO_EDGE_COST)

    # Stretches of neighbouring free rays, around the circle.
    step = 2 * np.pi / n_rays
    if free.all():
        runs = [rows]
    else:
        bridge = max(1, int(BRIDGE_UM / um / max(1.0, r_mean) / step))
        closed = ndi.binary_closing(np.concatenate([free, free, free]),
                                    np.ones(2 * bridge + 1))[n_rays:2 * n_rays]
        if closed.all():
            runs = [rows]
        else:
            order = (rows + int(np.argmin(closed))) % n_rays
            run_labels, k = ndi.label(closed[order])
            runs = [order[run_labels == i] for i in range(1, k + 1)]

    r_new = r_hull.copy()
    traced = False
    moved = np.zeros(n_rays, bool)
    for run in runs:
        path = _cheapest_path(cost[run])
        if path is None:
            continue
        out = (path - r_hull[run]) * um
        grown = out > HALF_STEP_UM
        if not grown.any():
            continue
        arc = float(along[run][grown].sum()) * um
        if arc < MIN_ARC_UM or float(np.median(out[grown])) > MAX_ASPECT * arc:
            continue
        r_new[run] = path
        moved[run] = True
        traced = True
    if not traced:
        return found

    pts = np.column_stack([cx + np.cos(theta) * (r_new + 0.5), cy + np.sin(theta) * (r_new + 0.5)])
    mask = np.zeros(hull.shape, np.uint8)
    cv2.fillPoly(mask, [np.round(pts).astype(np.int32)], 1)
    k = max(1, int(round(OPEN_UM / um)))
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, se).astype(bool)
    # Only the traced stretches may add to the hull; elsewhere it stays exact.
    yy, xx = np.indices(hull.shape, sparse=True)
    ray = np.round(np.arctan2(yy - cy, xx - cx) % (2 * np.pi) / step).astype(int) % n_rays
    mask = (mask & moved[ray]) | hull
    # Where a traced stretch ends, the outline steps back to the hull along a
    # ray and leaves a notch beside it. Close that notch where it is plate
    # material; the closing adds nothing away from the traced stretches.
    kj = max(1, int(round(JOIN_UM / um)))
    sj = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * kj + 1, 2 * kj + 1))
    notch = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, sj).astype(bool) & ~mask & ~dark
    if notch.any():
        beside = cv2.dilate((mask & ~hull).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        parts, n_parts = ndi.label(notch)
        if n_parts:
            joined = np.unique(parts[beside & notch])
            mask = mask | np.isin(parts, joined[joined > 0])
    if not beyond_tube:
        mask &= tube
    parts, n_parts = ndi.label(mask)
    if n_parts > 1:
        mask = parts == (int(np.argmax(ndi.sum(hull, parts, range(1, n_parts + 1)))) + 1)
    mask = ndi.binary_fill_holes(mask)
    if mask.sum() < (1.0 + MIN_GAIN) * hull.sum():
        return found
    found.plate = mask
    return found


def cut_edges(gray: np.ndarray, plate_mask: np.ndarray, tube_mask: np.ndarray,
              pore_mask: np.ndarray, cal: Calibration) -> list[list[tuple[float, float]]]:
    """The stretches of a plate outline that border open lumen, as polylines.

    This is the cut end of the plate as the image shows it, for any outline:
    one the app drew or one the reviewer drew. An outline point is on the cut
    end when open lumen (dark, larger than any pore, inside the sieve tube)
    lies within :data:`EDGE_REACH_UM` of it. A stretch counts when it is at
    least :data:`LUMEN_BORDER_UM` long; gaps of up to twice
    :data:`EDGE_BRIDGE_UM` between two stretches are bridged. Empty when the plate has no cut end.
    """
    um = float(cal.um_per_px)
    plate = plate_mask.astype(bool)
    tube = tube_mask.astype(bool)
    pores = pore_mask.astype(bool) & plate
    if gray is None or plate.sum() < 50 or not pores.any():
        return []
    width = pore_width_px(pores)
    lv = _levels(gray, plate, pores, um, width) if width > 0 else None
    if lv is None:
        return []
    lumen = _open_lumen(lv.dark & tube & ~plate, lv.min_lumen)
    if not lumen.any():
        return []
    near = cv2.dilate(lumen.astype(np.uint8), _disc(EDGE_REACH_UM / um)) > 0
    cnts, _ = cv2.findContours(plate.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return []
    c = max(cnts, key=cv2.contourArea).reshape(-1, 2)
    n = len(c)
    on = near[c[:, 1], c[:, 0]]
    if not on.any():
        return []
    step = np.hypot(*(np.roll(c, -1, axis=0) - c).T) * um          # µm to the next point
    bridge = max(1, int(round(EDGE_BRIDGE_UM / max(1e-6, float(np.median(step))))))
    closed = ndi.binary_closing(np.concatenate([on, on, on]), np.ones(2 * bridge + 1))[n:2 * n]
    if closed.all():
        runs = [np.arange(n)]
    else:
        order = (np.arange(n) + int(np.argmin(closed))) % n
        labels, k = ndi.label(closed[order])
        runs = [order[labels == i] for i in range(1, k + 1)]
    every = max(1, int(round(0.15 / um)))
    out = []
    for run in runs:
        if float(step[run].sum()) < LUMEN_BORDER_UM:
            continue
        pts = c[run]
        keep = np.unique(np.concatenate([np.arange(0, len(pts), every), [len(pts) - 1]]))
        out.append([(float(x), float(y)) for x, y in pts[keep]])
    return out


def tube_with_lumen(tube_mask: np.ndarray, plate_mask: np.ndarray,
                    lumen_mask: Optional[np.ndarray], area_bounds_px: tuple[float, float]
                    ) -> Optional[np.ndarray]:
    """The sieve tube completed from its plate and the open lumen behind the cut, or None.

    A tube the app draws around a cut plate is often only the plate remnant:
    the rest of the cell is open lumen, which looks like any other cell to the
    tube model. The lumen the cut end borders (:func:`find_cut_end`) is the rest
    of that cell, so the tube is the convex hull of tube, plate and that lumen.
    None when that is not a believable tube: the lumen runs to the image border,
    the result is outside the tube size range, or tube, plate and lumen together
    fill less than :data:`MIN_TUBE_SOLIDITY` of the hull (two cells joined
    through a gap in a wall).
    """
    if lumen_mask is None or not lumen_mask.any():
        return None
    from .segmentation import _touches_border, convex_hull_mask
    if _touches_border(lumen_mask):
        return None
    union = ndi.binary_fill_holes(tube_mask.astype(bool) | plate_mask.astype(bool) | lumen_mask)
    whole = convex_hull_mask(union)
    lo, hi = area_bounds_px
    if not (lo <= whole.sum() <= hi) or union.sum() < MIN_TUBE_SOLIDITY * whole.sum():
        return None
    return whole
