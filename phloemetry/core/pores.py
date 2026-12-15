"""Sieve-pore detection and instance extraction.

Sieve pores are **dark holes** in the plate. Two failure modes matter and pull in
opposite directions:

* **Shadows vs. holes.** Soft surface shadows are shallow and gradual; true pores
  are *deep* holes with steep rims. Detection is run permissively (so faint real
  pores are not missed), then a **depth filter on the raw image** rejects the
  shallow shadows without discarding faint-but-deep pores.
* **Over-splitting vs. merging.** A single pore must not be cut into pieces, yet
  genuinely merged pores must be separated. So watershed splitting is applied only
  to blobs that are *oversized relative to the typical pore*, and uses h-maxima
  seeding (which ignores shallow spurious peaks) to avoid over-cutting.

Detection runs on a local-contrast (CLAHE) image for sensitivity; the depth filter
uses the original grayscale so absolute darkness — not amplified contrast — decides
what is a real hole.
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.filters import threshold_otsu
from skimage.measure import regionprops
from skimage.morphology import h_maxima, local_maxima, reconstruction
from skimage.segmentation import watershed

from .schema import Calibration, PoreParams


#: Automatic pore-area limits (``PoreParams.auto_area``). The typical pore of
#: an image is the area-weighted median of the candidates: half of the pore
#: area lies in pores at least that large, so stray specks, which are many and
#: small, do not move it. The limits are the fixed defaults (0.02 and 12 µm²)
#: restated as multiples of a typical pore of 1 µm².
AUTO_MIN_FRACTION = 0.02
AUTO_MAX_FACTOR = 12.0
#: A pore larger than this share of the region searched is not a pore: it is
#: the lumen. Caps the upper limit when the candidates are few and large.
AUTO_MAX_REGION_FRACTION = 0.15
#: Candidates smaller than this many pixels say nothing about pore size.
AUTO_MIN_CANDIDATE_PX = 4.0


def typical_pore_area(areas) -> float | None:
    """Area-weighted median of ``areas``: the size at which half the total area is reached."""
    a = np.sort(np.asarray(areas, dtype=float))
    a = a[a > 0]
    if a.size == 0:
        return None
    c = np.cumsum(a)
    return float(a[min(a.size - 1, int(np.searchsorted(c, c[-1] / 2.0)))])


def auto_area_bounds(areas_um2, region_area_um2: float | None = None,
                     px_area_um2: float = 0.0) -> tuple[float, float] | None:
    """``(min, max)`` pore area for an image, from the candidate pores found in it.

    ``None`` when there is no candidate to go by; the caller keeps its limits.
    """
    a = np.asarray(areas_um2, dtype=float)
    if px_area_um2 > 0:
        a = a[a >= AUTO_MIN_CANDIDATE_PX * px_area_um2]
    typical = typical_pore_area(a)
    if typical is None:
        return None
    hi = AUTO_MAX_FACTOR * typical
    if region_area_um2 and region_area_um2 > 0:
        hi = min(hi, AUTO_MAX_REGION_FRACTION * region_area_um2)
    hi = max(hi, typical)                 # a cap below the typical pore would reject the plate
    return AUTO_MIN_FRACTION * typical, hi


def resolve_auto_area(labels: np.ndarray, cal: Calibration, params: PoreParams,
                      region_mask: np.ndarray | None = None) -> PoreParams:
    """``params`` with the area limits set from the candidate ``labels``.

    Returns ``params`` unchanged when ``auto_area`` is off. Otherwise a copy
    whose limits are the ones found (or the given ones, when no candidate was
    found) and whose ``auto_area`` is off, so that it can be passed on as plain
    fixed limits.
    """
    if not getattr(params, "auto_area", False):
        return params
    a2 = cal.area_um2_per_px2 if cal.area_um2_per_px2 > 0 else 1.0
    counts = np.bincount(labels.ravel())[1:] if labels.max() > 0 else np.zeros(0)
    region = float(region_mask.sum()) * a2 if region_mask is not None else None
    found = auto_area_bounds(counts[counts > 0] * a2, region, a2)
    update = {"auto_area": False}
    if found is not None:
        update.update(min_area_um2=float(found[0]), max_area_um2=float(found[1]))
    return params.model_copy(update=update)


def _kernel(d_px: int) -> np.ndarray:
    d_px = max(3, int(d_px))
    if d_px % 2 == 0:
        d_px += 1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d_px, d_px))


def _max_pore_kernel_px(cal: Calibration, params: PoreParams) -> int:
    return max(3, int(round(params.max_diameter_um * cal.px_per_um)))


def detect_dark_blob_mask(clahe_gray: np.ndarray, region_mask: np.ndarray,
                          cal: Calibration, params: PoreParams) -> np.ndarray:
    """Return a *permissive* boolean mask of candidate dark pores in the region.

    Two conditions must both hold:

    * **Black-tophat** (dark relative to a pore-sized neighbourhood), thresholded
      below Otsu so faint pores are retained.
    * **Local-darkness gate** (adaptive threshold): the pixel is darker than its
      local surround. This is essential on dense plates — it excludes the thin
      *bright inter-pore mesh* so adjacent pores stay separate rather than bridging
      into one blob, and being local it also catches pores in brighter plate
      regions that a global threshold would miss.

    Shadows admitted here are removed later by the raw-image depth filter.
    """
    region = region_mask.astype(bool)
    if not region.any():
        return np.zeros(clahe_gray.shape, dtype=bool)

    d_px = _max_pore_kernel_px(cal, params)
    kernel = _kernel(d_px)
    blackhat = cv2.morphologyEx(clahe_gray, cv2.MORPH_BLACKHAT, kernel)
    vals = blackhat[region]
    if vals.max() == 0:
        return np.zeros(clahe_gray.shape, dtype=bool)
    try:
        otsu = float(threshold_otsu(vals))
    except ValueError:
        otsu = float(vals.mean() + vals.std())
    thr = max(1.0, 0.6 * otsu)          # permissive for recall of faint pores
    bh_mask = blackhat > thr

    # Local-darkness gate: a window ~one pore wide so the thin bright inter-pore
    # mesh sits above the local mean and separates adjacent pores (a wide window
    # would average the mesh away and merge the whole plate into one blob).
    block = max(7, d_px // 2)
    if block % 2 == 0:
        block += 1
    local_dark = cv2.adaptiveThreshold(clahe_gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                       cv2.THRESH_BINARY_INV, block, 3) > 0
    return bh_mask & local_dark & region


def _split_blob(blob: np.ndarray, typical_radius_px: float) -> np.ndarray:
    """Split one oversized blob into pores via h-maxima–seeded watershed."""
    dist = ndi.distance_transform_edt(blob)
    sigma = max(1.0, 0.5 * typical_radius_px)
    dist_s = ndi.gaussian_filter(dist, sigma=sigma)
    # A valley between two pore centres must be at least ~half a typical radius
    # deep to count as a separation; shallower dips do not split the pore.
    h = max(1.0, 0.5 * typical_radius_px)
    maxima = h_maxima(dist_s, h)
    markers, n = ndi.label(maxima)
    if n <= 1:
        return blob.astype(np.int32)
    return watershed(-dist_s, markers, mask=blob).astype(np.int32)


def extract_pore_labels(pore_mask: np.ndarray, cal: Calibration, params: PoreParams) -> np.ndarray:
    """Return an int32 label image of individual pores within ``pore_mask``.

    Watershed splitting is applied only to blobs larger than
    ``split_merge_factor`` × the typical (median) pore area, so ordinary pores are
    never over-split.
    """
    mask = pore_mask.astype(bool)
    if not mask.any():
        return np.zeros(mask.shape, dtype=np.int32)

    if params.close_um > 0:
        r = max(1, int(round(params.close_um * cal.px_per_um)))
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, k).astype(bool)

    lo_um2, _ = params.area_bounds_um2()
    a2px = cal.area_um2_per_px2 if cal.area_um2_per_px2 > 0 else 1.0
    min_area_px = lo_um2 / a2px

    labels0, n = ndi.label(mask)
    if n == 0:
        return np.zeros(mask.shape, dtype=np.int32)
    areas = ndi.sum(np.ones_like(labels0), labels0, index=np.arange(1, n + 1))

    # Drop specks below the noise floor before deciding the typical size.
    valid = np.where(areas >= min_area_px)[0] + 1
    if len(valid) == 0:
        return np.zeros(mask.shape, dtype=np.int32)
    median_area = float(np.median(areas[valid - 1]))
    typical_radius = float(np.sqrt(max(median_area, 1.0) / np.pi))
    merge_thr = params.split_merge_factor * median_area

    # Assign all ordinary (not oversized) valid blobs in one vectorized pass via a
    # label lookup table; only the few oversized blobs go through watershed.
    lut = np.zeros(n + 1, dtype=np.int32)
    split_labels = []
    nid = 0
    for lab in valid:
        if params.watershed and areas[lab - 1] > merge_thr:
            split_labels.append(int(lab))
        else:
            nid += 1
            lut[lab] = nid
    out = lut[labels0]

    if split_labels:
        slices = ndi.find_objects(labels0)
        for lab in split_labels:
            sl = slices[lab - 1]
            blob = labels0[sl] == lab
            sub = _split_blob(blob, typical_radius)
            view = out[sl]
            for s in np.unique(sub):
                if s == 0:
                    continue
                nid += 1
                view[sub == s] = nid
    return out


#: Classical detection with automatic limits. The dark-blob detector is sized
#: by the upper limit and cannot see a pore larger than that, so the limits
#: cannot be read off its own output at the given size. The region is looked at
#: once with the detector ``AUTO_PROBE_FACTOR`` times larger; the pores seen
#: there say how large it has to be (``AUTO_MAX_FACTOR`` times the typical
#: pore). It is made larger only when that is more than ``AUTO_GROW_TRIGGER``
#: times the given limit, and never smaller: on small-pored plates a detector
#: sized this way only adds stray ones. With this rule the reviewed pores found
#: inside the reviewed tube went from 55 % to 75 % on 15 large-pored tree plates.
AUTO_PROBE_FACTOR = 16.0
AUTO_GROW_TRIGGER = 1.5


def auto_detector_params(clahe_gray: np.ndarray, raw_gray: np.ndarray,
                         region_mask: np.ndarray, cal: Calibration,
                         params: PoreParams) -> PoreParams:
    """``params`` with ``max_area_um2`` set to the size the classical detector should run at.

    ``auto_area`` is off in the copy returned. See ``AUTO_PROBE_FACTOR``.
    """
    given = params.model_copy(update={"auto_area": False})
    a2 = cal.area_um2_per_px2 if cal.area_um2_per_px2 > 0 else 1.0
    region_um2 = float(region_mask.sum()) * a2
    probe = min(AUTO_PROBE_FACTOR * given.max_area_um2, AUTO_MAX_REGION_FRACTION * region_um2)
    if probe <= AUTO_GROW_TRIGGER * given.max_area_um2:
        return given                        # a region too small to hold larger pores
    seen = _segment_pores_in_region(
        clahe_gray, raw_gray, region_mask, cal,
        given.model_copy(update={"max_area_um2": probe}), size_limits=False)
    counts = np.bincount(seen.ravel())[1:] if seen.max() > 0 else np.zeros(0)
    found = auto_area_bounds(counts[counts > 0] * a2, region_um2, a2)
    if found is None or found[1] <= AUTO_GROW_TRIGGER * given.max_area_um2:
        return given
    return given.model_copy(update={"max_area_um2": float(min(found[1], probe))})


def segment_pores_in_region(clahe_gray: np.ndarray, raw_gray: np.ndarray,
                            region_mask: np.ndarray, cal: Calibration,
                            params: PoreParams) -> np.ndarray:
    """Segment individual pores within a region (classical detector).

    See :func:`segment_pores_and_params_in_region`, which also returns the
    parameters the pores were filtered with.
    """
    return segment_pores_and_params_in_region(clahe_gray, raw_gray, region_mask, cal, params)[0]


def segment_pores_and_params_in_region(clahe_gray: np.ndarray, raw_gray: np.ndarray,
                                       region_mask: np.ndarray, cal: Calibration,
                                       params: PoreParams, *, sized: PoreParams | None = None
                                       ) -> tuple[np.ndarray, PoreParams]:
    """Classical pores in a region, and the parameters used.

    Without ``params.auto_area`` this is :func:`_segment_pores_in_region` with
    the given limits. With it, the detector is run at the size
    :func:`auto_detector_params` finds (or at ``sized``, when the caller has
    found it already). That size is the upper limit; the lower limit is set
    from the pores found, as for a model (:func:`auto_area_bounds`).
    """
    if not getattr(params, "auto_area", False):
        return _segment_pores_in_region(clahe_gray, raw_gray, region_mask, cal, params), params
    if sized is None:
        sized = auto_detector_params(clahe_gray, raw_gray, region_mask, cal, params)
    candidates = _segment_pores_in_region(clahe_gray, raw_gray, region_mask, cal, sized,
                                          size_limits=False)
    resolved = resolve_auto_area(candidates, cal, params, region_mask)
    resolved = resolved.model_copy(update={
        "max_area_um2": float(sized.max_area_um2),
        "min_area_um2": float(min(resolved.min_area_um2, sized.max_area_um2))})
    # Depth and merging were applied when the candidates were found.
    kept = filter_pores(candidates, raw_gray, cal,
                        resolved.model_copy(update={"merge_oversplit": False}), apply_depth=False)
    return kept, resolved


def _segment_pores_in_region(clahe_gray: np.ndarray, raw_gray: np.ndarray,
                             region_mask: np.ndarray, cal: Calibration,
                             params: PoreParams, *, size_limits: bool = True) -> np.ndarray:
    """Segment individual pores within a region — robust for dense plates.

    One seed per pore is placed at an intensity **minimum** (h-minima, so shallow
    noise dips are ignored); a watershed on the **intensity** surface then grows
    each seed until it meets the bright inter-pore mesh, which becomes the pore
    boundary. Finally each pore is the dark part of its basin. This separates
    adjacent pores that a threshold would merge, without over-splitting single
    pores. Results are filtered by size, compactness and depth.
    """
    from skimage.feature import peak_local_max

    region = region_mask.astype(bool)
    if not region.any():
        return np.zeros(clahe_gray.shape, dtype=np.int32)

    dark = detect_dark_blob_mask(clahe_gray, region, cal, params)
    if not dark.any():
        return np.zeros(clahe_gray.shape, dtype=np.int32)

    # Estimate the typical pore radius (px) from the dark mask: the distance from a
    # dark pixel to the nearest bright mesh peaks near the pore centre, so a high
    # percentile of that distance is a good, self-calibrating pore radius.
    dist_dark = ndi.distance_transform_edt(dark)
    dvals = dist_dark[dark]
    typ_r = max(2.0, float(np.percentile(dvals, 75))) if dvals.size else 2.0

    # One seed per pore: intensity minima of a pore-scale–smoothed image, spaced at
    # least ~one pore radius apart. This avoids both over-splitting (too many seeds)
    # and merging (too few).
    smoothed = ndi.gaussian_filter(clahe_gray.astype(np.float32), sigma=max(1.0, 0.6 * typ_r))
    smoothed = np.where(region, smoothed, 255.0)
    min_dist = max(2, int(round(typ_r)))
    coords = peak_local_max(-smoothed, min_distance=min_dist, labels=region)
    # Keep only seeds that sit on a genuine dark pore.
    if len(coords):
        keep = dark[coords[:, 0], coords[:, 1]]
        coords = coords[keep]

    if len(coords) == 0:
        labels = ndi.label(dark)[0].astype(np.int32)
    else:
        seed_mask = np.zeros(clahe_gray.shape, dtype=bool)
        seed_mask[coords[:, 0], coords[:, 1]] = True
        markers, _ = ndi.label(seed_mask)
        basins = watershed(smoothed, markers, mask=region)
        labels = np.where(dark, basins, 0).astype(np.int32)

    return filter_pores(labels, raw_gray, cal, params, size_limits=size_limits)


def _neck_ratio(union: np.ndarray, c_a, c_b, d_min: float) -> float:
    """Narrowest width of ``union`` along the segment between two centroids,
    as a fraction of the smaller pore's equivalent diameter.

    A genuine pair of touching pores pinches to a waist where they meet; the two
    halves of one pore split by a watershed line do not. ``union`` is a cropped
    0/1 mask; centroids are in the same crop coordinates.
    """
    if d_min <= 0:
        return 0.0
    dist = cv2.distanceTransform(union.astype(np.uint8), cv2.DIST_L2, 5)
    h, w = union.shape
    (x1, y1), (x2, y2) = c_a, c_b
    n = 40
    widths = []
    for k in range(n + 1):
        x = int(round(x1 + (x2 - x1) * k / n))
        y = int(round(y1 + (y2 - y1) * k / n))
        if 0 <= x < w and 0 <= y < h:
            widths.append(dist[y, x] * 2.0)
    if not widths:
        return 0.0
    return float(min(widths)) / d_min


#: Model paths: a geometrically plausible pair is merged only if the model's
#: pore probability along the cut line is at least this. The probability does not
#: separate a spurious cut from a real wall, so this is a sanity floor ("the model
#: calls the cut pore, not wall") and no discriminator. See docs/ALGORITHMS.md 7.6a.
MERGE_MIN_BOUNDARY_EVIDENCE = 0.5


def merge_oversplit_labels(labels: np.ndarray, *, min_union_solidity: float = 0.95,
                           min_neck_ratio: float = 0.75, max_passes: int = 3,
                           evidence: np.ndarray | None = None,
                           min_boundary_evidence: float = MERGE_MIN_BOUNDARY_EVIDENCE) -> np.ndarray:
    """Undo watershed over-splitting: rejoin adjacent labels that form one pore.

    Every detector here separates touching pores with a watershed, and a
    watershed will also cut a single pore in two when its seed picker places two
    maxima in it. The two cases look different: the halves of one pore make a
    blob that is still convex with no waist between them, whereas two real
    pores that touch pinch to a waist and their union is not convex.
    Requiring *both* a convex union and no waist rejoins
    the former and leaves the latter alone.

    That geometry test is enough for the classical detector, but not for the learned
    ones, whose blobs fuse across thin walls: two real neighbours then look
    exactly like one split pore. So when ``evidence`` (the model's pore
    probability map, same shape as ``labels``) is given, a pair is merged only if
    the mean probability along the shared boundary is at least
    ``min_boundary_evidence``: the model has to say the cut runs through pore,
    not wall.
    """
    lab = labels.astype(np.int32, copy=True)
    if lab.max() < 2:
        return lab
    for _ in range(max_passes):
        # Adjacent label pairs: compare each pixel with its right and lower
        # neighbour and collect the distinct (a, b) label combinations.
        pairs = set()
        for da, db in ((lab[:, :-1], lab[:, 1:]), (lab[:-1, :], lab[1:, :]),
                       (lab[:-1, :-1], lab[1:, 1:]), (lab[:-1, 1:], lab[1:, :-1])):
            m = (da > 0) & (db > 0) & (da != db)
            if m.any():
                a, b = da[m], db[m]
                lo, hi = np.minimum(a, b), np.maximum(a, b)
                pairs.update(zip(lo.tolist(), hi.tolist()))
        if not pairs:
            break
        slices = ndi.find_objects(lab)
        merged_any = False
        merged_away: set[int] = set()
        for a, b in sorted(pairs):
            if a in merged_away or b in merged_away:
                continue
            sa, sb = slices[a - 1], slices[b - 1]
            if sa is None or sb is None:
                continue
            y0 = min(sa[0].start, sb[0].start); y1 = max(sa[0].stop, sb[0].stop)
            x0 = min(sa[1].start, sb[1].start); x1 = max(sa[1].stop, sb[1].stop)
            crop = lab[y0:y1, x0:x1]
            ma, mb = crop == a, crop == b
            union = (ma | mb).astype(np.uint8)
            cnts, _ = cv2.findContours(union, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not cnts:
                continue
            cnt = max(cnts, key=cv2.contourArea)
            hull_area = cv2.contourArea(cv2.convexHull(cnt))
            if hull_area <= 0:
                continue
            solidity = float(union.sum()) / hull_area
            if solidity < min_union_solidity:
                continue
            ya, xa = np.nonzero(ma); yb, xb = np.nonzero(mb)
            d_min = 2.0 * np.sqrt(min(ma.sum(), mb.sum()) / np.pi)
            if _neck_ratio(union, (xa.mean(), ya.mean()), (xb.mean(), yb.mean()), d_min) < min_neck_ratio:
                continue
            if evidence is not None:
                k3 = np.ones((3, 3), np.uint8)
                bd = (((cv2.dilate(ma.astype(np.uint8), k3) > 0) & mb)
                      | ((cv2.dilate(mb.astype(np.uint8), k3) > 0) & ma))
                if bd.any():
                    ev = np.asarray(evidence[y0:y1, x0:x1], dtype=np.float32)
                    if float(ev[bd].mean()) < min_boundary_evidence:
                        continue                 # the model sees a wall here
            crop[mb] = a
            merged_away.add(b)
            merged_any = True
        if not merged_any:
            break
    # Relabel densely so callers see consecutive ids.
    ids = np.unique(lab); ids = ids[ids > 0]
    lut = np.zeros(int(lab.max()) + 1, dtype=np.int32)
    lut[ids] = np.arange(1, len(ids) + 1)
    return lut[lab]


def filter_pores(labels: np.ndarray, raw_gray: np.ndarray,
                 cal: Calibration, params: PoreParams, *, apply_depth: bool = True,
                 evidence: np.ndarray | None = None, size_limits: bool = True) -> np.ndarray:
    """Keep pore-like regions (size, compactness, and optionally **depth**); relabel.

    ``depth`` is the local darkness of the region on the *raw* image (a black-tophat
    at the max-pore scale): true holes are deep, soft shadows are shallow — the key
    shadow/hole discriminator for the classical detector. For the model-based
    detector, learned pore-ness already gates candidates, so ``apply_depth=False``
    keeps only the size/compactness checks. ``size_limits=False`` skips the area
    test (anything of at least one pixel passes), for finding the candidates
    the automatic limits are set from.
    """
    if labels.max() == 0:
        return labels
    # Rejoin watershed over-splits before any size/shape test, so a pore cut in
    # two is judged whole rather than as two undersized halves.
    if getattr(params, "merge_oversplit", True):
        labels = merge_oversplit_labels(labels, evidence=evidence)
    lo_um2, hi_um2 = params.area_bounds_um2()
    a2px = cal.area_um2_per_px2 if cal.area_um2_per_px2 > 0 else 1.0
    min_area_px = lo_um2 / a2px
    max_area_px = (hi_um2 * 1.5) / a2px

    depth_map = (cv2.morphologyEx(raw_gray, cv2.MORPH_BLACKHAT,
                                  _kernel(_max_pore_kernel_px(cal, params)))
                 if apply_depth else None)
    props = (regionprops(labels, intensity_image=depth_map) if apply_depth
             else regionprops(labels))

    keep = np.zeros(labels.shape, dtype=np.int32)
    nid = 0
    for p in props:
        if size_limits and not (max(1.0, min_area_px) <= p.area <= max_area_px):
            continue
        if float(getattr(p, "solidity", 1.0) or 1.0) < params.min_solidity:
            continue
        if apply_depth and float(p.intensity_mean) < params.min_depth:   # shallow → shadow
            continue
        nid += 1
        keep[labels == p.label] = nid
    return keep


#: Waist rule: holes in the pore mask up to this fraction of a typical pore's
#: area are filled before anything is measured. Bright specks on the image
#: punch pinholes in a pore, and a pinhole lowers the distance map around it.
PINHOLE_MAX_PORE_FRACTION = 0.08

#: Waist rule: a blob narrower than twice this (after the distance map is
#: smoothed) is not a pore. The seed rule dropped such slivers implicitly, by
#: never giving them a seed; here the floor is stated.
MIN_INSCRIBED_RADIUS_PX = 1.0


def _typical_radius_px(fg: np.ndarray) -> float:
    """Typical pore radius: the median, over blobs, of the largest inscribed radius."""
    lab, n = ndi.label(fg)
    if n == 0:
        return 2.0
    dist = ndi.distance_transform_edt(fg)
    r = np.asarray(ndi.maximum(dist, lab, index=np.arange(1, n + 1)), dtype=float)
    r = r[r >= 1.5]                               # specks say nothing about pore size
    return float(np.median(r)) if r.size else 2.0


def _fill_pinholes(fg: np.ndarray, max_area_px: int) -> np.ndarray:
    """Fill enclosed holes of at most ``max_area_px`` pixels."""
    holes, n = ndi.label(~fg)
    if n == 0:
        return fg
    area = np.bincount(holes.ravel(), minlength=n + 1)
    small = area <= max_area_px
    small[0] = False
    # A "hole" that reaches the image edge is background, whatever its size.
    for edge in (holes[0], holes[-1], holes[:, 0], holes[:, -1]):
        small[np.unique(edge)] = False
    return fg | small[holes]


def split_at_waists(fg: np.ndarray, keep: float = 0.5) -> np.ndarray:
    """Label the pores in a foreground mask, cutting a blob only where it pinches.

    The learned pore map is flat inside a pore, so it has no peak to seed from,
    and seeds placed a fixed distance apart cut any pore large or long enough to
    hold two of them. Shape does separate the cases. Two pores whose masks have
    fused meet at a waist; one pore, round, elongated or irregular, does not.

    Seeds are the summits of the *log* distance map that stand at least
    ``log(1 / keep)`` above the saddle to a neighbouring summit. In plain
    terms: two parts of a blob are separate pores only if the blob narrows
    between them to less than ``keep`` times the width of the narrower part.
    Working in the log makes the test a ratio, so it holds for small and large
    pores alike. Blobs thinner than ``MIN_INSCRIBED_RADIUS_PX`` get no label.
    """
    fg = fg.astype(bool)
    if not fg.any():
        return np.zeros(fg.shape, dtype=np.int32)
    typ_r = _typical_radius_px(fg)
    dist = ndi.distance_transform_edt(fg)
    # Light smoothing, so a ragged outline does not make maxima of its own.
    dist = ndi.gaussian_filter(dist, sigma=max(0.7, 0.15 * typ_r))
    h = float(np.log(1.0 / keep))
    floor = float(np.log(MIN_INSCRIBED_RADIUS_PX * keep))
    logd = np.maximum(np.log(np.maximum(np.where(fg, dist, 0.0), 1e-6)), floor)
    # h-maxima as whole regions: flood the map from h below each summit and take
    # the flat tops. Two summits joined above that level share one top, hence
    # one seed. (skimage's h_maxima marks summit pixels instead, and gives two
    # seeds to two summits of exactly equal height however shallow the saddle.)
    flooded = reconstruction(logd - h, logd, method="dilation")
    tops = local_maxima(flooded) & fg & (flooded > floor + 1e-9)
    markers, n = ndi.label(tops, structure=np.ones((3, 3), bool))
    if n == 0:
        return np.zeros(fg.shape, dtype=np.int32)
    return np.where(fg, watershed(-logd, markers, mask=fg), 0).astype(np.int32)


def pores_from_probability(prob: np.ndarray, region_mask: np.ndarray,
                           cal: Calibration, params: PoreParams) -> np.ndarray:
    """Segment pore instances from a learned foreground **probability** map.

    See :func:`pores_and_params_from_probability`, which also returns the
    parameters the pores were filtered with.
    """
    return pores_and_params_from_probability(prob, region_mask, cal, params)[0]


def pores_and_params_from_probability(prob: np.ndarray, region_mask: np.ndarray,
                                      cal: Calibration, params: PoreParams
                                      ) -> tuple[np.ndarray, PoreParams]:
    """Pore labels from a learned probability map, and the parameters used.

    With ``params.auto_area`` the area limits are set from the candidate pores
    found in ``region_mask`` (:func:`resolve_auto_area`) before anything is
    filtered by size, and the returned parameters carry those limits.

    The map is thresholded to a foreground mask and each blob of it is divided
    into pores by ``params.split_rule``:

    * ``"waist"`` cuts a blob only where it pinches (:func:`split_at_waists`),
      after pinholes are filled.
    * ``"seeds"`` (also used when the rule is unset) places one
      marker per probability maximum, spaced about one typical radius apart, and
      runs a watershed on the probability surface. It cuts large and elongated
      pores in two. Builder V1 uses it.

    Size/shape filtering is applied; the depth filter is skipped because the
    model already learned pore-ness.
    """
    region = region_mask.astype(bool)
    fg = (prob >= 0.5) & region
    if not fg.any():
        return np.zeros(prob.shape, dtype=np.int32), resolve_auto_area(
            np.zeros(prob.shape, dtype=np.int32), cal, params, region)

    if getattr(params, "split_rule", None) == "waist":
        typ_r = _typical_radius_px(fg)
        fg = _fill_pinholes(fg, int(PINHOLE_MAX_PORE_FRACTION * np.pi * typ_r ** 2)) & region
        labels = split_at_waists(fg, float(getattr(params, "waist_ratio", 0.5)))
        params = resolve_auto_area(labels, cal, params, region)
        return filter_pores(labels, None, cal, params, apply_depth=False, evidence=prob), params

    from skimage.feature import peak_local_max

    dist = ndi.distance_transform_edt(fg)
    dvals = dist[fg]
    typ_r = max(2.0, float(np.percentile(dvals, 75))) if dvals.size else 2.0

    smoothed = ndi.gaussian_filter(prob.astype(np.float32), sigma=max(1.0, 0.6 * typ_r))
    smoothed = np.where(region, smoothed, 0.0)
    coords = peak_local_max(smoothed, min_distance=max(2, int(round(typ_r))), labels=region)
    if len(coords):
        coords = coords[fg[coords[:, 0], coords[:, 1]]]

    if len(coords) == 0:
        labels = ndi.label(fg)[0].astype(np.int32)
    else:
        seed = np.zeros(prob.shape, dtype=bool)
        seed[coords[:, 0], coords[:, 1]] = True
        markers, _ = ndi.label(seed)
        basins = watershed(-smoothed, markers, mask=fg)
        labels = np.where(fg, basins, 0).astype(np.int32)

    params = resolve_auto_area(labels, cal, params, region)
    return filter_pores(labels, None, cal, params, apply_depth=False, evidence=prob), params
