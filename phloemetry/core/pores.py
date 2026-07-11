"""Sieve-pore detection and instance extraction.

Sieve pores are **dark holes** in the plate (confirmed from reference imagery).
Their surrounding tone varies: on some micrographs the plate face is mid-gray,
on others the pores sit inside an already-dark cell lumen. A global bright/dark
threshold therefore fails on one morphology or the other.

We instead detect pores with a **black-tophat** transform, which responds to dark
structures *smaller than* a structuring element sized to the largest expected
pore. This is robust to the local background tone, so the same detector works
whether the plate is light or dark.

The dark-blob mask is then turned into individual pore instances (closing broken
rims, dropping specks, watershed-splitting touching pores).
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.filters import threshold_otsu
from skimage.segmentation import watershed

from .schema import Calibration, PoreParams


def _radius_px(area_um2: float, cal: Calibration) -> float:
    area_px = area_um2 / cal.area_um2_per_px2 if cal.area_um2_per_px2 > 0 else 0.0
    return float(np.sqrt(max(area_px, 0.0) / np.pi))


def detect_dark_blob_mask(gray: np.ndarray, region_mask: np.ndarray,
                          cal: Calibration, params: PoreParams) -> np.ndarray:
    """Return a boolean mask of dark sieve-pores within ``region_mask``.

    Sieve pores are dark holes smaller than a plate feature, so a **black-tophat**
    (dark relative to a pore-sized neighbourhood) localizes them regardless of
    whether the plate face is light or dark. The response is AND-ed with an
    absolute-darkness gate (dark class of a global Otsu split) to reject the
    mid-gray wall/lumen shoulders a black-tophat alone would over-flag.
    """
    region = region_mask.astype(bool)
    if not region.any():
        return np.zeros(gray.shape, dtype=bool)

    d_px = max(3, int(round(params.max_diameter_um * cal.px_per_um)))
    if d_px % 2 == 0:
        d_px += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d_px, d_px))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    vals = blackhat[region]
    if vals.max() == 0:
        return np.zeros(gray.shape, dtype=bool)
    try:
        thr = max(float(threshold_otsu(vals)), 1.0)
    except ValueError:
        thr = float(vals.mean() + vals.std())

    dark_level, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    is_dark = gray < dark_level
    return (blackhat > thr) & is_dark & region


def filter_by_shape(labels: np.ndarray, cal: Calibration, params: PoreParams) -> np.ndarray:
    """Drop non-pore-like regions (outside the size range or not compact); relabel.

    Uses the literature-based area bounds (from pore diameters) and a solidity
    floor to remove streaky boundary artifacts and whole-cell holes.
    """
    from skimage.measure import regionprops

    if labels.max() == 0:
        return labels
    lo_um2, hi_um2 = params.area_bounds_um2()
    a2px = cal.area_um2_per_px2 if cal.area_um2_per_px2 > 0 else 1.0
    min_area_px = lo_um2 / a2px
    max_area_px = (hi_um2 * 1.5) / a2px    # slack above nominal max diameter
    keep = np.zeros(labels.shape, dtype=np.int32)
    nid = 0
    for p in regionprops(labels):
        if not (max(1.0, min_area_px) <= p.area <= max_area_px):
            continue
        if float(getattr(p, "solidity", 1.0) or 1.0) < params.min_solidity:
            continue
        nid += 1
        keep[labels == p.label] = nid
    return keep


def extract_pore_labels(pore_mask: np.ndarray, cal: Calibration, params: PoreParams) -> np.ndarray:
    """Return an int32 label image of individual pores within ``pore_mask``."""
    mask = pore_mask.astype(bool)
    if not mask.any():
        return np.zeros(mask.shape, dtype=np.int32)

    # Close broken rims.
    if params.close_um > 0:
        r = max(1, int(round(params.close_um * cal.px_per_um)))
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, k).astype(bool)

    # Drop specks below the noise floor.
    lo_um2, _ = params.area_bounds_um2()
    min_area_px = lo_um2 / cal.area_um2_per_px2 if cal.area_um2_per_px2 > 0 else 0
    if min_area_px > 0:
        labels, n = ndi.label(mask)
        if n:
            sizes = ndi.sum(np.ones_like(labels), labels, index=np.arange(1, n + 1))
            keep = np.isin(labels, 1 + np.where(sizes >= min_area_px)[0])
            mask = keep

    if not mask.any():
        return np.zeros(mask.shape, dtype=np.int32)

    if not params.watershed:
        return ndi.label(mask)[0].astype(np.int32)

    distance = ndi.distance_transform_edt(mask)
    min_dist = max(2, int(round(_radius_px(max(lo_um2, 1e-9), cal))) or 2)
    peaks = peak_local_max(distance, min_distance=min_dist, labels=mask)
    if len(peaks) == 0:
        return ndi.label(mask)[0].astype(np.int32)
    peak_mask = np.zeros(mask.shape, dtype=bool)
    peak_mask[tuple(peaks.T)] = True
    markers, _ = ndi.label(peak_mask)
    return watershed(-distance, markers, mask=mask).astype(np.int32)
