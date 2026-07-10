"""Sieve-pore instance extraction from a candidate hole mask.

Given the enclosed-hole mask for one plate, this produces a **label image** where
each connected pore has a distinct integer id. Touching or barely-separated pores
are split with a distance-transform watershed so they are counted individually.

Steps:
1. Optional morphological closing to bridge broken pore rims (``close_um``).
2. Remove specks below the noise floor (``min_area_um2``) before splitting.
3. If enabled, split merged blobs via watershed on the Euclidean distance
   transform, seeded at local maxima.

Filtering by area, solidity, and edge-touching is applied downstream in the
pipeline (so the same label image can be re-filtered without re-segmenting).
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.segmentation import watershed

from .schema import Calibration, PoreParams


def _radius_px(area_um2: float, cal: Calibration) -> float:
    area_px = area_um2 / cal.area_um2_per_px2 if cal.area_um2_per_px2 > 0 else 0.0
    return float(np.sqrt(max(area_px, 0.0) / np.pi))


def extract_pore_labels(pore_mask: np.ndarray, cal: Calibration, params: PoreParams) -> np.ndarray:
    """Return an int32 label image of individual pores within ``pore_mask``."""
    mask = pore_mask.astype(bool)
    if not mask.any():
        return np.zeros(mask.shape, dtype=np.int32)

    # 1. Close broken rims.
    if params.close_um > 0:
        r = max(1, int(round(params.close_um * cal.px_per_um)))
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, k).astype(bool)

    # 2. Drop specks below the noise floor.
    min_area_px = params.min_area_um2 / cal.area_um2_per_px2 if cal.area_um2_per_px2 > 0 else 0
    if min_area_px > 0:
        labels, n = ndi.label(mask)
        if n:
            sizes = ndi.sum(np.ones_like(labels), labels, index=np.arange(1, n + 1))
            keep = np.isin(labels, 1 + np.where(sizes >= min_area_px)[0])
            mask = keep

    if not mask.any():
        return np.zeros(mask.shape, dtype=np.int32)

    # 3. Split touching pores (or just label if watershed disabled).
    if not params.watershed:
        return ndi.label(mask)[0].astype(np.int32)

    distance = ndi.distance_transform_edt(mask)
    # Minimum separation between pore centers ~ the radius of the smallest allowed
    # pore, so genuinely distinct pores get separate seeds without over-splitting.
    min_dist = max(2, int(round(_radius_px(max(params.min_area_um2, 1e-9), cal))) or 2)
    peaks = peak_local_max(distance, min_distance=min_dist, labels=mask)
    if len(peaks) == 0:
        return ndi.label(mask)[0].astype(np.int32)
    peak_mask = np.zeros(mask.shape, dtype=bool)
    peak_mask[tuple(peaks.T)] = True
    markers, _ = ndi.label(peak_mask)
    labels = watershed(-distance, markers, mask=mask)
    return labels.astype(np.int32)
