"""Classical segmentation of tissue, sieve tubes, and sieve plates.

Model of an en-face sieve-plate micrograph
------------------------------------------
The plate wall images as connected *bright* tissue; the sieve pores are *holes*
through it (locally dark, enclosed by wall). This yields a clean, defensible
relationship used throughout the classical pipeline:

* ``tissue``  = bright foreground (Otsu threshold + light morphology).
* ``filled``  = ``tissue`` with interior holes filled ⇒ the solid plate/cell region.
* ``pores``   = ``filled`` AND NOT ``tissue`` ⇒ exactly the enclosed holes.

A **sieve tube** cross-section is a large filled connected component; its outer
contour is the tube outline (area, perimeter). The **sieve plate** for that tube
defaults to the same filled region (in en-face view the cell outline bounds the
plate); the user can redraw it in the annotation UI when the two differ.

Everything is polarity-robust for the common SEM case (topographic secondary-
electron images where raised wall is bright). Images with inverted contrast can
be handled by pre-inverting; this is exposed as a future parameter.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy import ndimage as ndi

from .schema import Calibration, SegmentationParams


@dataclass
class TissueSegmentation:
    tissue: np.ndarray        # bool foreground (wall material)
    filled: np.ndarray        # bool, holes filled (solid plate/cell region)
    pores_raw: np.ndarray     # bool, enclosed holes (candidate pores, pre-filter)


def segment_tissue(gray: np.ndarray, cal: Calibration, params: SegmentationParams) -> TissueSegmentation:
    """Threshold the wall material and derive the filled region and hole mask."""
    # Otsu global threshold; wall material is the bright class.
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    tissue = binary > 0

    # Light morphological cleanup at a physical scale (~0.1 µm) so it is
    # magnification-independent.
    r = max(1, int(round(0.1 * cal.px_per_um)))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    tissue_u8 = cv2.morphologyEx(tissue.astype(np.uint8), cv2.MORPH_OPEN, k)
    tissue_u8 = cv2.morphologyEx(tissue_u8, cv2.MORPH_CLOSE, k)
    tissue = tissue_u8.astype(bool)

    filled = ndi.binary_fill_holes(tissue)
    pores_raw = filled & ~tissue
    return TissueSegmentation(tissue=tissue, filled=filled, pores_raw=pores_raw)


def find_components(filled: np.ndarray, cal: Calibration, min_area_um2: float) -> list[np.ndarray]:
    """Return per-component boolean masks of filled regions above a min area.

    Sorted by descending area (largest tube first). Supports multiple tubes per
    image (the user confirmed images can contain several).
    """
    min_area_px = min_area_um2 / cal.area_um2_per_px2 if cal.area_um2_per_px2 > 0 else 0
    labels, n = ndi.label(filled)
    masks: list[tuple[float, np.ndarray]] = []
    for lab in range(1, n + 1):
        comp = labels == lab
        area = int(comp.sum())
        if area >= min_area_px:
            masks.append((area, comp))
    masks.sort(key=lambda t: t[0], reverse=True)
    return [m for _, m in masks]
