"""Region measurement in calibrated units.

Design decisions (documented in ``docs/ALGORITHMS.md``):

* **Area** is the *pixel count* of the filled region (``regionprops.area``)
  multiplied by the per-pixel physical area ``um_per_px_x * um_per_px_y``.
  Counting pixels is more robust for jagged biological boundaries than the
  shoelace area of a polygon, and it is exactly reproducible.

* **Perimeter** uses scikit-image's Crofton estimator
  (``regionprops.perimeter_crofton``), which is substantially less biased than
  the naive 4-/8-connected boundary length that overestimates perimeter on
  diagonal edges (the "staircase" effect). It is converted to µm with the
  isotropic pixel size ``um_per_px`` (geometric mean of x and y).

* **Equivalent diameter** is the diameter of a circle with the same area:
  ``2 * sqrt(area / pi)`` — reported in µm.

An object is flagged ``edge_touching`` when its bounding box reaches the border
of the analysis ROI; such objects are partial and are excluded from pore stats
by default.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np
from skimage.measure import regionprops

from .schema import Calibration


@dataclass
class RegionMeasurement:
    """Raw + calibrated measurements for one connected region."""

    area_px: float
    area_um2: float
    perimeter_px: float
    perimeter_um: float
    equivalent_diameter_um: float
    centroid_px: tuple[float, float]     # (x, y)
    eccentricity: float
    solidity: float
    edge_touching: bool
    polygon: list[tuple[float, float]]   # outer contour, (x, y) px


def largest_contour(mask: np.ndarray) -> np.ndarray | None:
    """Return the largest external contour of a boolean/uint8 mask, or None."""
    m = (mask.astype(np.uint8) > 0).astype(np.uint8)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    return max(contours, key=cv2.contourArea)


def contour_to_polygon(contour: np.ndarray) -> list[tuple[float, float]]:
    pts = contour.reshape(-1, 2)
    return [(float(x), float(y)) for x, y in pts]


def polygon_to_mask(polygon, shape: tuple[int, int]) -> np.ndarray:
    """Rasterize an (x, y) polygon to a boolean mask of the given (H, W) shape."""
    mask = np.zeros(shape, dtype=np.uint8)
    if len(polygon) >= 3:
        pts = np.array([[int(round(x)), int(round(y))] for x, y in polygon], dtype=np.int32)
        cv2.fillPoly(mask, [pts], 1)
    return mask.astype(bool)


def _touches_border(bbox, shape: tuple[int, int]) -> bool:
    min_row, min_col, max_row, max_col = bbox
    h, w = shape
    return min_row <= 0 or min_col <= 0 or max_row >= h or max_col >= w


def measure_mask(mask: np.ndarray, cal: Calibration) -> RegionMeasurement | None:
    """Measure the single foreground region in ``mask`` (largest if several).

    Returns ``None`` if the mask is empty.
    """
    m = (mask.astype(np.uint8) > 0)
    if not m.any():
        return None

    # regionprops on a single-label image (all foreground = label 1).
    labeled = m.astype(np.int32)
    props = regionprops(labeled)
    if not props:
        return None
    p = max(props, key=lambda r: r.area)

    area_px = float(p.area)
    area_um2 = area_px * cal.area_um2_per_px2
    perim_px = float(p.perimeter_crofton)
    perim_um = perim_px * cal.um_per_px
    eqd_um = 2.0 * math.sqrt(area_um2 / math.pi) if area_um2 > 0 else 0.0

    cy, cx = p.centroid  # regionprops returns (row, col) = (y, x)
    contour = largest_contour(m)
    polygon = contour_to_polygon(contour) if contour is not None else []

    return RegionMeasurement(
        area_px=area_px,
        area_um2=area_um2,
        perimeter_px=perim_px,
        perimeter_um=perim_um,
        equivalent_diameter_um=eqd_um,
        centroid_px=(float(cx), float(cy)),
        eccentricity=float(getattr(p, "eccentricity", 0.0) or 0.0),
        solidity=float(getattr(p, "solidity", 1.0) or 1.0),
        edge_touching=_touches_border(p.bbox, m.shape),
        polygon=polygon,
    )


def measure_labels(labels: np.ndarray, cal: Calibration):
    """Measure every labeled region in a label image.

    Yields ``(label_value, RegionMeasurement)`` for each non-zero label. Uses one
    ``regionprops`` pass for efficiency; contours are extracted per region.
    """
    for p in regionprops(labels):
        area_px = float(p.area)
        area_um2 = area_px * cal.area_um2_per_px2
        perim_px = float(p.perimeter_crofton)
        eqd_um = 2.0 * math.sqrt(area_um2 / math.pi) if area_um2 > 0 else 0.0
        cy, cx = p.centroid
        region_mask = (labels == p.label)
        contour = largest_contour(region_mask)
        polygon = contour_to_polygon(contour) if contour is not None else []
        yield p.label, RegionMeasurement(
            area_px=area_px,
            area_um2=area_um2,
            perimeter_px=perim_px,
            perimeter_um=perim_px * cal.um_per_px,
            equivalent_diameter_um=eqd_um,
            centroid_px=(float(cx), float(cy)),
            eccentricity=float(getattr(p, "eccentricity", 0.0) or 0.0),
            solidity=float(getattr(p, "solidity", 1.0) or 1.0),
            edge_touching=_touches_border(p.bbox, labels.shape),
            polygon=polygon,
        )
