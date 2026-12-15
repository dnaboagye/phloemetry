"""Pre-segmentation cleanup for real SEM artifacts.

SEM micrographs commonly show uneven illumination (shading across the field),
charging (bright blooming), and speckle noise at low contrast. This module
applies, in order:

1. **Background flattening** — subtract a morphological opening (a "rolling ball"
   estimate of the slowly varying background) to remove shading gradients.
2. **Denoising** — edge-preserving non-local-means to suppress speckle without
   blurring pore rims.
3. **Local contrast** — CLAHE (contrast-limited adaptive histogram equalization)
   to normalize contrast across regions of differing brightness.

Each step is individually toggleable via :class:`PreprocessingParams` so the
exact recipe is recorded with the results (reproducibility).
"""

from __future__ import annotations

import cv2
import numpy as np

from .schema import Calibration, PreprocessingParams


def _odd(n: int) -> int:
    n = max(1, int(round(n)))
    return n if n % 2 == 1 else n + 1


def flatten_background(gray: np.ndarray, ball_radius_px: int) -> np.ndarray:
    """Remove slowly varying illumination via morphological opening subtraction.

    A large elliptical opening estimates the background (structures larger than
    the ball survive); subtracting it flattens shading while preserving pores.
    """
    r = max(1, int(ball_radius_px))
    ksize = _odd(2 * r + 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    background = cv2.morphologyEx(gray, cv2.MORPH_OPEN, kernel)
    flat = cv2.subtract(gray, background)
    # Re-stretch to full range so downstream thresholds see consistent contrast.
    return cv2.normalize(flat, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def denoise(gray: np.ndarray, strength: float) -> np.ndarray:
    """Edge-preserving non-local-means denoising. ``strength`` scales ``h``."""
    h = max(1.0, 3.0 * float(strength))
    return cv2.fastNlMeansDenoising(gray, None, h=h, templateWindowSize=7, searchWindowSize=21)


def apply_clahe(gray: np.ndarray, clip: float, grid: int) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=float(clip), tileGridSize=(int(grid), int(grid)))
    return clahe.apply(gray)


def pore_contrast_image(gray: np.ndarray, denoise_strength: float = 1.0) -> np.ndarray:
    """Image tuned for **pore** detection: denoise then boost *local* contrast.

    Sieve pores in the darkest part of a plate have low local contrast; CLAHE
    normalizes contrast across the field so those pores become detectable, while
    (unlike background subtraction) preserving that pores are locally dark. Used by
    both the auto pipeline and the draw-tube-then-detect workflow.
    """
    den = denoise(gray, denoise_strength) if denoise_strength > 0 else gray
    return cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(den)


def preprocess(gray: np.ndarray, params: PreprocessingParams, cal: Calibration) -> np.ndarray:
    """Run the configured preprocessing chain and return an 8-bit image.

    ``cal`` converts the physical background-ball radius (µm) into pixels so the
    same parameters behave consistently across magnifications.
    """
    out = gray
    if params.subtract_background:
        ball_px = max(1, int(round(params.background_ball_um * cal.px_per_um)))
        out = flatten_background(out, ball_px)
    if params.denoise:
        out = denoise(out, params.denoise_strength)
    if params.clahe:
        out = apply_clahe(out, params.clahe_clip, params.clahe_grid)
    return out
