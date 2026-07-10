"""Render detection overlays onto a micrograph.

Draws sieve-tube outlines, plate boundaries, and pore contours with numbered
labels over the original image. Used both for on-screen review (the GUI reads
the same colors) and for the exported annotated PNG, so what you see matches what
you export. Excluded pores (edge-touching / filtered) are drawn dimmed so they
are visible but distinguishable from measured pores.
"""

from __future__ import annotations

import cv2
import numpy as np

from .schema import ImageAnalysisResult

# BGR colors (OpenCV order).
COLOR_TUBE = (0, 200, 255)      # amber
COLOR_PLATE = (255, 120, 0)     # blue
COLOR_PORE = (0, 230, 0)        # green
COLOR_PORE_EXCLUDED = (120, 120, 120)  # gray
COLOR_LABEL = (255, 255, 255)


def _to_bgr(base: np.ndarray) -> np.ndarray:
    if base.ndim == 2:
        return cv2.cvtColor(base, cv2.COLOR_GRAY2BGR)
    if base.shape[2] == 3:
        # Assume incoming display arrays are RGB; convert to BGR for cv2 drawing.
        return cv2.cvtColor(base, cv2.COLOR_RGB2BGR)
    return base.copy()


def _poly(pts):
    return np.array([[int(round(x)), int(round(y))] for x, y in pts], dtype=np.int32)


def render_overlay(
    base_image: np.ndarray,
    result: ImageAnalysisResult,
    *,
    show_tubes: bool = True,
    show_plates: bool = True,
    show_pores: bool = True,
    show_labels: bool = True,
    thickness: int = 2,
) -> np.ndarray:
    """Return an RGB image with overlays drawn. ``base_image`` may be gray or RGB."""
    canvas = _to_bgr(base_image)
    scale = max(canvas.shape[0], canvas.shape[1]) / 1500.0
    font_scale = max(0.4, 0.5 * scale)
    lab_th = max(1, int(round(thickness * 0.6)))
    # Scale line widths with image size so outlines stay visible on large images.
    tube_w = max(4, int(round(thickness * 2.5 * scale)))   # tube deliberately thickest
    plate_w = max(2, int(round(thickness * scale)))
    pore_w = max(1, int(round(thickness * 0.8 * scale)))

    if show_tubes:
        for t in result.tubes:
            if len(t.polygon) >= 3:
                cv2.polylines(canvas, [_poly(t.polygon)], True, COLOR_TUBE, tube_w)
    if show_plates:
        for p in result.plates:
            if len(p.polygon) >= 3:
                cv2.polylines(canvas, [_poly(p.polygon)], True, COLOR_PLATE, plate_w)
    if show_pores:
        for pore in result.pores:
            color = COLOR_PORE_EXCLUDED if pore.excluded else COLOR_PORE
            if len(pore.polygon) >= 3:
                cv2.polylines(canvas, [_poly(pore.polygon)], True, color, pore_w)
            if show_labels:
                cx, cy = pore.centroid_px
                cv2.putText(canvas, str(pore.id), (int(cx) + 2, int(cy) - 2),
                            cv2.FONT_HERSHEY_SIMPLEX, font_scale, COLOR_LABEL, lab_th,
                            cv2.LINE_AA)

    return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)


def save_overlay_png(base_image: np.ndarray, result: ImageAnalysisResult, path: str) -> None:
    rgb = render_overlay(base_image, result)
    cv2.imwrite(path, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
