"""Render detection overlays onto a micrograph.

Draws sieve-tube outlines, plate boundaries, and pore contours with numbered
labels over the original image. Used both for on-screen review (the GUI reads
the same colors) and for the exported annotated PNG, so what you see matches what
you export. Excluded pores (edge-touching / filtered) are drawn dimmed so they
are visible but distinguishable from measured pores.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from .schema import ImageAnalysisResult

# BGR colors (OpenCV order).
COLOR_TUBE = (0, 200, 255)      # amber
COLOR_PLATE = (255, 120, 0)     # blue
COLOR_PORE = (0, 230, 0)        # green
COLOR_PORE_EXCLUDED = (120, 120, 120)  # gray
COLOR_LABEL = (255, 255, 255)

# Contribution bands, high to low. Colourblind-safe orange-to-blue ramp by
# default: the reds of Mullendore et al. Figure 3C are hard to separate with
# deuteranopia. The user can override these per band; this is the fallback and
# the single source of truth shared with the on-screen canvas.
DEFAULT_BAND_COLORS = ("#D66014", "#F6BE64", "#78AAD7")


def hex_to_bgr(value: str) -> tuple[int, int, int]:
    v = value.lstrip("#")
    return int(v[4:6], 16), int(v[2:4], 16), int(v[0:2], 16)

# Estimated geometry is magenta everywhere. Deliberately distinct from all three
# measured-outline colours (amber tube, blue plate, green pore) and from the
# contribution ramp, so an estimate can never be mistaken for a measurement.
COLOR_ESTIMATE = (200, 60, 210)   # BGR
#: Material lying over a sieve plate: a transparent red mask.
COLOR_OCCLUSION = (40, 40, 235)   # BGR


def _to_bgr(base: np.ndarray) -> np.ndarray:
    if base.ndim == 2:
        return cv2.cvtColor(base, cv2.COLOR_GRAY2BGR)
    if base.shape[2] == 3:
        # Assume incoming display arrays are RGB; convert to BGR for cv2 drawing.
        return cv2.cvtColor(base, cv2.COLOR_RGB2BGR)
    return base.copy()


def _label_with_halo(img, text, org, color, scale, thick):
    """Text with a dark outline, so it stays legible over bright cell wall."""
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0),
                thick + 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color,
                thick, cv2.LINE_AA)


def _dashed_poly(img, pts, color, width, dash: float = 14.0):
    """Draw a closed polygon dashed: estimated geometry is never drawn solid.

    Dashes are laid out along cumulative arc length rather than per edge, so a
    contour made of many short segments still dashes instead of looking solid.
    """
    p = _poly(pts).astype(float)
    n = len(p)
    if n < 2:
        return
    carry = 0.0                       # distance travelled since the last flip
    on = True
    for i in range(n):
        a, b = p[i], p[(i + 1) % n]
        seg = float(np.hypot(*(b - a)))
        t = 0.0
        while t < seg:
            step = min(dash - carry, seg - t)
            if on:
                pa = a + (b - a) * (t / seg)
                pb = a + (b - a) * ((t + step) / seg)
                cv2.line(img, (int(pa[0]), int(pa[1])), (int(pb[0]), int(pb[1])),
                         color, width, cv2.LINE_AA)
            t += step
            carry += step
            if carry >= dash:
                carry = 0.0
                on = not on


def _dashed_line(img, p0, p1, color, width, dash: float = 12.0):
    _dashed_poly(img, [p0, p1, p1, p0], color, width, dash)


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
    show_contributions: bool = False,
    band_colors: tuple[str, ...] | list[str] | None = None,
    show_reconstruction: bool = False,
    show_tilt: bool = False,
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

    if show_reconstruction:
        # Shade what was estimated rather than measured, and dash the intact edge.
        for pl in result.plates:
            rc = getattr(pl, "reconstruction", None)
            # The cut end found on the plate: a solid line, wider than the plate
            # outline that is drawn over it afterwards.
            for line in getattr(pl, "cut_edges", None) or []:
                if len(line) >= 2:
                    cv2.polylines(canvas, [_poly(line)], False, COLOR_ESTIMATE,
                                  2 * plate_w + 2, cv2.LINE_AA)
            if rc is None or not rc.ok or len(rc.reconstructed_polygon) < 3:
                continue
            shade = canvas.copy()
            cv2.fillPoly(shade, [_poly(rc.reconstructed_polygon)], COLOR_ESTIMATE)
            if len(pl.polygon) >= 3:
                cv2.fillPoly(shade, [_poly(pl.polygon)], (0, 0, 0))
                mask = np.zeros(canvas.shape[:2], np.uint8)
                cv2.fillPoly(mask, [_poly(rc.reconstructed_polygon)], 1)
                cv2.fillPoly(mask, [_poly(pl.polygon)], 0)
                blended = cv2.addWeighted(
                    canvas, 0.72,
                    np.full_like(canvas, COLOR_ESTIMATE, dtype=np.uint8), 0.28, 0.0)
                canvas[mask.astype(bool)] = blended[mask.astype(bool)]
            _dashed_poly(canvas, rc.reconstructed_polygon, COLOR_ESTIMATE,
                         max(2, int(round(thickness * scale))))

    if show_plates:
        # Material lying over a plate, as a transparent red mask. A dismissed
        # one is not an occlusion and is not drawn.
        occ = np.zeros(canvas.shape[:2], np.uint8)
        for pl in result.plates:
            for o in getattr(pl, "occlusions", []) or []:
                if o.treatment != "dismissed" and len(o.polygon) >= 3:
                    cv2.fillPoly(occ, [_poly(o.polygon)], 1)
        if occ.any():
            blended = cv2.addWeighted(
                canvas, 0.62, np.full_like(canvas, COLOR_OCCLUSION, dtype=np.uint8), 0.38, 0.0)
            canvas[occ.astype(bool)] = blended[occ.astype(bool)]

    if show_contributions:
        # Translucent fills under the outlines, so the banding never reads as an
        # annotation. Pores without a band (k not computed) are simply skipped.
        bands = [hex_to_bgr(c) for c in (band_colors or DEFAULT_BAND_COLORS)]
        fill = canvas.copy()
        for pore in result.pores:
            b = getattr(pore, "k_contribution_band", None)
            if b is None or not (1 <= b <= 3) or len(pore.polygon) < 3:
                continue
            cv2.fillPoly(fill, [_poly(pore.polygon)], bands[b - 1])
        cv2.addWeighted(fill, 0.58, canvas, 0.42, 0.0, dst=canvas)

    if show_tubes:
        for t in result.tubes:
            if len(t.polygon) >= 3:
                cv2.polylines(canvas, [_poly(t.polygon)], True, COLOR_TUBE, tube_w)
                if len(result.tubes) > 1:
                    # Several tubes: number them, as the tables do.
                    tx, ty = min(t.polygon, key=lambda pt: pt[1])
                    _label_with_halo(canvas, f"Tube {t.id}",
                                     (int(tx), max(int(30 * scale), int(ty) - int(12 * scale))),
                                     COLOR_TUBE, max(0.8, font_scale * 2.0), lab_th + 1)
    if show_plates:
        for p in result.plates:
            if len(p.polygon) >= 3:
                cv2.polylines(canvas, [_poly(p.polygon)], True, COLOR_PLATE, plate_w)
    if show_tilt:
        for pl in result.plates:
            tl = getattr(pl, "tilt", None)
            if tl is None or not tl.ok or not tl.cos_theta:
                continue
            cx, cy = pl.centroid_px
            comp = math.radians(tl.axis_deg or 0.0)
            hinge = comp + math.pi / 2.0
            xs = [p[0] for p in pl.polygon] or [cx]
            ys = [p[1] for p in pl.polygon] or [cy]
            # Keep the indicator roughly within the plate rather than spanning
            # the frame, so it reads as belonging to this plate.
            span = max(30.0, 0.40 * max(max(xs) - min(xs), max(ys) - min(ys)))
            w = max(2, int(round(thickness * scale)))
            # Hinge solid: the axis the plate is tipped about, nothing foreshortened
            # along it. Compression dashed and shorter by cos(theta): the direction
            # lengths are squashed.
            hdx, hdy = math.cos(hinge) * span, math.sin(hinge) * span
            cv2.line(canvas, (int(cx - hdx), int(cy - hdy)),
                     (int(cx + hdx), int(cy + hdy)), COLOR_ESTIMATE, w, cv2.LINE_AA)
            cl = span * tl.cos_theta
            cdx, cdy = math.cos(comp) * cl, math.sin(comp) * cl
            _dashed_line(canvas, (cx - cdx, cy - cdy), (cx + cdx, cy + cdy),
                         COLOR_ESTIMATE, w)
            # The plate as it would look face-on: stretched back out along the
            # compression direction. This is exactly what the correction undoes.
            # Skipped when it would not fit in frame, which is common at large
            # angles: a clipped outline running off every edge is noise, and the
            # angle and axes already carry the information.
            if len(pl.polygon) >= 3 and tl.cos_theta > 0:
                ca, sa = math.cos(comp), math.sin(comp)
                flat = []
                for x, y in pl.polygon:
                    dx, dy = x - cx, y - cy
                    al = (dx * ca + dy * sa) / tl.cos_theta
                    ac = -dx * sa + dy * ca
                    flat.append((cx + al * ca - ac * sa, cy + al * sa + ac * ca))
                h, wpx = canvas.shape[:2]
                if all(0 <= fx < wpx and 0 <= fy < h for fx, fy in flat):
                    _dashed_poly(canvas, flat, COLOR_ESTIMATE, max(1, w - 1), dash=18.0)
            _label_with_halo(canvas, f"{tl.theta_deg:.0f} deg",
                             (int(cx) + 10, int(cy) - 10), COLOR_ESTIMATE,
                             max(0.85, font_scale * 2.2), lab_th + 2)

    if show_pores:
        for pore in result.pores:
            color = COLOR_PORE_EXCLUDED if pore.excluded else COLOR_PORE
            if show_contributions and not pore.excluded:
                # Mute the outline under a heat fill: at full strength the green
                # competes with the banding and neither reads cleanly.
                color = tuple(int(c * 0.45) for c in color)
            if len(pore.polygon) >= 3:
                cv2.polylines(canvas, [_poly(pore.polygon)], True, color, pore_w)
            if show_labels:
                cx, cy = pore.centroid_px
                cv2.putText(canvas, str(pore.id), (int(cx) + 2, int(cy) - 2),
                            cv2.FONT_HERSHEY_SIMPLEX, font_scale, COLOR_LABEL, lab_th,
                            cv2.LINE_AA)

    return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)


def save_overlay_png(base_image: np.ndarray, result: ImageAnalysisResult, path: str,
                     **layers) -> None:
    """Write the annotated image. ``layers`` are forwarded to :func:`render_overlay`.

    The caller passes whichever optional layers were on screen, so an exported
    figure matches what was actually reviewed rather than a bare outline set.
    """
    rgb = render_overlay(base_image, result, **layers)
    cv2.imwrite(path, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
