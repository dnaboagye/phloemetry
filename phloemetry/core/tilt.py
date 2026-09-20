"""Estimate how far a sieve plate is tilted away from the viewing plane.

Why
---
Larger sieve tubes carry plates set at an angle to the tube axis, which increases
their surface area. Seen face-on, an angled plate and every pore in it are
foreshortened: lengths along one direction are compressed by ``cos(theta)`` while
lengths perpendicular to it are unchanged. Areas measured from such a micrograph
are therefore too small by a factor of ``cos(theta)``, and since conductance goes
as the square of pore area, k is biased downward.

The correction is trivial once the angle is known::

    a_true = a_projected / cos(theta)

applied to the plate and to every pore. Estimating the angle from a single
face-on image is the whole problem.

Zeroing on a flat plate
-----------------------
The affine fit below removes *any* uniform compression, including one the pores
were born with. On five morning-glory plates a reviewer judged face-on the fit
still found 0.73 to 0.89 (median 0.79) with a strong common direction, i.e.
every flat plate would read as 28 to 43 degrees of tilt. So the fitted
compression is divided by the flat-plate value before the angle is read
(:data:`INTRINSIC_PORE_COMPRESSION`, per-species via the conductivity settings):
only compression beyond what a flat plate shows is tilt.

Why the obvious estimator does not work
---------------------------------------
The textbook approach is: if pores are circular in the plate plane, projection
turns each into an ellipse whose axis ratio *is* ``cos(theta)``, so read it off
the pores. Measured on eight reviewed plates, the median pore axis ratio was 0.49
to 0.69 on **every** plate, including ones sitting square to the viewer. Sieve
pores are intrinsically elongated. Reading ``cos(theta)`` off the axis ratio would
claim every plate is tilted 47 to 61 degrees, which is nonsense.

What does work
--------------
Tilt is a *uniform affine compression* of the whole plate along one direction. It
does not require pores to be round, only to be **randomly oriented** in the plate
plane. Compression then makes their major axes cluster perpendicular to it, so we
can search for the ``(c, phi)`` whose removal makes the orientation distribution
most uniform. Validated by applying a known compression to a real plate whose
pores show no intrinsic alignment: the fit recovered ``c`` to within 0.03 and the
direction to within 2 degrees, from ``c = 0.87`` down to ``c = 0.34``.

That still leaves an ambiguity: pores that are intrinsically *aligned* look exactly
like tilt. The plate outline is the only independent check available, and it is a
weak one. Tilt compresses the outline along the same direction as it compresses
the pores, so the *direction* can be compared. The *magnitude* cannot: a plate is
not a circle in its own plane, so its projected axis ratio mixes tilt with
intrinsic shape (a reviewed plate with no pore signal at all still had an outline
ratio of 0.64). And a near-round outline has no defensible major axis to compare
at all.

So the outline is used for direction only, with a tolerance that widens as the
outline approaches circular, and a mismatch raises a warning rather than
suppressing the result. Refusing on it was rejecting plates that are visibly
angled.

The limit this runs into
------------------------
A pore is a short bore through a plate of thickness ``lp``, not a hole in a film.
Viewed at an angle the near and far rims separate by ``lp * tan(theta)``, and what
is visible is their overlap, which is *smaller* than the true aperture projected.
So beyond a modest angle the measured pore areas are themselves wrong and dividing
by ``cos(theta)`` under-corrects. Where ``lp`` is comparable to the pore diameter,
as in *Ipomoea* (``lp`` about 1 um, pores about 1 um across), that bites at quite
small angles. Channels normally run normal to the plate face, so this occlusion is real, and a
tilt-corrected k is therefore a **lower bound**: the pore areas it starts from are
already under-measured. The correction is still applied, with a prominent warning,
because a partly corrected value is closer to the truth than none.

How severe the occlusion is scales directly with ``lp``, which the user enters per
project and which varies by species. A plate thin relative to its pores tolerates
a large angle; one as thick as its pores are wide does not. That makes ``lp``
worth measuring rather than assuming: it sets both k itself and how far the tilt
result can be trusted. See :data:`MAX_BORE_OFFSET_RATIO`.

Plates that are not tilted
--------------------------
Many plates sit square to the viewer, and the estimator has to say so rather than
manufacture an angle. Two independent ways out: pore orientations statistically
indistinguishable from random (no foreshortening to measure at all), or a pore
estimate the plate outline refuses to corroborate. Both return ``ok=False`` with
the reason, and no correction is applied.

Compound plates
---------------
A plate divided into several sieve areas by wall bars is treated as one surface
with one angle. The bars are part of the plate: they carry no flow, so they belong
in the plate area, and leaving them out would inflate porosity and conductivity.
The segmented plate outline already encloses them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional, Sequence

import cv2
import numpy as np

from .schema import PoreMeasurement

# A pore population needs to be big enough for circular statistics to mean
# anything. Below this the orientation distribution is noise.
MIN_PORES = 25
# Orientation clustering is compared against what uniform data would give for the
# same sample size: E[R] ~ sqrt(pi) / (2 sqrt(n)). Below this multiple of that
# expectation there is no directional signal, so the plate is called untilted.
MIN_R_OVER_NULL = 2.0
# The plate outline corroborates the pore estimate, but only weakly and only for
# *direction*. Its magnitude is not usable: a plate is not a circle in its own
# plane, so its projected axis ratio mixes tilt with intrinsic shape. Measured on
# a plate with no pore signal at all (2010), the outline still read 0.64. And its
# direction is only meaningful when the outline is elliptical enough to have one:
# a near-round outline has no defensible major axis, so the tolerance widens as
# the outline approaches circular, up to no constraint at all.
MAX_ANGLE_DISAGREEMENT_DEG = 25.0
# Above this outline ratio the outline is too round to testify about direction.
OUTLINE_ROUND_LIMIT = 0.90
# Bore occlusion. lp*tan(theta) separates the near and far rims; expressed as a
# fraction of pore diameter, 0.25 already costs about a fifth of the visible
# aperture *if* the channels run perpendicular to the plate face. Whether they do,
# or instead stay parallel to the tube axis (in which case looking down the tube
# sees straight through and there is no occlusion at all), is unresolved for this
# material. So exceeding this raises a prominent warning and marks the corrected k
# a lower bound, rather than refusing the correction outright.
MAX_BORE_OFFSET_RATIO = 0.25
# Below this much compression the plate is square enough to leave alone.
MIN_CORRECTABLE_COS = 0.995
# Intrinsic, *common-direction* pore elongation of a flat plate. The affine fit
# above removes any uniform compression, including one the pores were born with:
# on five morning-glory plates the reviewer judged face-on (SP24 P1S1 4m 1024,
# 1027, 2005, 2006, 2002) the fitted compression was 0.89, 0.79, 0.79, 0.73 and
# 0.80 (median 0.79) with strong orientation signals (4 to 8x the uniform
# expectation), so every flat plate read as 28 to 43 degrees of tilt. Only the
# compression *beyond* this level is tilt: cos(theta) = c_fit / c_intrinsic.
# Species-specific; ConductivityParams.intrinsic_pore_ratio overrides it.
INTRINSIC_PORE_COMPRESSION = 0.79


@dataclass
class TiltEstimate:
    """How far the plate is tilted, and whether that is trustworthy."""

    ok: bool
    cos_theta: float = 1.0
    theta_deg: float = 0.0
    axis_deg: float = 0.0
    pore_ratio: float = 1.0
    outline_ratio: float = 1.0
    angle_disagreement_deg: float = 0.0
    orientation_signal: float = 0.0        # R relative to the uniform expectation
    bore_offset_ratio: float = 0.0
    severe_bore_occlusion: bool = False
    n_pores: int = 0
    notes: list[str] = field(default_factory=list)

    @property
    def area_factor(self) -> float:
        """Multiply a projected area by this to get the in-plane area."""
        return 1.0 / self.cos_theta if self.ok and self.cos_theta > 0 else 1.0


# --------------------------------------------------------------------------- #
# shape primitives
# --------------------------------------------------------------------------- #
def _ellipse(polygon) -> Optional[tuple[float, float, float]]:
    """Fit an ellipse to a polygon, returning ``(semi_major, semi_minor, angle)``.

    ``angle`` is the major axis direction in radians, taken modulo pi because an
    axis has no head or tail. Needs five points, which is OpenCV's minimum.
    """
    if len(polygon) < 5:
        return None
    pts = np.array([[float(x), float(y)] for x, y in polygon], dtype=np.float32)
    (_, _), (a_ax, b_ax), ang = cv2.fitEllipse(pts)
    if min(a_ax, b_ax) <= 0:
        return None
    major, minor = max(a_ax, b_ax), min(a_ax, b_ax)
    # OpenCV reports the angle of the *first* returned axis; verified against
    # synthetic ellipses of known orientation.
    theta = math.radians(ang if a_ax >= b_ax else ang + 90.0) % math.pi
    return major / 2.0, minor / 2.0, theta


def pore_shapes(pores: Sequence[PoreMeasurement]) -> list[tuple[float, float, float]]:
    out = []
    for p in pores:
        e = _ellipse(p.polygon)
        if e is not None:
            out.append(e)
    return out


def axial_resultant(thetas: np.ndarray) -> float:
    """Mean resultant length of axial (mod pi) directions: 0 uniform, 1 aligned."""
    if thetas.size == 0:
        return 0.0
    return float(math.hypot(float(np.mean(np.cos(2 * thetas))),
                            float(np.mean(np.sin(2 * thetas)))))


def _uncompressed_directions(shapes, c: float, phi: float) -> np.ndarray:
    """Major-axis directions after undoing a compression of ``c`` along ``phi``."""
    cp, sp = math.cos(phi), math.sin(phi)
    rot = np.array([[cp, -sp], [sp, cp]])
    t_inv = rot @ np.diag([1.0 / c, 1.0]) @ rot.T
    out = np.empty(len(shapes))
    for i, (a, b, th) in enumerate(shapes):
        ct, st = math.cos(th), math.sin(th)
        r = np.array([[ct, -st], [st, ct]])
        m = t_inv @ (r @ np.diag([a * a, b * b]) @ r.T) @ t_inv.T
        w, v = np.linalg.eigh(m)
        vmax = v[:, int(np.argmax(w))]
        out[i] = math.atan2(vmax[1], vmax[0]) % math.pi
    return out


def fit_compression(shapes, *, coarse: int = 37,
                    c_min: float = 0.25) -> tuple[float, float, float]:
    """Find the ``(c, phi)`` whose removal makes pore orientations most uniform.

    Coarse grid then a local refinement. Returns ``(c, phi, residual_R)``; a small
    residual means the un-compressed population really is isotropic, which is the
    model working rather than merely fitting.
    """
    if not shapes:
        return 1.0, 0.0, 0.0
    best = (1.0, 0.0, axial_resultant(np.array([s[2] for s in shapes])))
    for phi in np.linspace(0, math.pi, coarse, endpoint=False):
        for c in np.linspace(c_min, 1.0, coarse):
            r = axial_resultant(_uncompressed_directions(shapes, c, phi))
            if r < best[2]:
                best = (float(c), float(phi), r)
    # Refine around the coarse optimum.
    c0, phi0, _ = best
    dphi = math.pi / coarse
    dc = (1.0 - c_min) / coarse
    for phi in np.linspace(phi0 - dphi, phi0 + dphi, 9):
        for c in np.linspace(max(c_min, c0 - dc), min(1.0, c0 + dc), 9):
            r = axial_resultant(_uncompressed_directions(shapes, c, phi % math.pi))
            if r < best[2]:
                best = (float(c), float(phi % math.pi), r)
    return best


def outline_compression(plate_polygon) -> Optional[tuple[float, float]]:
    """Compression implied by the plate outline: ``(ratio, direction)``.

    A tilted disc projects to an ellipse whose *minor* axis lies along the
    compression direction, so the direction is the major axis turned 90 degrees.
    """
    e = _ellipse(plate_polygon)
    if e is None:
        return None
    major, minor, theta = e
    return minor / major, (theta + math.pi / 2.0) % math.pi


def _axis_delta_deg(a: float, b: float) -> float:
    """Smallest angle between two axial directions, in degrees (0 to 90)."""
    d = abs(math.degrees(a - b)) % 180.0
    return min(d, 180.0 - d)


# --------------------------------------------------------------------------- #
# top level
# --------------------------------------------------------------------------- #
def estimate_tilt(
    plate_polygon,
    pores: Sequence[PoreMeasurement],
    *,
    plate_thickness_um: float = 0.0,
    max_angle_disagreement_deg: float = MAX_ANGLE_DISAGREEMENT_DEG,
    max_bore_offset_ratio: float = MAX_BORE_OFFSET_RATIO,
    min_r_over_null: float = MIN_R_OVER_NULL,
    intrinsic_compression: float = INTRINSIC_PORE_COMPRESSION,
) -> TiltEstimate:
    """Estimate the plate's tilt from pore shapes, checked against its outline.

    Returns an estimate with ``ok=False`` whenever the tilt cannot be trusted,
    which includes the common case of a plate that simply is not tilted.

    ``intrinsic_compression`` is the common-direction elongation the pores of a
    *flat* plate already show (see :data:`INTRINSIC_PORE_COMPRESSION`); the fit
    cannot tell it from tilt, so it is divided out before the angle is read.
    Pass 1.0 to treat every fitted compression as tilt.
    """
    notes: list[str] = []
    shapes = pore_shapes(pores)
    n = len(shapes)
    if n < MIN_PORES:
        return TiltEstimate(ok=False, n_pores=n, notes=[
            f"Only {n} pores have a usable outline; at least {MIN_PORES} are needed "
            "for the orientation statistics to mean anything."])

    thetas = np.array([s[2] for s in shapes])
    r_obs = axial_resultant(thetas)
    # What uniformly distributed directions would give at this sample size.
    r_null = math.sqrt(math.pi) / (2.0 * math.sqrt(n))
    signal = r_obs / r_null if r_null > 0 else 0.0

    if signal < min_r_over_null:
        return TiltEstimate(
            ok=False, n_pores=n, orientation_signal=signal, notes=[
                "Pore orientations are indistinguishable from random, so there is no "
                "foreshortening to measure. The plate is square to the viewer, or too "
                "close to it to tell."])

    c_fit, phi_pore, residual = fit_compression(shapes)
    # Zero the estimator on a flat plate of this material: whatever common
    # elongation its pores carry is not foreshortening.
    c_intr = max(1e-6, min(1.0, float(intrinsic_compression or 1.0)))
    c_pore = min(1.0, c_fit / c_intr)
    out = outline_compression(plate_polygon)
    if out is None:
        return TiltEstimate(ok=False, n_pores=n, orientation_signal=signal, notes=[
            "The plate outline could not be fitted, so the pore estimate has nothing "
            "to be checked against."])
    c_out, phi_out = out

    delta = _axis_delta_deg(phi_pore, phi_out)
    est = TiltEstimate(
        ok=False, cos_theta=c_pore,
        theta_deg=math.degrees(math.acos(max(-1.0, min(1.0, c_pore)))),
        axis_deg=math.degrees(phi_pore) % 180.0,
        pore_ratio=c_fit, outline_ratio=c_out,
        angle_disagreement_deg=delta, orientation_signal=signal, n_pores=n,
        notes=notes)

    # Direction only, and only when the outline is elliptical enough to have a
    # meaningful one. The tolerance widens as the outline approaches round,
    # because the major axis of a near-circle is noise.
    anisotropy = max(1e-6, 1.0 - c_out)
    tol = min(90.0, max_angle_disagreement_deg * 0.3 / anisotropy)
    if c_out >= OUTLINE_ROUND_LIMIT:
        notes.append(
            f"WARNING: the plate outline is nearly round (ratio {c_out:.2f}), so it "
            "has no usable direction to check the pore estimate against. The angle "
            "rests on the pores alone, and pores that are intrinsically aligned "
            "would look the same. Compare the drawn axes against the image.")
    elif delta > tol:
        notes.append(
            f"WARNING: the pores say the plate is foreshortened along "
            f"{math.degrees(phi_pore) % 180:.0f} degrees but its outline is "
            f"compressed along {math.degrees(phi_out) % 180:.0f}, a difference of "
            f"{delta:.0f}. Tilt compresses both the same way, so the pores may be "
            "intrinsically aligned rather than foreshortened and this angle may be "
            "spurious. Compare the drawn axes against the image.")

    if c_intr < 1.0:
        notes.append(
            f"Fitted pore compression {c_fit:.2f}; a flat plate of this material "
            f"already shows {c_intr:.2f} (intrinsic pore elongation), so the tilt is "
            f"read from the ratio, cos(theta) = {c_pore:.2f}.")
    if c_pore > MIN_CORRECTABLE_COS:
        notes.append("The plate is square to the viewer; no correction needed.")
        return est

    # Bore occlusion: past a modest angle the visible aperture is the overlap of
    # the near and far rims, so the measured pore areas are already too small and
    # dividing by cos(theta) would not be enough.
    if plate_thickness_um > 0:
        areas = [p.area_um2 for p in pores if p.area_um2 > 0]
        if areas:
            d_med = 2.0 * math.sqrt(float(np.median(areas)) / math.pi)
            tan_theta = math.tan(math.acos(max(1e-6, min(1.0, c_pore))))
            est.bore_offset_ratio = (plate_thickness_um * tan_theta) / d_med
            if est.bore_offset_ratio > max_bore_offset_ratio:
                est.severe_bore_occlusion = True
                notes.append(
                    f"WARNING: at {est.theta_deg:.0f} degrees the plate thickness "
                    f"offsets the near and far rims of each pore by "
                    f"{est.bore_offset_ratio:.2f} of a pore diameter. If the pore "
                    "channels run perpendicular to the plate face, the visible opening "
                    "is already smaller than the true aperture and dividing by "
                    "cos(theta) under-corrects, so the corrected k is a lower bound. "
                    "If the channels instead run along the tube axis there is no "
                    "occlusion and the correction is sound. Which holds is an open "
                    "question for this material.")

    if residual > 0.5 * r_obs:
        notes.append(
            "Removing the fitted compression only partly flattened the orientation "
            "distribution, so the pores may be intrinsically aligned as well.")
    est.ok = True
    notes.append(
        f"Areas multiplied by {est.area_factor:.3f} to undo {est.theta_deg:.0f} "
        "degrees of foreshortening.")
    return est
