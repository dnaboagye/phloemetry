"""Build and reason about pixel <-> micrometre calibration.

Calibration math (see ``docs/ALGORITHMS.md`` for the full write-up):

    um_per_px = stated_length_um / scalebar_length_px

For a scale bar drawn between endpoints p1, p2:

    scalebar_length_px = || p2 - p1 ||_2

The dominant, quantifiable error is endpoint placement. If each endpoint is
placed to within ``endpoint_sigma_px`` (≈1 px for a crisp bar), the length has
absolute uncertainty ``sqrt(2) * endpoint_sigma_px`` and the *relative*
uncertainty on µm/px is that divided by the bar length in px. This propagates
directly into every reported length (same relative error) and doubles for area
(area ∝ length², so rel. area error ≈ 2 × rel. length error).
"""

from __future__ import annotations

from . import units
from .schema import Calibration, CalibrationSource, ScaleBar, Point


def calibration_from_scalebar(
    p1: Point,
    p2: Point,
    length_value: float,
    length_unit: str,
    *,
    endpoint_sigma_px: float = 1.0,
) -> Calibration:
    """Create an isotropic calibration from a drawn scale bar.

    Parameters
    ----------
    p1, p2 : the two endpoints of the bar, in pixel coordinates.
    length_value, length_unit : the bar's stated length, e.g. ``10, "um"``.
    endpoint_sigma_px : 1-sigma placement uncertainty per endpoint (px).
    """
    bar = ScaleBar(p1=p1, p2=p2, length_value=length_value, length_unit=length_unit)
    length_px = bar.length_px
    if length_px <= 0:
        raise ValueError("Scale bar endpoints coincide; length is zero.")
    length_um = units.to_micron(length_value, length_unit)
    um_per_px = length_um / length_px

    rel_unc = (2.0 ** 0.5 * endpoint_sigma_px) / length_px  # relative uncertainty

    return Calibration(
        um_per_px_x=um_per_px,
        um_per_px_y=um_per_px,
        source=CalibrationSource.MANUAL_SCALEBAR,
        scalebar=bar,
        rel_uncertainty=rel_unc,
        notes=(f"{length_value} {length_unit} over {length_px:.1f}px "
               f"= {um_per_px:.5g} µm/px (±{rel_unc*100:.1f}%)."),
    )


def calibration_from_um_per_px(um_per_px: float, *, um_per_px_y: float | None = None) -> Calibration:
    """Create a calibration from a directly entered pixel size."""
    if um_per_px <= 0:
        raise ValueError("µm/px must be positive.")
    return Calibration(
        um_per_px_x=um_per_px,
        um_per_px_y=um_per_px_y or um_per_px,
        source=CalibrationSource.MANUAL_ENTRY,
        notes=f"Manually entered {um_per_px:.5g} µm/px.",
    )


def area_uncertainty_fraction(cal: Calibration) -> float:
    """Relative 1-sigma uncertainty on any reported area, from calibration alone.

    Area scales as length², so its relative error is ~2× the length relative error.
    """
    return 2.0 * cal.rel_uncertainty


def length_uncertainty_fraction(cal: Calibration) -> float:
    """Relative 1-sigma uncertainty on any reported length, from calibration alone."""
    return cal.rel_uncertainty
