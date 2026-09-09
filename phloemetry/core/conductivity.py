"""Sieve tube–specific conductivity (k) after Mullendore et al. (2010).

Reference
---------
Mullendore, D.L., Windt, C.W., Van As, H. & Knoblauch, M. (2010).
"Sieve tube geometry in relation to phloem flow." *The Plant Cell* 22:579–593.
https://doi.org/10.1105/tpc.109.070094

That paper gives two forms of the Thompson & Holbrook (2003b) conductivity. The
first assumes ``Np`` identical pores of average radius. The second — used here —
sums over **every individual pore**, because "the number and size of pores in
sieve plates within the same bundle or even in adjacent sieve elements may vary
substantially." Mullendore et al. report that the per-pore form gives
significantly higher k than the averaged form (their Table 1), and it is the one
Phloemetry can evaluate exactly, since it measures every pore separately:

.. math::

    k = \\left[
          \\left( \\sum_{p=1}^{n} \\frac{r_p^4}{8 l_p} \\right)^{-1}
          + \\left( \\frac{r^4}{8 l} \\right)^{-1}
        \\right]^{-1} \\frac{l}{r^2}

The first term is the sieve plate (its pores combining), the second the sieve
element lumen; the reciprocal-of-reciprocals combines them. ``k`` has units of
µm², matching the paper.

Radii from areas
----------------
Pores and plates are not circular, so Mullendore et al. convert measured areas to
equivalent radii with :math:`r = \\sqrt{a/\\pi}` — "a kind of mathematical rounding
to receive an accurate average radius" — taking the pore radius from pore area
(``ap``) and **the sieve element radius r from the sieve plate area (as)**. We
follow that convention exactly, and evaluate the fourth powers as
:math:`r^4 = (a/\\pi)^2` so no square roots are needed.

Two inputs cannot be obtained from a face-on micrograph and must be supplied by
the user (Mullendore et al. took both from longitudinal sections):

* ``l``  — sieve element length (µm)
* ``lp`` — sieve plate thickness (µm)

Caveat, worth knowing when comparing numbers
--------------------------------------------
The averaged form (their equation 1, from Thompson & Holbrook) carries a pore
entrance/exit term, :math:`(8 l_p + 3 \\pi r_p)`, that the per-pore form (their
equation 2, implemented here) does not — as printed, equation 2 uses plain
Poiseuille flow through each pore, :math:`r_p^4 / 8 l_p`. That omitted entrance
resistance is part of why Mullendore et al. found k "significantly higher when
calculated in the latter way." So k from this function is directly comparable to
their per-pore values, but runs higher than a Sampson-corrected calculation.
"""

from __future__ import annotations

import math
from typing import Iterable, Optional


def sieve_tube_specific_conductivity(
    pore_areas_um2: Iterable[float],
    reference_area_um2: float,
    element_length_um: float,
    plate_thickness_um: float,
) -> Optional[float]:
    """Return k in µm², or ``None`` if the inputs cannot support a calculation.

    Parameters
    ----------
    pore_areas_um2:
        Areas of the pores counted for this plate (µm²). Use the *included*
        pores, i.e. the same set the porosity statistics use.
    reference_area_um2:
        Area used for the sieve element radius r (µm²). Per Mullendore et al.
        this is the **sieve plate area**.
    element_length_um:
        Sieve element length l (µm). Must be > 0.
    plate_thickness_um:
        Sieve plate thickness lp (µm). Must be > 0.

    Returns
    -------
    float or None
        ``None`` when l, lp, or the reference area is missing/non-positive.
        ``0.0`` when the plate has no pores at all (no open path, so no
        conductivity) — that is a real result, not a missing one.
    """
    l = float(element_length_um or 0.0)
    lp = float(plate_thickness_um or 0.0)
    a_s = float(reference_area_um2 or 0.0)
    if l <= 0.0 or lp <= 0.0 or a_s <= 0.0:
        return None

    # r^2 = a/pi and r^4 = (a/pi)^2, so the square roots cancel out.
    r2 = a_s / math.pi
    r4 = r2 * r2

    # Plate: pores acting together.
    plate_term = sum((a / math.pi) ** 2 for a in pore_areas_um2 if a and a > 0.0) / (8.0 * lp)
    if plate_term <= 0.0:
        return 0.0                      # a plate with no open pores conducts nothing

    lumen_term = r4 / (8.0 * l)
    if lumen_term <= 0.0:
        return None

    combined = 1.0 / (1.0 / plate_term + 1.0 / lumen_term)
    return combined * (l / r2)
