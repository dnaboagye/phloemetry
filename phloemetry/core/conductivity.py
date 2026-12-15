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

Pore entrance resistance (Sampson term), optional
-------------------------------------------------
The averaged form (their equation 1, from Thompson & Holbrook) carries a pore
entrance/exit term, :math:`(8 l_p + 3 \\pi r_p)`, that the per-pore form (their
equation 2) does not — as printed, equation 2 uses plain Poiseuille flow through
each pore, :math:`r_p^4 / 8 l_p`. That omitted entrance resistance is part of why
Mullendore et al. found k "significantly higher when calculated in the latter
way."

``entrance_correction=True`` puts the term back, replacing each pore's
:math:`r_p^4 / (8 l_p)` with :math:`r_p^4 / (8 l_p + 3 \\pi r_p)`. This matches
the resistance used by Knoblauch et al. (2016), *eLife* 5:e15341, appendix
equation A3, where the resistance of pore *i* is

.. math::

    R_{p,i} = \\frac{8 \\eta l_p}{\\pi r_p^4} + \\frac{3 \\eta}{r_p^3}

Which to use is a reporting decision, not a correctness one, so it is a
parameter rather than a fixed choice. Checked against the geometry published in
the source data of Knoblauch et al. (2016) for *Ipomoea nil*: the uncorrected
form returns about 1.3x that paper's reported conductivity, the corrected form
about 0.84x. Numbers computed one way are not comparable with numbers computed
the other, so the setting is recorded in the analysis parameters and carried
into every export.
"""

from __future__ import annotations

import math
from typing import Iterable, Optional, Sequence


def pore_conductance_weights(
    pore_areas_um2: Iterable[float],
    plate_thickness_um: float,
    *,
    entrance_correction: bool = False,
) -> list[float]:
    """Per-pore conductance weights, in the same units the plate term sums.

    Each weight is a pore's contribution to the plate term of ``k``:

    * plain Poiseuille              ``rp**4 / (8 lp)``
    * with the Sampson entrance term ``rp**4 / (8 lp + 3 pi rp)``

    Summing these gives the plate term; normalising them gives each pore's share
    of the plate's conductance, which is what the contribution display draws.
    Non-positive areas yield a weight of 0 so they never affect either.

    ``rp**4 = (a/pi)**2``, so the uncorrected form needs no square root. The
    corrected form does, because ``rp`` appears at first order in the denominator.
    """
    lp = float(plate_thickness_um or 0.0)
    if lp <= 0.0:
        return [0.0 for _ in pore_areas_um2]
    out: list[float] = []
    for a in pore_areas_um2:
        a = float(a or 0.0)
        if a <= 0.0:
            out.append(0.0)
            continue
        r2 = a / math.pi
        r4 = r2 * r2
        if entrance_correction:
            out.append(r4 / (8.0 * lp + 3.0 * math.pi * math.sqrt(r2)))
        else:
            out.append(r4 / (8.0 * lp))
    return out


def pore_contribution_fractions(
    pore_areas_um2: Iterable[float],
    plate_thickness_um: float = 1.0,
    *,
    entrance_correction: bool = False,
) -> list[float]:
    """Each pore's fraction of the plate's total conductance, summing to 1.

    Returns an empty list for no pores, and all-zero if no pore conducts.

    Without the entrance correction ``lp`` cancels in the ratio, so the result is
    simply ``a**2 / sum(a**2)`` and ``plate_thickness_um`` is irrelevant. With the
    correction it does not cancel, because ``lp`` and ``rp`` are added rather than
    multiplied, so a real ``lp`` must be supplied for the shares to be right.
    """
    w = pore_conductance_weights(
        pore_areas_um2, plate_thickness_um, entrance_correction=entrance_correction)
    total = sum(w)
    if total <= 0.0:
        return [0.0 for _ in w]
    return [x / total for x in w]


def contribution_bands(
    fractions: Sequence[float],
    top_pct: float = 15.0,
    mid_pct: float = 60.0,
) -> tuple[list[int], list[float]]:
    """Band pores by *count* percentile of contribution: top / middle / bottom.

    Pores are ranked by contribution, then split by how many pores fall in each
    band, not by how much conductance each band carries. The defaults put the
    top 15% of pores in band 1, the next 60% in band 2, and the remaining 25% in
    band 3. Because the split is by count, the conductance each band carries
    varies per plate, and that variation is the point of the display.

    Returns ``(bands, band_shares)`` where ``bands[i]`` is 1, 2 or 3 for the pore
    at index ``i`` of ``fractions`` (input order, not ranked order), and
    ``band_shares`` is the summed contribution of each band.
    """
    n = len(fractions)
    if n == 0:
        return [], [0.0, 0.0, 0.0]
    top_pct = max(0.0, min(100.0, float(top_pct)))
    mid_pct = max(0.0, min(100.0 - top_pct, float(mid_pct)))
    # Rank descending; ties broken by index so the assignment is deterministic.
    order = sorted(range(n), key=lambda i: (-fractions[i], i))
    n_top = min(n, max(1, round(n * top_pct / 100.0))) if top_pct > 0 else 0
    n_mid = min(n - n_top, max(0, round(n * mid_pct / 100.0)))
    bands = [3] * n
    shares = [0.0, 0.0, 0.0]
    for rank, i in enumerate(order):
        b = 1 if rank < n_top else (2 if rank < n_top + n_mid else 3)
        bands[i] = b
        shares[b - 1] += fractions[i]
    return bands, shares


def sieve_tube_specific_conductivity(
    pore_areas_um2: Iterable[float],
    reference_area_um2: float,
    element_length_um: float,
    plate_thickness_um: float,
    *,
    entrance_correction: bool = False,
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
    entrance_correction:
        Add the Sampson pore entrance/exit resistance, so each pore contributes
        ``rp**4 / (8 lp + 3 pi rp)`` instead of ``rp**4 / (8 lp)``. Off by default,
        which reproduces Mullendore et al.'s equation 2 exactly. On, it matches
        Knoblauch et al. (2016) eq. A3 and returns a lower k.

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

    plate_term = sum(pore_conductance_weights(
        pore_areas_um2, lp, entrance_correction=entrance_correction))
    return conductivity_from_plate_term(plate_term, a_s, l)


def conductivity_from_plate_term(
    plate_term: float,
    reference_area_um2: float,
    element_length_um: float,
) -> Optional[float]:
    """Combine an already-summed plate term with the lumen term to give k.

    Split out from :func:`sieve_tube_specific_conductivity` so a plate term that
    was *estimated* rather than summed over measured pores — as partial-plate
    reconstruction produces — goes through exactly the same final arithmetic.

    ``plate_term`` is the sum of :func:`pore_conductance_weights`. Returns 0.0 for
    a plate with no open path, and None when the geometry cannot support a
    calculation.
    """
    l = float(element_length_um or 0.0)
    a_s = float(reference_area_um2 or 0.0)
    if l <= 0.0 or a_s <= 0.0:
        return None
    if plate_term <= 0.0:
        return 0.0                      # a plate with no open pores conducts nothing

    # r^2 = a/pi and r^4 = (a/pi)^2, so the square roots cancel out.
    r2 = a_s / math.pi
    lumen_term = (r2 * r2) / (8.0 * l)
    if lumen_term <= 0.0:
        return None
    return (1.0 / (1.0 / plate_term + 1.0 / lumen_term)) * (l / r2)
