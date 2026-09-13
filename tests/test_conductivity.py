"""Sieve tube–specific conductivity k (Mullendore et al. 2010, equation 2)."""

import math

import pytest

from phloemetry.core.conductivity import sieve_tube_specific_conductivity as k_percore
from phloemetry.core.schema import ConductivityParams


def _k_averaged(n_pores, rp, r, l, lp):
    """The paper's equation 1 (averaged pores, with the entrance term)."""
    num = 8 * n_pores * rp**4 * l
    den = 8 * n_pores * rp**4 * (l - lp) + (8 * lp + 3 * math.pi * rp) * r**4
    return (num / den) * (r**2 / 8)


# A Cucurbita-like plate: ~5 µm pores in a ~56 µm plate.
RP, R, L, LP, NP = 2.5, 28.0, 300.0, 1.0, 100
PORE_AREA = math.pi * RP**2
PLATE_AREA = math.pi * R**2


def test_units_are_um2_and_value_is_plausible():
    k = k_percore([PORE_AREA] * NP, PLATE_AREA, L, LP)
    assert k is not None
    assert 1.0 < k < 1e4          # µm², same order as the published estimates


def test_per_pore_exceeds_averaged_form():
    """The paper: k is "significantly higher when calculated in the latter way"."""
    per_pore = k_percore([PORE_AREA] * NP, PLATE_AREA, L, LP)
    averaged = _k_averaged(NP, RP, R, L, LP)
    assert per_pore > averaged


def test_missing_inputs_return_none_not_zero():
    """No l / lp means "not calculated", which must be distinguishable from k=0."""
    assert k_percore([PORE_AREA], PLATE_AREA, 0.0, LP) is None
    assert k_percore([PORE_AREA], PLATE_AREA, L, 0.0) is None
    assert k_percore([PORE_AREA], 0.0, L, LP) is None


def test_plate_without_pores_conducts_nothing():
    assert k_percore([], PLATE_AREA, L, LP) == 0.0


def test_more_and_larger_pores_raise_k():
    base = k_percore([PORE_AREA] * NP, PLATE_AREA, L, LP)
    assert k_percore([PORE_AREA] * (2 * NP), PLATE_AREA, L, LP) > base
    assert k_percore([PORE_AREA * 2] * NP, PLATE_AREA, L, LP) > base


def test_thicker_plate_lowers_k():
    thin = k_percore([PORE_AREA] * NP, PLATE_AREA, L, 1.0)
    thick = k_percore([PORE_AREA] * NP, PLATE_AREA, L, 3.0)
    assert thick < thin


def test_excluded_pores_do_not_contribute():
    """Callers pass only included pores; zero/negative areas are ignored."""
    with_junk = k_percore([PORE_AREA, 0.0, -1.0], PLATE_AREA, L, LP)
    clean = k_percore([PORE_AREA], PLATE_AREA, L, LP)
    assert with_junk == pytest.approx(clean)


def test_params_gate():
    p = ConductivityParams()
    assert not p.is_usable()                       # off by default
    p.enabled = True
    assert not p.is_usable()                       # still needs l and lp
    p.sieve_element_length_um, p.plate_thickness_um = L, LP
    assert p.is_usable()


# --------------------------------------------------------------------------- #
# Sampson pore entrance resistance (optional; Knoblauch et al. 2016 eq. A3)
# --------------------------------------------------------------------------- #
from phloemetry.core.conductivity import (           # noqa: E402
    contribution_bands,
    pore_conductance_weights,
    pore_contribution_fractions,
)


def test_entrance_correction_lowers_k():
    """Adding a resistance in series can only reduce conductivity."""
    plain = k_percore([PORE_AREA] * NP, math.pi * R**2, L, LP)
    corrected = k_percore([PORE_AREA] * NP, math.pi * R**2, L, LP,
                          entrance_correction=True)
    assert corrected < plain


def test_entrance_correction_matters_most_for_thin_plates():
    """3*pi*rp competes with 8*lp, so the term dominates as lp shrinks."""
    def ratio(lp):
        return (k_percore([PORE_AREA] * NP, math.pi * R**2, L, lp,
                          entrance_correction=True)
                / k_percore([PORE_AREA] * NP, math.pi * R**2, L, lp))
    assert ratio(0.2) < ratio(5.0)


def test_entrance_correction_matches_hand_computed_weight():
    w, = pore_conductance_weights([PORE_AREA], LP, entrance_correction=True)
    expected = RP**4 / (8 * LP + 3 * math.pi * RP)
    assert w == pytest.approx(expected, rel=1e-9)


def test_weights_ignore_nonpositive_areas():
    assert pore_conductance_weights([0.0, -1.0, PORE_AREA], LP)[:2] == [0.0, 0.0]


def test_weights_are_zero_without_a_plate_thickness():
    assert pore_conductance_weights([PORE_AREA], 0.0) == [0.0]


# --------------------------------------------------------------------------- #
# Per-pore contribution shares
# --------------------------------------------------------------------------- #
def test_uncorrected_shares_reduce_to_area_squared():
    """lp cancels in the ratio, so the share is a**2 / sum(a**2)."""
    areas = [1.0, 2.0, 3.0]
    got = pore_contribution_fractions(areas, LP)
    denom = sum(a * a for a in areas)
    assert got == pytest.approx([a * a / denom for a in areas], rel=1e-12)


def test_uncorrected_shares_do_not_depend_on_lp():
    areas = [1.0, 2.0, 3.0]
    assert (pore_contribution_fractions(areas, 0.2)
            == pytest.approx(pore_contribution_fractions(areas, 9.0)))


def test_corrected_shares_do_depend_on_lp():
    """With the entrance term lp no longer cancels, so it must be supplied."""
    areas = [1.0, 2.0, 3.0]
    a = pore_contribution_fractions(areas, 0.2, entrance_correction=True)
    b = pore_contribution_fractions(areas, 9.0, entrance_correction=True)
    assert a != pytest.approx(b)


def test_corrected_shares_flatten_the_distribution():
    """The entrance term penalises big pores more, so the largest share falls."""
    areas = [1.0, 2.0, 3.0]
    plain = pore_contribution_fractions(areas, LP)
    corr = pore_contribution_fractions(areas, LP, entrance_correction=True)
    assert corr[-1] < plain[-1]


def test_shares_sum_to_one():
    assert sum(pore_contribution_fractions([0.4, 1.1, 2.7, 5.0], LP)) == pytest.approx(1.0)


def test_shares_are_empty_or_zero_at_the_edges():
    assert pore_contribution_fractions([], LP) == []
    assert pore_contribution_fractions([0.0, 0.0], LP) == [0.0, 0.0]


# --------------------------------------------------------------------------- #
# Count-percentile banding
# --------------------------------------------------------------------------- #
def test_bands_split_by_pore_count_not_by_conductance():
    """20 pores, 15/60/25 -> 3 in the top band regardless of what they carry."""
    fracs = [1.0 / 20] * 20
    bands, shares = contribution_bands(fracs, 15.0, 60.0)
    assert bands.count(1) == 3
    assert bands.count(2) == 12
    assert bands.count(3) == 5
    assert sum(shares) == pytest.approx(1.0)


def test_bands_rank_by_contribution():
    bands, _ = contribution_bands([0.01, 0.5, 0.04, 0.3, 0.15], 20.0, 60.0)
    assert bands[1] == 1                     # the 0.5 pore is the top band
    assert bands[0] == 3                     # the 0.01 pore is the bottom band


def test_band_shares_follow_the_assignment():
    fracs = [0.5, 0.3, 0.15, 0.04, 0.01]
    bands, shares = contribution_bands(fracs, 20.0, 60.0)
    for b in (1, 2, 3):
        expected = sum(f for f, x in zip(fracs, bands) if x == b)
        assert shares[b - 1] == pytest.approx(expected)


def test_bands_handle_no_pores():
    assert contribution_bands([]) == ([], [0.0, 0.0, 0.0])


def test_top_band_always_holds_at_least_one_pore():
    """Rounding must not leave the top band empty on a small plate."""
    bands, _ = contribution_bands([0.6, 0.4], 15.0, 60.0)
    assert bands.count(1) == 1
