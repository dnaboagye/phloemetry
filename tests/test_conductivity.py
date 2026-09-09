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
