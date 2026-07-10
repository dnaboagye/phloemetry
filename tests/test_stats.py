import numpy as np
import pytest

from phloemetry.core.schema import PoreMeasurement
from phloemetry.core.stats import compute_pore_stats


def _pore(pid, area, excluded=False):
    return PoreMeasurement(
        id=pid, area_um2=area, area_px=area, perimeter_um=1.0,
        equivalent_diameter_um=1.0, centroid_px=(0, 0), excluded=excluded)


def test_stats_values():
    pores = [_pore(1, 1.0), _pore(2, 2.0), _pore(3, 3.0)]
    s = compute_pore_stats(pores)
    assert s.count == 3
    assert s.mean_area_um2 == pytest.approx(2.0)
    assert s.median_area_um2 == pytest.approx(2.0)
    assert s.min_area_um2 == 1.0 and s.max_area_um2 == 3.0
    assert s.total_pore_area_um2 == pytest.approx(6.0)
    assert s.sd_area_um2 == pytest.approx(np.std([1, 2, 3], ddof=1))


def test_excluded_pores_ignored():
    pores = [_pore(1, 1.0), _pore(2, 2.0), _pore(3, 99.0, excluded=True)]
    s = compute_pore_stats(pores)
    assert s.count == 2
    assert s.excluded_count == 1
    assert s.max_area_um2 == 2.0


def test_empty():
    s = compute_pore_stats([])
    assert s.count == 0 and s.total_pore_area_um2 == 0.0


def test_single_pore_sd_zero():
    s = compute_pore_stats([_pore(1, 5.0)])
    assert s.sd_area_um2 == 0.0
