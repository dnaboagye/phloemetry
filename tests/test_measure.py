import math

import cv2
import numpy as np
import pytest

from phloemetry.core.calibration import calibration_from_um_per_px
from phloemetry.core.measure import measure_mask, polygon_to_mask


def _disk_mask(radius_px: int, pad: int = 20) -> np.ndarray:
    size = 2 * (radius_px + pad)
    m = np.zeros((size, size), dtype=np.uint8)
    cv2.circle(m, (size // 2, size // 2), radius_px, 1, -1)
    return m.astype(bool)


def test_disk_area_matches_analytic():
    cal = calibration_from_um_per_px(0.1)   # 1 px = 0.1 µm
    r_px = 100
    m = _disk_mask(r_px)
    meas = measure_mask(m, cal)
    expected_um2 = math.pi * (r_px * 0.1) ** 2
    # Pixel-count area is within ~1% of the analytic disk area at this radius.
    assert meas.area_um2 == pytest.approx(expected_um2, rel=0.01)


def test_disk_perimeter_matches_analytic():
    cal = calibration_from_um_per_px(0.1)
    r_px = 100
    meas = measure_mask(_disk_mask(r_px), cal)
    expected_um = 2 * math.pi * (r_px * 0.1)
    # Crofton perimeter of a rasterized disk is within a few percent.
    assert meas.perimeter_um == pytest.approx(expected_um, rel=0.05)


def test_equivalent_diameter():
    cal = calibration_from_um_per_px(0.1)
    r_px = 80
    meas = measure_mask(_disk_mask(r_px), cal)
    assert meas.equivalent_diameter_um == pytest.approx(2 * r_px * 0.1, rel=0.02)


def test_edge_touching_flag():
    cal = calibration_from_um_per_px(0.1)
    m = np.zeros((100, 100), dtype=bool)
    m[0:40, 0:40] = True     # touches top-left border
    meas = measure_mask(m, cal)
    assert meas.edge_touching is True


def test_polygon_roundtrip_area():
    cal = calibration_from_um_per_px(1.0)
    m = _disk_mask(60)
    meas = measure_mask(m, cal)
    remask = polygon_to_mask(meas.polygon, m.shape)
    # Rasterizing the extracted polygon recovers most of the area.
    assert remask.sum() == pytest.approx(m.sum(), rel=0.03)


def test_empty_mask_returns_none():
    cal = calibration_from_um_per_px(1.0)
    assert measure_mask(np.zeros((10, 10), dtype=bool), cal) is None
