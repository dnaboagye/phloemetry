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


# --------------------------------------------------------------------------- #
# Watershed over-split repair
# --------------------------------------------------------------------------- #
def _disc(shape, cx, cy, r):
    import numpy as np
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    return (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r


def test_one_disc_cut_in_two_is_rejoined():
    import numpy as np
    from phloemetry.core.pores import merge_oversplit_labels
    m = _disc((120, 120), 60, 60, 25)
    lab = np.zeros(m.shape, np.int32)
    lab[m & (np.arange(120)[None, :] < 60)] = 1      # left half
    lab[m & (np.arange(120)[None, :] >= 60)] = 2     # right half
    out = merge_oversplit_labels(lab)
    assert out.max() == 1 and (out > 0).sum() == m.sum()


def test_two_touching_discs_stay_separate():
    import numpy as np
    from phloemetry.core.pores import merge_oversplit_labels
    a = _disc((120, 160), 50, 60, 24)
    b = _disc((120, 160), 97, 60, 24)               # touching, a waist between them
    lab = np.zeros(a.shape, np.int32)
    lab[a] = 1
    lab[b & ~a] = 2
    out = merge_oversplit_labels(lab)
    assert out.max() == 2


def test_elongated_pore_split_across_its_width_is_rejoined():
    import numpy as np
    from phloemetry.core.pores import merge_oversplit_labels
    yy, xx = np.mgrid[0:100, 0:160]
    ell = ((xx - 80) / 50.0) ** 2 + ((yy - 50) / 22.0) ** 2 <= 1.0
    lab = np.zeros(ell.shape, np.int32)
    lab[ell & (xx < 80)] = 1
    lab[ell & (xx >= 80)] = 2
    assert merge_oversplit_labels(lab).max() == 1


def test_merge_is_off_when_the_param_says_so():
    import numpy as np
    from phloemetry.core.pores import filter_pores
    from phloemetry.core.schema import Calibration, CalibrationSource, PoreParams
    m = _disc((120, 120), 60, 60, 25)
    lab = np.zeros(m.shape, np.int32)
    lab[m & (np.arange(120)[None, :] < 60)] = 1
    lab[m & (np.arange(120)[None, :] >= 60)] = 2
    cal = Calibration(um_per_px_x=0.05, um_per_px_y=0.05, source=CalibrationSource.MANUAL_ENTRY)
    on = filter_pores(lab, None, cal, PoreParams(min_solidity=0.0), apply_depth=False)
    off = filter_pores(lab, None, cal, PoreParams(min_solidity=0.0, merge_oversplit=False), apply_depth=False)
    assert on.max() == 1 and off.max() == 2


def test_model_evidence_vetoes_a_merge_across_a_wall():
    """Two touching halves with a probability dip between them are two pores."""
    import numpy as np
    from phloemetry.core.pores import merge_oversplit_labels
    m = _disc((120, 120), 60, 60, 25)
    lab = np.zeros(m.shape, np.int32)
    xs = np.arange(120)[None, :]
    lab[m & (xs < 60)] = 1
    lab[m & (xs >= 60)] = 2
    ev = np.full(m.shape, 0.95, np.float32)
    assert merge_oversplit_labels(lab, evidence=ev).max() == 1          # confident pore across the cut
    ev[:, 58:63] = 0.2                                                   # a wall along the cut
    assert merge_oversplit_labels(lab, evidence=ev).max() == 2
