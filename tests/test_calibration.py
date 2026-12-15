import pytest

from phloemetry.core.calibration import (
    area_uncertainty_fraction,
    calibration_from_scalebar,
    calibration_from_um_per_px,
    length_uncertainty_fraction,
)
from phloemetry.core.schema import CalibrationSource


def test_scalebar_calibration_basic():
    # 200 px bar stated as 10 µm -> 0.05 µm/px.
    cal = calibration_from_scalebar((0, 0), (200, 0), 10, "um")
    assert cal.um_per_px == pytest.approx(0.05)
    assert cal.px_per_um == pytest.approx(20.0)
    assert cal.area_um2_per_px2 == pytest.approx(0.0025)
    assert cal.source == CalibrationSource.MANUAL_SCALEBAR


def test_scalebar_diagonal_length():
    # 3-4-5 triangle -> 5 px length.
    cal = calibration_from_scalebar((0, 0), (3, 4), 1, "um")
    assert cal.um_per_px == pytest.approx(0.2)


def test_scalebar_nm_units():
    cal = calibration_from_scalebar((0, 0), (100, 0), 500, "nm")
    assert cal.um_per_px == pytest.approx(0.005)


def test_uncertainty_propagation():
    cal = calibration_from_scalebar((0, 0), (200, 0), 10, "um", endpoint_sigma_px=1.0)
    # rel unc = sqrt(2)*1/200
    assert length_uncertainty_fraction(cal) == pytest.approx(2 ** 0.5 / 200)
    assert area_uncertainty_fraction(cal) == pytest.approx(2 * 2 ** 0.5 / 200)


def test_zero_length_bar_raises():
    with pytest.raises(ValueError):
        calibration_from_scalebar((5, 5), (5, 5), 10, "um")


def test_manual_entry():
    cal = calibration_from_um_per_px(0.0193)
    assert cal.um_per_px == pytest.approx(0.0193)
    assert cal.source == CalibrationSource.MANUAL_ENTRY
