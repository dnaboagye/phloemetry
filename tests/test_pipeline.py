"""End-to-end pipeline tests against synthetic ground truth."""

import pytest

from phloemetry.core.pipeline import UncalibratedError, analyze_array
from phloemetry.core.schema import AnalysisParams, Calibration, CalibrationSource


def test_detects_single_plate_and_tube(loaded_from_synthetic, synthetic_calibration):
    result = analyze_array(loaded_from_synthetic, synthetic_calibration)
    assert len(result.tubes) == 1
    assert len(result.plates) == 1


def test_pore_count_close_to_truth(loaded_from_synthetic, synthetic_calibration, synthetic):
    result = analyze_array(loaded_from_synthetic, synthetic_calibration)
    detected = result.image_stats.count
    truth = len(synthetic.pores)
    # Classical detection should find most pores; allow a small miss/merge margin.
    assert abs(detected - truth) <= 2


def test_tube_area_close_to_truth(loaded_from_synthetic, synthetic_calibration, synthetic):
    result = analyze_array(loaded_from_synthetic, synthetic_calibration)
    tube = result.tubes[0]
    assert tube.area_um2 == pytest.approx(synthetic.expected_tube_area_um2(), rel=0.10)


def test_plate_within_tube(loaded_from_synthetic, synthetic_calibration):
    # Plate defaults to the convex hull of the pores, so it is positive and no
    # larger than the enclosing tube.
    result = analyze_array(loaded_from_synthetic, synthetic_calibration)
    assert result.plates[0].area_um2 > 0
    assert result.plates[0].area_um2 <= result.tubes[0].area_um2 * 1.05


def test_total_pore_area_reasonable(loaded_from_synthetic, synthetic_calibration, synthetic):
    result = analyze_array(loaded_from_synthetic, synthetic_calibration)
    total = result.image_stats.total_pore_area_um2
    expected = synthetic.expected_total_pore_area_um2()
    assert total == pytest.approx(expected, rel=0.25)


def test_porosity_between_zero_and_one(loaded_from_synthetic, synthetic_calibration):
    result = analyze_array(loaded_from_synthetic, synthetic_calibration)
    assert 0.0 < result.plates[0].porosity < 1.0


def test_databar_excluded_from_roi(loaded_from_synthetic, synthetic_calibration, synthetic):
    result = analyze_array(loaded_from_synthetic, synthetic_calibration)
    _, _, _, roi_h = result.analysis_roi
    assert roi_h == synthetic.gray.shape[0] - synthetic.databar_height


def test_reproducible(loaded_from_synthetic, synthetic_calibration):
    r1 = analyze_array(loaded_from_synthetic, synthetic_calibration)
    r2 = analyze_array(loaded_from_synthetic, synthetic_calibration)
    assert r1.image_stats.count == r2.image_stats.count
    assert r1.plates[0].area_um2 == pytest.approx(r2.plates[0].area_um2)


def test_uncalibrated_raises(loaded_from_synthetic):
    bad = Calibration(um_per_px_x=0.02, um_per_px_y=0.02,
                      source=CalibrationSource.UNCALIBRATED)
    with pytest.raises(UncalibratedError):
        analyze_array(loaded_from_synthetic, bad)


def test_edge_exclusion_toggle(loaded_from_synthetic, synthetic_calibration):
    params = AnalysisParams()
    params.pores.exclude_edge = False
    result = analyze_array(loaded_from_synthetic, synthetic_calibration, params)
    # With exclusion off, no pore should be marked excluded for the edge reason.
    assert all(p.exclude_reason != "edge-touching (partial)" for p in result.pores)
