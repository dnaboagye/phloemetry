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


def test_pipeline_reports_k_with_and_without_the_entrance_term_and_keeps_pores_in_plate():
    """Both k figures are filled; a pore centred outside the plate is excluded."""
    import numpy as np
    from phloemetry.core import pipeline
    from phloemetry.core.imageio import LoadedImage
    from phloemetry.core.schema import (AnalysisParams, Calibration, CalibrationSource,
                                        ConductivityParams)
    from phloemetry.core.strategy import DetectionOutput, PlateDetection
    shape = (200, 200)
    yy, xx = np.mgrid[0:200, 0:200]
    tube = (xx - 100) ** 2 + (yy - 100) ** 2 <= 90 ** 2
    plate = (xx - 100) ** 2 + (yy - 100) ** 2 <= 40 ** 2
    labels = np.zeros(shape, np.int32)
    labels[(xx - 90) ** 2 + (yy - 100) ** 2 <= 6 ** 2] = 1        # inside the plate
    labels[(xx - 110) ** 2 + (yy - 100) ** 2 <= 6 ** 2] = 2       # inside the plate
    labels[(xx - 170) ** 2 + (yy - 100) ** 2 <= 6 ** 2] = 3       # in the tube, off the plate

    class Fixed:
        def detect(self, gray, cal, params, progress=None):
            return DetectionOutput(plates=[PlateDetection(plate_mask=plate, tube_mask=tube,
                                                          pore_labels=labels)],
                                   tubes=[tube], preprocessed=gray)
    orig = pipeline.get_strategy
    pipeline.get_strategy = lambda params: Fixed()
    try:
        img = np.full(shape, 128, np.uint8)
        loaded = LoadedImage(path="synthetic.png", gray=img, sha1="0" * 40)
        cal = Calibration(um_per_px_x=0.05, um_per_px_y=0.05, source=CalibrationSource.MANUAL_ENTRY)
        params = AnalysisParams(conductivity=ConductivityParams(
            enabled=True, sieve_element_length_um=200.0, plate_thickness_um=0.19))
        params.pores.min_area_um2 = 0.0
        params.pores.exclude_edge = False
        res = pipeline.analyze_array(loaded, cal, params)
    finally:
        pipeline.get_strategy = orig
    pl = res.plates[0]
    assert pl.conductivity_k_um2 is not None and pl.conductivity_k_plain_um2 is not None
    assert pl.conductivity_k_um2 < pl.conductivity_k_plain_um2      # the entrance term lowers k
    outside = [p for p in res.pores if p.exclude_reason == "outside plate"]
    assert len(outside) == 1 and outside[0].excluded
    assert sum(1 for p in res.pores if not p.excluded) == 2
