"""End-to-end analysis: image + calibration + params -> ImageAnalysisResult.

This is the single code path shared by the GUI, the batch CLI, and the tests, so
interactive and batch results are byte-for-byte comparable and every run is
reproducible from the recorded parameters.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

from . import measure as measure_ops
from . import stats as stats_ops
from .imageio import LoadedImage, load_image
from .schema import (
    AnalysisParams,
    Calibration,
    CalibrationSource,
    ImageAnalysisResult,
    MeasurementSource,
    PlateMeasurement,
    PoreMeasurement,
    TubeMeasurement,
)
from .strategy import DetectionOutput, get_strategy


class UncalibratedError(ValueError):
    """Raised when analysis is attempted without a usable pixel size."""


def _filter_pore(m: measure_ops.RegionMeasurement, params: AnalysisParams) -> tuple[bool, str]:
    """Return (excluded, reason) for a measured pore under the current params."""
    p = params.pores
    if p.exclude_edge and m.edge_touching:
        return True, "edge-touching (partial)"
    if m.area_um2 < p.min_area_um2:
        return True, "below min area"
    if p.max_area_um2 is not None and m.area_um2 > p.max_area_um2:
        return True, "above max area"
    if m.solidity < p.min_solidity:
        return True, "below min solidity"
    return False, ""


def analyze_array(
    loaded: LoadedImage,
    calibration: Calibration,
    params: Optional[AnalysisParams] = None,
) -> ImageAnalysisResult:
    """Analyze an already-loaded image. Pure function over its inputs."""
    params = params or AnalysisParams()
    if calibration is None or calibration.source == CalibrationSource.UNCALIBRATED:
        raise UncalibratedError(
            "No calibration provided. Read it from metadata, draw the scale bar, "
            "or enter µm/px before analyzing.")

    gray_roi = loaded.analysis_gray()
    strategy = get_strategy(params)
    det: DetectionOutput = strategy.detect(gray_roi, calibration, params)

    tubes: list[TubeMeasurement] = []
    plates: list[PlateMeasurement] = []
    pores: list[PoreMeasurement] = []
    warnings = list(loaded.warnings)

    next_pore_id = 1
    for idx, plate_det in enumerate(det.plates, start=1):
        tube_id = idx
        plate_id = idx

        # --- Tube measurement (parent cross-section) ---
        tm = measure_ops.measure_mask(plate_det.tube_mask, calibration)
        if tm is not None:
            tubes.append(TubeMeasurement(
                id=tube_id, area_um2=tm.area_um2, perimeter_um=tm.perimeter_um,
                equivalent_diameter_um=tm.equivalent_diameter_um,
                centroid_px=tm.centroid_px, edge_touching=tm.edge_touching,
                source=MeasurementSource.AUTO, polygon=tm.polygon))

        # --- Plate measurement ---
        pm = measure_ops.measure_mask(plate_det.plate_mask, calibration)
        plate_polygon = pm.polygon if pm else []
        plate_area = pm.area_um2 if pm else 0.0
        plate_perim = pm.perimeter_um if pm else 0.0
        plate_centroid = pm.centroid_px if pm else (0.0, 0.0)

        # --- Pores within this plate ---
        plate_pore_ids: list[int] = []
        plate_pores: list[PoreMeasurement] = []
        for _lab, rm in measure_ops.measure_labels(plate_det.pore_labels, calibration):
            excluded, reason = _filter_pore(rm, params)
            # Drop true noise specks entirely; keep edge/other exclusions visible.
            if excluded and reason == "below min area":
                continue
            pore = PoreMeasurement(
                id=next_pore_id, area_um2=rm.area_um2, area_px=rm.area_px,
                perimeter_um=rm.perimeter_um,
                equivalent_diameter_um=rm.equivalent_diameter_um,
                centroid_px=rm.centroid_px, eccentricity=rm.eccentricity,
                solidity=rm.solidity, edge_touching=rm.edge_touching,
                excluded=excluded, exclude_reason=reason,
                source=MeasurementSource.AUTO, polygon=rm.polygon, plate_id=plate_id)
            plate_pores.append(pore)
            plate_pore_ids.append(next_pore_id)
            next_pore_id += 1

        pores.extend(plate_pores)
        pstats = stats_ops.compute_pore_stats(plate_pores)
        plates.append(PlateMeasurement(
            id=plate_id, area_um2=plate_area, perimeter_um=plate_perim,
            centroid_px=plate_centroid, source=MeasurementSource.AUTO,
            polygon=plate_polygon, tube_id=tube_id, pore_ids=plate_pore_ids,
            stats=pstats))

    if not det.plates:
        warnings.append("No sieve tube / plate regions were detected. Try adjusting "
                        "preprocessing or draw regions manually.")

    result = ImageAnalysisResult(
        image_path=loaded.path, image_sha1=loaded.sha1,
        image_width=loaded.width, image_height=loaded.height,
        analysis_roi=loaded.analysis_roi,
        calibration=calibration, params=params,
        tubes=tubes, plates=plates, pores=pores,
        image_stats=stats_ops.compute_pore_stats(pores),
        warnings=warnings,
    )
    return result


def analyze_file(
    path: str | Path,
    calibration: Optional[Calibration] = None,
    params: Optional[AnalysisParams] = None,
    *,
    use_metadata_calibration: bool = True,
) -> ImageAnalysisResult:
    """Load ``path`` and analyze it.

    If ``calibration`` is None and ``use_metadata_calibration`` is True, the
    embedded pixel size (FEI/OME/ImageJ) is used when available. Otherwise raises
    :class:`UncalibratedError`.
    """
    params = params or AnalysisParams()
    loaded = load_image(path, detect_databar=params.segmentation.detect_databar)
    cal = calibration
    if cal is None and use_metadata_calibration:
        cal = loaded.suggested_calibration
    if cal is None:
        raise UncalibratedError(
            f"{Path(path).name}: no calibration supplied and none embedded in the file.")
    return analyze_array(loaded, cal, params)
