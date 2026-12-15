"""Region-driven detection helpers used when the user draws a tube/plate by hand.

The most reliable workflow (and the one the user follows) is: draw the sieve-tube
outline, then let the app find the pores *inside* it. Detecting pores within a
known plate region is far more robust than guessing which cell is the tube, so
these helpers power the "draw tube → pores fill in" interaction and the manual
re-detection after any outline edit.

Coordinates are image pixels in the analysis ROI (databar excluded), matching the
rest of the schema.
"""

from __future__ import annotations

import numpy as np

from . import measure as measure_ops
from . import pores as pore_ops
from . import preprocessing, segmentation, stats as stats_ops
from .schema import (
    AnalysisParams,
    Calibration,
    DetectionStrategyName,
    MeasurementSource,
    PlateMeasurement,
    PoreMeasurement,
)


def detect_pores_in_region(
    gray_roi: np.ndarray,
    region_polygon,
    cal: Calibration,
    params: AnalysisParams,
    *,
    start_pore_id: int = 1,
    plate_id: int = 1,
    find_plate: bool = True,
) -> tuple[list[PoreMeasurement], list[tuple[float, float]]]:
    """Detect and measure pores inside ``region_polygon``.

    Returns ``(pores, plate_polygon)``. With ``find_plate`` (the region is a
    sieve tube) the plate is found as the analysis would find it inside that
    tube: the model's own plate outline when its profile has one (``"plate":
    "refined"``), else the convex hull of the detected pores clipped to the
    region, with a cut end moved out to its real edge where the model's profile
    asks for that; pores that lie outside a model plate are kept but excluded,
    as in the analysis. Without it (the region is a plate the user drew) the hull is
    returned and every pore found belongs to the region.
    """
    h, w = gray_roi.shape
    region_mask = measure_ops.polygon_to_mask(region_polygon, (h, w))
    if not region_mask.any():
        return [], list(region_polygon)

    # The same detector as the analysis, run the same way (training-scale
    # resampling, the model's own merge rule), so a tube or plate redraw
    # selects pores exactly as the initial run would inside that region.
    model_plate = None
    strat = None
    if params.strategy == DetectionStrategyName.MODEL and params.model_name:
        from .strategy import ModelStrategy, get_strategy
        strat = get_strategy(params)
        assert isinstance(strat, ModelStrategy)
        prob = strat.pore_probability(gray_roi, cal)
        labels, used = pore_ops.pores_and_params_from_probability(
            prob, region_mask, cal, strat.pore_params(params))
        if find_plate and strat.profile.get("plate") == "refined":
            model_plate = strat.refined_plate(gray_roi, prob, region_mask, labels > 0, cal)
    else:
        pore_gray = preprocessing.pore_contrast_image(
            gray_roi,
            params.preprocessing.denoise_strength if params.preprocessing.denoise else 0.0)
        labels, used = pore_ops.segment_pores_and_params_in_region(
            pore_gray, gray_roi, region_mask, cal, params.pores)

    pores: list[PoreMeasurement] = []
    pid = start_pore_id
    for _lab, rm in measure_ops.measure_labels(labels, cal):
        excluded, reason = _filter(rm, params, used)
        if excluded and reason == "below min area":
            continue
        if not excluded and model_plate is not None:
            cx, cy = rm.centroid_px
            yi, xi = int(round(cy)), int(round(cx))
            if not (0 <= yi < h and 0 <= xi < w and model_plate[yi, xi]):
                excluded, reason = True, "outside plate"
        pores.append(PoreMeasurement(
            id=pid, area_um2=rm.area_um2, area_px=rm.area_px,
            perimeter_um=rm.perimeter_um,
            equivalent_diameter_um=rm.equivalent_diameter_um,
            centroid_px=rm.centroid_px, eccentricity=rm.eccentricity,
            solidity=rm.solidity, edge_touching=rm.edge_touching,
            excluded=excluded, exclude_reason=reason,
            source=MeasurementSource.AUTO, polygon=rm.polygon, plate_id=plate_id))
        pid += 1

    pore_pixels = labels > 0
    if model_plate is not None:
        hull = model_plate
    elif find_plate and strat is not None:
        # As the analysis draws it, a cut end following its real edge included.
        hull = strat.hull_plate(gray_roi, region_mask, pore_pixels, cal, params)
    else:
        hull = segmentation.convex_hull_mask(pore_pixels) & region_mask
    plate_meas = measure_ops.measure_mask(hull, cal) if hull.any() else None
    plate_polygon = plate_meas.polygon if plate_meas else list(region_polygon)
    return pores, plate_polygon


def plate_is_hull(params: AnalysisParams) -> bool:
    """Whether :func:`detect_pores_in_region` returns the hull of the pores as the plate.

    False only for a model whose profile outlines the plate itself.
    """
    if params.strategy == DetectionStrategyName.MODEL and params.model_name:
        from .strategy import get_strategy
        return get_strategy(params).profile.get("plate") != "refined"
    return True


def _filter(m: measure_ops.RegionMeasurement, params: AnalysisParams,
            pore_params=None) -> tuple[bool, str]:
    # ``pore_params``: the limits the detection ran with, when they were set
    # from the region (pores.auto_area).
    p = pore_params or params.pores
    lo_um2, hi_um2 = p.area_bounds_um2()
    if p.exclude_edge and m.edge_touching:
        return True, "edge-touching (partial)"
    if m.area_um2 < lo_um2:
        return True, "below min area"
    if m.area_um2 > hi_um2:
        return True, "above max area"
    if m.solidity < p.min_solidity:
        return True, "below min solidity"
    return False, ""


def rebuild_plate_stats(plate: PlateMeasurement, pores: list[PoreMeasurement]) -> None:
    """Recompute a plate's pore-id list and statistics from the given pores."""
    mine = [p for p in pores if p.plate_id == plate.id]
    plate.pore_ids = [p.id for p in mine]
    plate.stats = stats_ops.compute_pore_stats(mine)
