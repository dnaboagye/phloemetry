"""Summary statistics over pore measurements.

Statistics are computed only over *included* pores — i.e. excluding edge-touching
and filtered pores — because partial pores would bias area distributions. The
excluded count is reported separately for transparency.

The standard deviation is the **sample** SD (``ddof=1``), the appropriate
estimator when the measured pores are a sample of the plate's pore population.
With fewer than two pores the SD is defined as 0.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np

from .schema import PoreMeasurement, PoreStats


def compute_pore_stats(pores: Iterable[PoreMeasurement]) -> PoreStats:
    pores = list(pores)
    included = [p for p in pores if not p.excluded]
    excluded_count = len(pores) - len(included)

    if not included:
        return PoreStats(count=0, excluded_count=excluded_count)

    areas = np.array([p.area_um2 for p in included], dtype=np.float64)
    return PoreStats(
        count=len(included),
        mean_area_um2=float(np.mean(areas)),
        median_area_um2=float(np.median(areas)),
        sd_area_um2=float(np.std(areas, ddof=1)) if len(areas) > 1 else 0.0,
        min_area_um2=float(np.min(areas)),
        max_area_um2=float(np.max(areas)),
        total_pore_area_um2=float(np.sum(areas)),
        excluded_count=excluded_count,
    )
