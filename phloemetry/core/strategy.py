"""Pluggable detection strategies (classical now; ML in Phase 3).

The pipeline depends only on the :class:`DetectionStrategy` interface, so the
user can choose ``"classical"`` or ``"model"`` per run without any other code
change. Both strategies emit the same intermediate representation — a list of
:class:`PlateDetection` (plate mask, parent tube mask, pore label image) — which
the pipeline turns into calibrated measurements.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from . import pores as pore_ops
from . import preprocessing, segmentation
from .schema import AnalysisParams, Calibration, DetectionStrategyName


@dataclass
class PlateDetection:
    plate_mask: np.ndarray            # bool, the sieve-plate region
    tube_mask: np.ndarray             # bool, the parent sieve-tube cross-section
    pore_labels: np.ndarray           # int32 label image of pores within the plate


@dataclass
class DetectionOutput:
    plates: list[PlateDetection] = field(default_factory=list)
    tubes: list[np.ndarray] = field(default_factory=list)   # distinct tube masks
    tissue: Optional[np.ndarray] = None                     # for overlay/debug
    preprocessed: Optional[np.ndarray] = None


class DetectionStrategy(ABC):
    name: DetectionStrategyName

    @abstractmethod
    def detect(self, gray_roi: np.ndarray, cal: Calibration, params: AnalysisParams) -> DetectionOutput:
        """Detect tubes, plates, and pores in the (databar-free) grayscale ROI."""
        raise NotImplementedError


class ClassicalStrategy(DetectionStrategy):
    """Dark-blob pores + pore-bearing central cell. Works with zero training data.

    1. Detect dark pores everywhere (black-tophat).
    2. Select the single sieve tube as the cell containing those pores.
    3. Keep the pores inside that tube; default the plate to their convex hull.
    """

    name = DetectionStrategyName.CLASSICAL

    def detect(self, gray_roi: np.ndarray, cal: Calibration, params: AnalysisParams) -> DetectionOutput:
        pre = preprocessing.preprocess(gray_roi, params.preprocessing, cal)

        # 1. Detect pores everywhere on a local-contrast (CLAHE) image so even the
        #    low-contrast pores in the darkest plate regions are found. Cell-
        #    geometry tube-finding fails on dense plates (the bright inter-pore mesh
        #    reads as "wall"), so we locate the tube from the pores themselves.
        pore_gray = preprocessing.pore_contrast_image(
            gray_roi, params.preprocessing.denoise_strength if params.preprocessing.denoise else 0.0)
        whole = np.ones(pore_gray.shape, dtype=bool)
        # A rough pore-pixel mask is enough to locate the plate/tube by clustering
        # (accurate per-pore segmentation happens later, inside the tube).
        pore_mask_all = pore_ops.detect_dark_blob_mask(pore_gray, whole, cal, params.pores)

        # 2. The central sieve plate is the largest (centre-biased) pore field,
        #    with thick cell walls as barriers so the field cannot leak into a
        #    neighbouring cell. The sieve tube is the complete convex outline
        #    enclosing that field.
        barrier = segmentation.thick_walls(pre, cal, min_thickness_um=1.0)
        cluster = segmentation.largest_pore_cluster(
            pore_mask_all, cal, bridge_um=1.5, barrier=barrier)
        tube_mask = segmentation.find_tube_cell(pre, cluster, cal, params.segmentation)
        if tube_mask is None or not tube_mask.any():
            return DetectionOutput(plates=[], tubes=[], preprocessed=pre)

        # 3. Segment individual pores inside the tube (seed + intensity watershed,
        #    robust for dense plates); the plate is their convex hull.
        pore_labels = pore_ops.segment_pores_in_region(
            pore_gray, gray_roi, tube_mask, cal, params.pores)
        plate_mask = segmentation.convex_hull_mask(pore_labels > 0) & tube_mask
        if not plate_mask.any():
            plate_mask = tube_mask

        det = PlateDetection(plate_mask=plate_mask, tube_mask=tube_mask, pore_labels=pore_labels)
        return DetectionOutput(plates=[det], tubes=[tube_mask], preprocessed=pre)


class ModelStrategy(DetectionStrategy):
    """Placeholder for the Phase 3 trainable model (U-Net / Cellpose via ONNX).

    Kept in the tree from the start so the strategy toggle and data schema are
    designed for it. Raises a clear error until a model is wired in.
    """

    name = DetectionStrategyName.MODEL

    def __init__(self, model_name: Optional[str] = None):
        self.model_name = model_name

    def detect(self, gray_roi: np.ndarray, cal: Calibration, params: AnalysisParams) -> DetectionOutput:
        raise NotImplementedError(
            "Model-based detection is planned for Phase 3. Train a model from your "
            "accumulated annotations, then select the 'model' strategy. Use "
            "'classical' until then."
        )


def get_strategy(params: AnalysisParams) -> DetectionStrategy:
    if params.strategy == DetectionStrategyName.MODEL:
        return ModelStrategy(params.model_name)
    return ClassicalStrategy()
