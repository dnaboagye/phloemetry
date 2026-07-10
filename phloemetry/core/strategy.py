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
    """Threshold + morphology + watershed pipeline. Works with zero training data."""

    name = DetectionStrategyName.CLASSICAL

    def detect(self, gray_roi: np.ndarray, cal: Calibration, params: AnalysisParams) -> DetectionOutput:
        pre = preprocessing.preprocess(gray_roi, params.preprocessing, cal)
        seg = segmentation.segment_tissue(pre, cal, params.segmentation)
        tube_masks = segmentation.find_components(
            seg.filled, cal, params.segmentation.min_tube_area_um2)

        plate_dets: list[PlateDetection] = []
        for tube in tube_masks:
            # En-face default: the plate region equals the filled tube region.
            plate_mask = tube
            pore_mask = seg.pores_raw & tube
            pore_labels = pore_ops.extract_pore_labels(pore_mask, cal, params.pores)
            plate_dets.append(PlateDetection(plate_mask=plate_mask,
                                             tube_mask=tube,
                                             pore_labels=pore_labels))

        return DetectionOutput(plates=plate_dets, tubes=tube_masks,
                               tissue=seg.tissue, preprocessed=pre)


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
