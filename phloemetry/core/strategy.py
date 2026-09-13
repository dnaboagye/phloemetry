"""Pluggable detection strategies (classical now; ML in Phase 3).

The pipeline depends only on the :class:`DetectionStrategy` interface, so the
user can choose ``"classical"`` or ``"model"`` per run without any other code
change. Both strategies emit the same intermediate representation — a list of
:class:`PlateDetection` (plate mask, parent tube mask, pore label image) — which
the pipeline turns into calibrated measurements.
"""

from __future__ import annotations

import json
from pathlib import Path

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Callable, Optional

import cv2
import numpy as np

#: Optional progress sink: ``progress(percent_0_to_100, phase_label)``.
ProgressFn = Callable[[int, str], None]


def _noop(_pct: int, _label: str) -> None:
    pass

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
    def detect(self, gray_roi: np.ndarray, cal: Calibration, params: AnalysisParams,
               progress: Optional[ProgressFn] = None) -> DetectionOutput:
        """Detect tubes, plates, and pores in the (databar-free) grayscale ROI.

        ``progress`` (optional) is called with ``(percent, phase_label)`` at
        detection milestones so a GUI can show a live progress bar.
        """
        raise NotImplementedError


class ClassicalStrategy(DetectionStrategy):
    """Dark-blob pores + pore-bearing central cell. Works with zero training data.

    1. Detect dark pores everywhere (black-tophat).
    2. Select the single sieve tube as the cell containing those pores.
    3. Keep the pores inside that tube; default the plate to their convex hull.
    """

    name = DetectionStrategyName.CLASSICAL

    def detect(self, gray_roi: np.ndarray, cal: Calibration, params: AnalysisParams,
               progress: Optional[ProgressFn] = None) -> DetectionOutput:
        report = progress or _noop
        report(8, "Preprocessing")
        pre = preprocessing.preprocess(gray_roi, params.preprocessing, cal)

        # 1. Detect pores everywhere on a local-contrast (CLAHE) image so even the
        #    low-contrast pores in the darkest plate regions are found. Cell-
        #    geometry tube-finding fails on dense plates (the bright inter-pore mesh
        #    reads as "wall"), so we locate the tube from the pores themselves.
        report(20, "Detecting pores")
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
        report(45, "Finding sieve tube")
        barrier = segmentation.thick_walls(pre, cal, min_thickness_um=1.0)
        cluster = segmentation.largest_pore_cluster(
            pore_mask_all, cal, bridge_um=1.5, barrier=barrier)
        tube_mask = segmentation.find_tube_cell(pre, cluster, cal, params.segmentation)
        if tube_mask is None or not tube_mask.any():
            return DetectionOutput(plates=[], tubes=[], preprocessed=pre)

        # 3. Segment individual pores inside the tube (seed + intensity watershed,
        #    robust for dense plates); the plate is their convex hull.
        report(70, "Segmenting pores")
        pore_labels = pore_ops.segment_pores_in_region(
            pore_gray, gray_roi, tube_mask, cal, params.pores)
        plate_mask = segmentation.convex_hull_mask(pore_labels > 0) & tube_mask
        if not plate_mask.any():
            plate_mask = tube_mask

        det = PlateDetection(plate_mask=plate_mask, tube_mask=tube_mask, pore_labels=pore_labels)
        return DetectionOutput(plates=[det], tubes=[tube_mask], preprocessed=pre)


class ModelStrategy(DetectionStrategy):
    """Trained-model detection (Phase 3).

    A predictor produces per-pixel probability maps. For the multi-region model
    (``[pore, plate, tube]``, Desmond_unet_v2) the **tube and plate are taken
    directly from the model**, so the tube geometry is learned rather than
    borrowed from the classical clustering. For a pore-only model (Desmond_unet_v1
    or an injected 1-channel predictor) the tube/plate fall back to the classical
    pore-clustering, exactly as before — so both model versions keep working.

    ``model_name`` is the path to a trained ``.onnx`` model. A predictor may also
    be injected directly (used by tests and custom detectors).
    """

    name = DetectionStrategyName.MODEL

    #: Resample only when the image is finer than the training scale by more
    #: than this factor. Small mismatches are within what the network tolerates;
    #: a 3.7x mismatch (0.0096 vs 0.0358 um/px) made pores ~110 px wide where
    #: it expects ~30, took 6.6 minutes per 6144x4376 frame, and found one pore.
    RESAMPLE_TRIGGER = 1.5
    MIN_SIDE_PX = 64

    def __init__(self, model_name: Optional[str] = None, predictor=None,
                 train_um_per_px: Optional[float] = None):
        self.model_name = model_name
        self._predictor = predictor
        self._train_um_per_px = train_um_per_px

    def training_scale(self) -> Optional[float]:
        """The pixel size (um/px) the model was trained at, or None if unknown.

        Read from ``model_card.json`` beside the model. A model without one is
        run at native resolution, as before.
        """
        if self._train_um_per_px is not None:
            return self._train_um_per_px
        if not self.model_name:
            return None
        card = Path(self.model_name).with_name("model_card.json")
        try:
            v = json.loads(card.read_text(encoding="utf-8")).get("train_um_per_px")
            self._train_um_per_px = float(v) if v else None
        except (OSError, ValueError, TypeError):
            self._train_um_per_px = None
        return self._train_um_per_px

    def _inference_factor(self, cal: Calibration) -> float:
        """Scale to apply to the image before inference: 1.0 means run as is.

        A CNN's receptive field is fixed in pixels, so a micrograph at a much
        finer pixel size shows the network pores far larger than any it was
        trained on. Downscaling to the training scale restores the geometry it
        knows, and cuts the work by the square of the factor. Coarser images
        are not upscaled: that adds pixels, not information.
        """
        scale = self.training_scale()
        if not scale or not cal or not cal.um_per_px_x or cal.um_per_px_x <= 0:
            return 1.0
        factor = cal.um_per_px_x / scale
        return factor if factor < 1.0 / self.RESAMPLE_TRIGGER else 1.0

    def _get_predictor(self):
        if self._predictor is not None:
            return self._predictor
        if not self.model_name:
            raise ValueError(
                "No model selected. Train a model with 'phloemetry train', then "
                "choose it in the Analysis tab (or pass --model).")
        from ..ml.predictor import OnnxPredictor
        self._predictor = OnnxPredictor(self.model_name)
        return self._predictor

    def detect(self, gray_roi: np.ndarray, cal: Calibration, params: AnalysisParams,
               progress: Optional[ProgressFn] = None) -> DetectionOutput:
        report = progress or _noop
        report(8, "Preprocessing")
        predictor = self._get_predictor()
        pre = preprocessing.preprocess(gray_roi, params.preprocessing, cal)

        # Run at the training scale when the image is much finer than it.
        h, w = gray_roi.shape[:2]
        factor = self._inference_factor(cal)
        if factor < 1.0:
            nh = max(self.MIN_SIDE_PX, int(round(h * factor)))
            nw = max(self.MIN_SIDE_PX, int(round(w * factor)))
            run_img = cv2.resize(gray_roi, (nw, nh), interpolation=cv2.INTER_AREA)
            report(20, f"Running model at training scale (x{factor:.2f})")
        else:
            run_img = gray_roi
            report(20, "Running model")

        # Multi-region models expose predict_all -> (C, H, W) with C >= 3.
        n_ch = getattr(predictor, "n_channels", 1)
        if n_ch >= 3 and hasattr(predictor, "predict_all"):
            chans = predictor.predict_all(run_img)
            pore_prob, plate_prob, tube_prob = chans[0], chans[1], chans[2]
        else:
            pore_prob = predictor.predict(run_img)
            plate_prob = tube_prob = None

        if run_img is not gray_roi:
            # Back to full resolution so every downstream mask matches the image.
            up = lambda m: cv2.resize(np.asarray(m, np.float32), (w, h),
                                      interpolation=cv2.INTER_LINEAR)
            pore_prob = up(pore_prob)
            plate_prob = up(plate_prob) if plate_prob is not None else None
            tube_prob = up(tube_prob) if tube_prob is not None else None

        # --- Tube: learned channel first, classical clustering as fallback ---
        report(50, "Finding sieve tube")
        tube_mask = None
        if tube_prob is not None:
            tube_mask = segmentation.clean_region_mask(tube_prob >= 0.5, cal, min_area_um2=8.0)
        if tube_mask is None or not tube_mask.any():
            barrier = segmentation.thick_walls(pre, cal, min_thickness_um=1.0)
            cluster = segmentation.largest_pore_cluster(
                pore_prob >= 0.5, cal, bridge_um=1.5, barrier=barrier)
            tube_mask = segmentation.find_tube_cell(pre, cluster, cal, params.segmentation)
        if tube_mask is None or not tube_mask.any():
            return DetectionOutput(plates=[], tubes=[], preprocessed=pre)

        # --- Pores inside the tube (learned pore evidence) ---
        report(72, "Segmenting pores")
        pore_labels = pore_ops.pores_from_probability(pore_prob, tube_mask, cal, params.pores)

        # --- Plate: learned channel (clipped to tube) first, hull of pores fallback ---
        plate_mask = None
        if plate_prob is not None:
            learned_plate = segmentation.clean_region_mask(
                (plate_prob >= 0.5) & tube_mask, cal, min_area_um2=4.0)
            if learned_plate is not None:
                plate_mask = learned_plate & tube_mask
        if plate_mask is None or not plate_mask.any():
            plate_mask = segmentation.convex_hull_mask(pore_labels > 0) & tube_mask
        if not plate_mask.any():
            plate_mask = tube_mask

        det = PlateDetection(plate_mask=plate_mask, tube_mask=tube_mask, pore_labels=pore_labels)
        return DetectionOutput(plates=[det], tubes=[tube_mask], preprocessed=pre)


def get_strategy(params: AnalysisParams) -> DetectionStrategy:
    if params.strategy == DetectionStrategyName.MODEL:
        return ModelStrategy(params.model_name)
    return ClassicalStrategy()
