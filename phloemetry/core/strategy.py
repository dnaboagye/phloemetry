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

    A predictor produces per-pixel probability maps; what is done with them is
    set by the model's **profile** (``model_card.json`` → ``"profile"``, see
    :func:`model_profile`):

    * ``regions``: ``"classical"`` finds the sieve tube from the pore cluster
      alone, as Phloemetry 0.2.0 did (Desmond_unet_v1); the name of a bundled
      multi-region model (``Desmond_unet_v2`` names ``Desmond_unet_v2.1``) runs
      that model as a companion and takes the tube from its plate and tube
      channels (:meth:`choose_tube`). A 3-channel primary uses its own channels.
    * ``plate``: ``"pore_hull"`` (default) is the convex hull of the detected
      pores clipped to the tube, the construction the reviewed plates match and
      the Adjust Tube route uses; ``"learned"`` takes the plate channel instead.

    Whatever the profile, the containment rule holds: the plate lies inside the
    tube and the pores inside the plate.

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

    #: A closed wall cell is taken over the learned tube only if it holds at
    #: least this share of the learned plate; a wrong neighbouring cell fails it.
    WALL_CELL_MIN_PLATE_SHARE = 0.8

    def __init__(self, model_name: Optional[str] = None, predictor=None,
                 train_um_per_px: Optional[float] = None,
                 region_model: Optional[str] = None, region_predictor=None,
                 profile: Optional[dict] = None):
        self.model_name = model_name
        self._predictor = predictor
        self._train_um_per_px = train_um_per_px
        # A second, multi-region model that supplies the plate and tube channels
        # when the primary model is pore-only (v2 = v1's pores + v2.1's regions).
        # v1 is the better pore detector; the classical tube it fell back on
        # under-sized the tube by half on the reviewed set.
        self.region_model = region_model
        self._region_predictor = region_predictor
        self.profile = dict(DEFAULT_PROFILE, **(profile or {}))

    def uses_region_model(self) -> bool:
        """Whether the profile asks for a companion region model (or one was injected)."""
        if self._region_predictor is not None:
            return True
        return bool(self.region_model) and self.profile.get("regions") not in (None, "classical")

    def _get_region_predictor(self):
        if self._region_predictor is not None:
            return self._region_predictor
        if not self.region_model:
            return None
        rp = _load_predictor(self.region_model)
        self._region_predictor = rp if getattr(rp, "n_channels", 1) >= 3 else None
        return self._region_predictor

    def _region_training_scale(self) -> Optional[float]:
        if not self.region_model:
            return None
        card = Path(self.region_model).with_name("model_card.json")
        try:
            v = json.loads(card.read_text(encoding="utf-8")).get("train_um_per_px")
            return float(v) if v else None
        except (OSError, ValueError, TypeError):
            return None

    @staticmethod
    def choose_tube(pre: np.ndarray, learned_tube: Optional[np.ndarray],
                    learned_plate: Optional[np.ndarray], pore_mask: np.ndarray,
                    cal: Calibration, params: AnalysisParams) -> Optional[np.ndarray]:
        """Pick the sieve tube from the evidence available.

        Measured on 24 reviewed plates: the classical closed-wall-cell route is
        right whenever it fires (IoU 0.81 to 1.00) but fires on a quarter of
        images and otherwise falls back to a half-size pore-field hull (median
        area 0.55x); the raw learned tube is poor (median IoU 0.35) but its
        convex hull is the best single learned variant (0.66, better than
        classical on 18 of 24). So: a closed wall cell that contains the learned
        plate wins; otherwise the convex hull of the learned tube and plate;
        otherwise whatever the classical path gives. Sieve tubes image as
        convex outlines, so the hull is the right regulariser, and a
        morphological opening was tried and rejected (it destroyed thin masks).
        """
        anchor = learned_plate if (learned_plate is not None and learned_plate.any()) else pore_mask
        wall, route = segmentation.find_tube_cell_ex(pre, anchor, cal, params.segmentation)
        if (route == "wall_cell" and wall is not None and learned_plate is not None
                and learned_plate.any()
                and (wall & learned_plate).sum() >= ModelStrategy.WALL_CELL_MIN_PLATE_SHARE
                * learned_plate.sum()):
            return wall
        if learned_tube is not None and learned_tube.any():
            union = learned_tube.copy()
            if learned_plate is not None and learned_plate.any():
                union |= learned_plate
            hull = segmentation.convex_hull_mask(union)
            if hull.any():
                return hull
        return wall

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
        self._predictor = _load_predictor(self.model_name)
        return self._predictor

    def pore_probability(self, gray_roi: np.ndarray, cal: Calibration) -> np.ndarray:
        """The pore channel at full resolution, run at the training scale.

        The one place pore evidence comes from, so the initial analysis and a
        tube or plate redraw select pores the same way (the redraw route used
        to run the model at native resolution, which on fine images is a
        different, poorer detector).
        """
        predictor = self._get_predictor()
        h, w = gray_roi.shape[:2]
        factor = self._inference_factor(cal)
        if factor < 1.0:
            nh = max(self.MIN_SIDE_PX, int(round(h * factor)))
            nw = max(self.MIN_SIDE_PX, int(round(w * factor)))
            run_img = cv2.resize(gray_roi, (nw, nh), interpolation=cv2.INTER_AREA)
        else:
            run_img = gray_roi
        n_ch = getattr(predictor, "n_channels", 1)
        if n_ch >= 3 and hasattr(predictor, "predict_all"):
            prob = predictor.predict_all(run_img)[0]
        else:
            prob = predictor.predict(run_img)
        if run_img is not gray_roi:
            prob = cv2.resize(np.asarray(prob, np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        return prob

    def pore_params(self, params: AnalysisParams):
        """The pore parameters this model runs with (the over-split merge rule)."""
        n_ch = getattr(self._get_predictor(), "n_channels", 1)
        pore_params = params.pores
        if n_ch < 3 and getattr(pore_params, "merge_oversplit", True):
            # Pore-only models (v1's network, i.e. v1 and v2) get no over-split
            # rejoin. Measured on 4,019 reviewed pores: their masks fuse real
            # neighbours across thin walls, so the watershed cuts are mostly
            # right (31 over-splits in total) and the rejoin rule undid 42
            # correct splits for 19 fixes. Multi-channel models (v2.1: 248
            # fixes for 24) and the classical path keep it.
            pore_params = pore_params.model_copy(update={"merge_oversplit": False})
        return pore_params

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
            region = self._get_region_predictor() if self.uses_region_model() else None
            if region is not None:
                # Companion model for the regions, run at its own training scale.
                rs = self._region_training_scale()
                rf = (cal.um_per_px_x / rs) if (rs and cal and cal.um_per_px_x) else 1.0
                if rf < 1.0 / self.RESAMPLE_TRIGGER:
                    rimg = cv2.resize(gray_roi, (max(self.MIN_SIDE_PX, int(round(w * rf))),
                                                 max(self.MIN_SIDE_PX, int(round(h * rf)))),
                                      interpolation=cv2.INTER_AREA)
                else:
                    rimg = gray_roi
                rch = region.predict_all(rimg)
                plate_prob, tube_prob = rch[1], rch[2]
                if rimg is not gray_roi:
                    plate_prob = cv2.resize(plate_prob, (w, h), interpolation=cv2.INTER_LINEAR)
                    tube_prob = cv2.resize(tube_prob, (w, h), interpolation=cv2.INTER_LINEAR)

        if run_img is not gray_roi:
            # Back to full resolution so every downstream mask matches the image.
            up = lambda m: cv2.resize(np.asarray(m, np.float32), (w, h),
                                      interpolation=cv2.INTER_LINEAR)
            pore_prob = up(pore_prob)
            plate_prob = up(plate_prob) if plate_prob is not None else None
            tube_prob = up(tube_prob) if tube_prob is not None else None

        # --- Tube: closed wall cell around the learned plate, else the hull of
        # the learned tube, else the classical clustering path (see choose_tube).
        report(50, "Finding sieve tube")
        learned_tube = learned_plate = None
        if tube_prob is not None:
            learned_tube = segmentation.clean_region_mask(tube_prob >= 0.5, cal, min_area_um2=8.0)
        if plate_prob is not None:
            learned_plate = segmentation.clean_region_mask(plate_prob >= 0.5, cal, min_area_um2=4.0)
        barrier = segmentation.thick_walls(pre, cal, min_thickness_um=1.0)
        cluster = segmentation.largest_pore_cluster(
            pore_prob >= 0.5, cal, bridge_um=1.5, barrier=barrier)
        tube_mask = self.choose_tube(pre, learned_tube, learned_plate, cluster, cal, params)
        if tube_mask is None or not tube_mask.any():
            return DetectionOutput(plates=[], tubes=[], preprocessed=pre)

        # --- Pores inside the tube (learned pore evidence) ---
        report(72, "Segmenting pores")
        pore_labels = pore_ops.pores_from_probability(
            pore_prob, tube_mask, cal, self.pore_params(params))

        # --- Plate ---
        # Default: the convex hull of the pores, clipped to the tube. That is the
        # shape the reviewed plates have and what the Adjust Tube route builds;
        # v2.1's learned plate channel followed the wrong outline (the same fault
        # its raw tube had), so it is used only to anchor the tube above. A card
        # may still ask for the learned plate with ``"plate": "learned"``.
        plate_mask = None
        if self.profile.get("plate") == "learned" and plate_prob is not None:
            learned = segmentation.clean_region_mask(
                (plate_prob >= 0.5) & tube_mask, cal, min_area_um2=4.0)
            if learned is not None:
                plate_mask = learned & tube_mask
        if plate_mask is None or not plate_mask.any():
            plate_mask = segmentation.convex_hull_mask(pore_labels > 0) & tube_mask
        if not plate_mask.any():
            plate_mask = tube_mask

        det = PlateDetection(plate_mask=plate_mask, tube_mask=tube_mask, pore_labels=pore_labels)
        return DetectionOutput(plates=[det], tubes=[tube_mask], preprocessed=pre)


_PREDICTORS: dict[str, object] = {}


def _load_predictor(model_path: str):
    """One ONNX session per model file for the process.

    A tube or plate redraw re-detects pores; loading the network again for
    every redraw made each one a multi-second wait for nothing.
    """
    key = str(Path(model_path).resolve())
    pred = _PREDICTORS.get(key)
    if pred is None:
        from ..ml.predictor import OnnxPredictor
        pred = _PREDICTORS[key] = OnnxPredictor(model_path)
    return pred


#: What a model without a card (or a card without a profile) does: the
#: 0.2.0 route. A browsed custom model therefore behaves like v1.
DEFAULT_PROFILE = {"regions": "classical", "plate": "pore_hull"}


def model_profile(model_name: Optional[str]) -> dict:
    """The detection profile declared in the model's card, over the defaults."""
    if not model_name:
        return dict(DEFAULT_PROFILE)
    try:
        from ..paths import model_card
        prof = model_card(model_name).get("profile") or {}
    except Exception:                       # noqa: BLE001
        prof = {}
    return dict(DEFAULT_PROFILE, **{k: v for k, v in prof.items() if v is not None})


def region_model_for(model_name: Optional[str]) -> Optional[str]:
    """Path of the companion region model the profile names, or None.

    The name is looked up among the bundled models (hidden ones included, which
    is how v2.1 is shipped); a path is accepted as is.
    """
    regions = model_profile(model_name).get("regions")
    if not regions or regions == "classical":
        return None
    if Path(str(regions)).suffix.lower() == ".onnx":
        cand = Path(str(regions))
        if not cand.is_absolute() and model_name:
            cand = Path(model_name).parent / cand
        return str(cand) if cand.exists() else None
    try:
        from ..paths import bundled_model_path
    except Exception:                       # noqa: BLE001
        return None
    path = bundled_model_path(str(regions))
    if path and model_name and Path(path).resolve() == Path(model_name).resolve():
        return None
    return path


def get_strategy(params: AnalysisParams) -> DetectionStrategy:
    if params.strategy == DetectionStrategyName.MODEL:
        return ModelStrategy(params.model_name,
                             region_model=region_model_for(params.model_name),
                             profile=model_profile(params.model_name))
    return ClassicalStrategy()
