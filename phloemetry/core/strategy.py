"""Pluggable detection strategies: classical and trained-model.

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
from typing import Sequence, Callable, Optional

import cv2
import numpy as np
from scipy import ndimage as ndi

#: Optional progress sink: ``progress(percent_0_to_100, phase_label)``.
ProgressFn = Callable[[int, str], None]


def _noop(_pct: int, _label: str) -> None:
    pass

from . import pores as pore_ops
from . import preprocessing, segmentation
from .schema import AnalysisParams, Calibration, DetectionStrategyName, PoreParams


@dataclass
class PlateDetection:
    plate_mask: np.ndarray            # bool, the sieve-plate region
    tube_mask: np.ndarray             # bool, the parent sieve-tube cross-section
    pore_labels: np.ndarray           # int32 label image of pores within the plate
    # True when the plate is a learned outline of the visible plate. The hull of
    # the pores is convex by construction, so it can never show a cover.
    plate_learned: bool = False
    # The pore parameters the labels were filtered with. They differ from the
    # caller's when the area limits were set from the image (auto_area).
    pore_params: Optional[PoreParams] = None


@dataclass
class DetectionOutput:
    plates: list[PlateDetection] = field(default_factory=list)
    tubes: list[np.ndarray] = field(default_factory=list)   # distinct tube masks
    tissue: Optional[np.ndarray] = None                     # for overlay/debug
    preprocessed: Optional[np.ndarray] = None


@dataclass
class Evidence:
    """What the networks say about one image, at full resolution."""
    pre: np.ndarray                           # preprocessed grayscale
    pore_prob: np.ndarray                     # float, pore probability
    plate_prob: Optional[np.ndarray] = None   # float, or None without a region model
    tube_prob: Optional[np.ndarray] = None
    gray: Optional[np.ndarray] = None         # the image as loaded (for the plate model)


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

    Always one tube per image: ``single_tube`` off is a model-mode feature,
    because the rule for accepting a further tube was set on the pore network's
    output and not on the dark-blob detector's.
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
        barrier = segmentation.thick_walls(pre, cal, min_thickness_um=1.0)

        def locate(pore_params: PoreParams):
            # A rough pore-pixel mask is enough to locate the plate/tube by clustering
            # (accurate per-pore segmentation happens later, inside the tube).
            pore_mask_all = pore_ops.detect_dark_blob_mask(pore_gray, whole, cal, pore_params)
            # 2. The central sieve plate is the largest (centre-biased) pore field,
            #    with thick cell walls as barriers so the field cannot leak into a
            #    neighbouring cell. The sieve tube is the complete convex outline
            #    enclosing that field.
            cluster = segmentation.largest_pore_cluster(
                pore_mask_all, cal, bridge_um=1.5, barrier=barrier)
            found = segmentation.find_tube_cell(pre, cluster, cal, params.segmentation)
            return found if found is not None and found.any() else None

        report(45, "Finding sieve tube")
        sized = params.pores
        if getattr(params.pores, "auto_area", False):
            # Automatic area limits: the whole detection is sized by the upper
            # limit, the tube search included. The tube is found once with a
            # large detector, the pores seen in it say how large the detector
            # has to be (pores.auto_detector_params), and the detection is run
            # at that size.
            given = params.pores.model_copy(update={"auto_area": False})
            probe = given.model_copy(update={
                "max_area_um2": pore_ops.AUTO_PROBE_FACTOR * given.max_area_um2})
            first = locate(probe)
            sized = given if first is None else pore_ops.auto_detector_params(
                pore_gray, gray_roi, first, cal, params.pores)
        tube_mask = locate(sized)
        if tube_mask is None:
            return DetectionOutput(plates=[], tubes=[], preprocessed=pre)

        # 3. Segment individual pores inside the tube (seed + intensity watershed,
        #    robust for dense plates); the plate is their convex hull.
        report(70, "Segmenting pores")
        pore_labels, used = pore_ops.segment_pores_and_params_in_region(
            pore_gray, gray_roi, tube_mask, cal, params.pores, sized=sized)
        plate_mask = segmentation.convex_hull_mask(pore_labels > 0) & tube_mask
        if not plate_mask.any():
            plate_mask = tube_mask

        det = PlateDetection(plate_mask=plate_mask, tube_mask=tube_mask, pore_labels=pore_labels,
                             pore_params=used)
        return DetectionOutput(plates=[det], tubes=[tube_mask], preprocessed=pre)


def cut_edge_pores(labels: np.ndarray, plate_mask: np.ndarray,
                   first_labels: np.ndarray) -> np.ndarray:
    """The pores found in a completed tube that belong to the plate already drawn.

    A tube completed from the open lumen behind a cut plate
    (:func:`phloemetry.core.cut_edge.tube_with_lumen`) holds far more than the
    plate, and one stray detection across the lumen would pull the plate's hull
    over the open cell. A pore is kept when it lies on the plate drawn from the
    first pores (``first_labels``), or within one pore width of it or of a pore
    already kept, so a row of pores the first tube cut off joins the plate and a
    detection on the far side of the lumen does not.
    """
    areas = np.bincount(first_labels.ravel())[1:]
    areas = areas[areas > 0]
    if not len(areas) or not plate_mask.any():
        return labels
    width = max(2, int(round(2.0 * np.sqrt(float(np.median(areas)) / np.pi))))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * width + 1, 2 * width + 1))
    held = plate_mask.astype(bool)
    kept: set[int] = set()
    while True:
        near = cv2.dilate(held.astype(np.uint8), kernel) > 0
        ids = set(np.unique(labels[near]).tolist()) - {0}
        if ids <= kept:
            break
        kept |= ids
        held = held | np.isin(labels, list(kept))
    return np.where(np.isin(labels, list(kept)), labels, 0).astype(labels.dtype)


class ModelStrategy(DetectionStrategy):
    """Trained-model detection.

    A predictor produces per-pixel probability maps; what is done with them is
    set by the model's **profile** (``model_card.json`` → ``"profile"``, see
    :func:`model_profile`):

    * ``regions``: ``"classical"`` finds the sieve tube from the pore cluster
      alone (Builder V1); the name of a bundled
      region model (Arya 1 names "Arya 1 tube") runs that model as a companion
      and takes the tube from its plate and tube channels. A 3-channel primary
      uses its own channels.
    * ``plate``: ``"pore_hull"`` (default) is the convex hull of the detected
      pores clipped to the tube, the construction the Adjust Tube route uses; ``"learned"`` takes the plate channel instead;
      ``"refined"`` runs the second-stage plate model the card names under
      ``plate_model`` on each tube (:meth:`refined_plate`), which outlines the
      freely observable porous plate and so leaves out cut-away parts and
      material lying over the plate (Arya 1).
    * ``tube``: ``"wall_or_hull"`` (default) is :meth:`choose_tube`, written for
      a region model whose tube mask is ragged and plate-sized; ``"learned"``
      takes the tube channel as it is, one mask per tube
      (:meth:`learned_tube_instances`), and picks the tube with the largest
      central plate. It is meant for a whole-frame region model
      ("Arya 1 tube"), whose mask already follows the cell wall.

    * ``pore_split``: how a blob of the learned pore mask is divided into pores.
      ``"seeds"`` (default) is Builder V1's rule, one marker per maximum of
      the probability map;
      ``"waist"`` cuts only where the blob pinches
      (:func:`pores.split_at_waists`) and is what Arya 1 uses. Setting
      ``params.pores.split_rule`` overrides the profile.

    One tube per image is the default. With
    ``params.segmentation.single_tube`` off, every further tube that shows a
    plate is reported as well (:meth:`find_tubes`), each with its own plate
    and pores.

    Whatever the profile, the containment rule holds: the plate lies inside the
    tube and the pores inside the plate, and tubes do not overlap.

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

    #: With the "learned" tube profile, the tube component must hold at least
    #: this share of the chosen pore field. A region mask that misses the pores
    #: has marked another cell, and the
    #: tube then comes from the pore field by the classical route instead.
    LEARNED_TUBE_MIN_PORE_SHARE = 0.5

    #: Parts of a learned tube mask thinner than twice this are spurs, trimmed
    #: before the outline is drawn (segmentation.regular_tube).
    TUBE_SPUR_UM = 1.5

    #: The smallest connected part of the learned tube mask that is a tube.
    MIN_LEARNED_TUBE_UM2 = 8.0

    #: A pore field stands for a sieve plate of its own only with at least this
    #: many pores and this much pore area. Below it, it is stray detections.
    MIN_FIELD_PORES = 5
    MIN_FIELD_PORE_AREA_UM2 = 0.5

    #: A part of the learned plate channel divides a tube mask only if it is at
    #: least this large (and holds MIN_FIELD_PORES pores). Fragments of one
    #: plate are smaller.
    MIN_PLATE_SEED_UM2 = 15.0

    #: A further tube taken from a closed wall cell alone (no learned tube
    #: around it) needs this much pore area in its field.
    MIN_WALL_CELL_PORE_AREA_UM2 = 5.0

    def __init__(self, model_name: Optional[str] = None, predictor=None,
                 train_um_per_px: Optional[float] = None,
                 region_model: Optional[str] = None, region_predictor=None,
                 profile: Optional[dict] = None,
                 region_channels: Optional[tuple[str, ...]] = None,
                 plate_model: Optional[str] = None, plate_refiner=None,
                 large_pore_model: Optional[str] = None, large_pore_predictor=None):
        self.model_name = model_name
        # A second pore network for pores too large for the first (profile
        # "large_pores", see :meth:`with_large_pores`).
        self.large_pore_model = large_pore_model
        self._large_pore_predictor = large_pore_predictor
        # A second-stage plate model, run per tube (profile "plate": "refined").
        self.plate_model = plate_model
        self._plate_refiner = plate_refiner
        self._predictor = predictor
        self._train_um_per_px = train_um_per_px
        # A second, multi-region model that supplies the plate and tube channels
        # when the primary model is pore-only (Arya 1 is Builder V1's pore
        # network with "Arya 1 tube" for the regions).
        self.region_model = region_model
        self._region_predictor = region_predictor
        self.profile = dict(DEFAULT_PROFILE, **(profile or {}))
        # Channel names of the region model, in output order. Read from its
        # card when not given; a model without the field is [pore, plate, tube].
        self._region_channels = tuple(region_channels) if region_channels else None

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
        self._region_predictor = rp if getattr(rp, "n_channels", 1) >= 2 else None
        return self._region_predictor

    def region_channel_indices(self, n_channels: int) -> Optional[tuple[int, int]]:
        """``(plate, tube)`` positions in the region model's output, or None.

        The model card's ``output_channels`` names them; the whole-frame model
        is ``[plate, tube]``. Without the field the older three-channel layout
        ``[pore, plate, tube]`` is assumed.
        """
        names = self._region_channels
        if names is None and self.region_model:
            try:
                from ..paths import model_card
                listed = model_card(self.region_model).get("output_channels")
                names = tuple(listed) if listed else None
            except Exception:                   # noqa: BLE001
                names = None
        if names is None:
            names = ("pore", "plate", "tube") if n_channels >= 3 else ("plate", "tube")
        if "plate" not in names or "tube" not in names:
            return None
        i_plate, i_tube = names.index("plate"), names.index("tube")
        return (i_plate, i_tube) if max(i_plate, i_tube) < n_channels else None

    def _region_card(self) -> dict:
        if not self.region_model:
            return {}
        card = Path(self.region_model).with_name("model_card.json")
        try:
            data = json.loads(card.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError, TypeError):
            return {}

    def _region_training_scale(self) -> Optional[float]:
        try:
            v = self._region_card().get("train_um_per_px")
            return float(v) if v else None
        except (ValueError, TypeError):
            return None

    def region_run_factor(self, shape: tuple, cal: Calibration) -> float:
        """Resize factor (at most 1) the whole-frame region model is run at.

        The model is run at its card's ``train_um_per_px``: a finer image is
        brought down to it, a coarser one runs as it is. A card with
        ``max_frame_px`` adds the rule its frames were prepared with: a frame
        whose long side would still exceed that many pixels is brought down
        until it fits, so a wide field of view reaches the network at the size
        it was trained on. The network sees a tube by its place in the frame,
        and a low-magnification frame at ``train_um_per_px`` is several times
        larger than any it was trained on.
        """
        rs = self._region_training_scale()
        um = cal.um_per_px_x if cal is not None else None
        if not rs or not um:
            return 1.0
        target = rs
        try:
            cap = float(self._region_card().get("max_frame_px") or 0)
        except (ValueError, TypeError):
            cap = 0.0
        if cap > 0:
            target = max(rs, max(shape[:2]) * um / cap)
        rf = um / target
        return rf if rf < 1.0 / self.RESAMPLE_TRIGGER else 1.0

    @staticmethod
    def choose_tube(pre: np.ndarray, learned_tube: Optional[np.ndarray],
                    learned_plate: Optional[np.ndarray], pore_mask: np.ndarray,
                    cal: Calibration, params: AnalysisParams) -> Optional[np.ndarray]:
        """Pick the sieve tube from the evidence available.

        The classical closed-wall-cell route is the most reliable one when it
        fires, but it often does not, and then falls back to a pore-field hull
        that is a guess. A raw learned tube mask is ragged; its convex hull is
        better. So: a closed wall cell that contains the learned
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

    #: Smallest pore (diameter, in pixels of the run image) taken from the
    #: large-pore network when the profile does not say.
    LARGE_PORE_MIN_DIAMETER_PX = 30.0

    def uses_large_pore_model(self) -> bool:
        return bool(self.profile.get("large_pores")) and (
            self._large_pore_predictor is not None or bool(self.large_pore_model))

    def with_large_pores(self, pore_prob: np.ndarray, run_img: np.ndarray) -> np.ndarray:
        """``pore_prob`` with the large pores of the profile's second pore network added.

        The pore network sees 92 px at a time. A pore wider than about half of
        that is marked in pieces or only at its darkest part, which is what
        happens on large-pored material. A profile with ``"large_pores":
        {"model": ..., "min_diameter_px": 30}`` names a second, deeper network
        that was trained on such pores. It is run on the same image, and each
        connected part of its map that is at least ``min_diameter_px`` across
        (as the diameter of the circle of its area) is laid over the first
        map. Smaller parts are ignored, so pores the first network handles are
        left to it. Both maps are at the scale of ``run_img``.
        """
        spec = self.profile.get("large_pores")
        if not spec or not self.uses_large_pore_model():
            return pore_prob
        if self._large_pore_predictor is None:
            self._large_pore_predictor = _load_predictor(self.large_pore_model)
        try:
            d_min = float((spec if isinstance(spec, dict) else {}).get(
                "min_diameter_px", self.LARGE_PORE_MIN_DIAMETER_PX))
        except (TypeError, ValueError):
            d_min = self.LARGE_PORE_MIN_DIAMETER_PX
        second = np.asarray(self._large_pore_predictor.predict(run_img), np.float32)
        base = np.asarray(pore_prob, np.float32)
        if second.shape != base.shape:
            return base
        n, lab, stats, _ = cv2.connectedComponentsWithStats((second >= 0.5).astype(np.uint8), 8)
        large = np.zeros(n, bool)
        large[1:] = stats[1:, cv2.CC_STAT_AREA] >= np.pi * (d_min / 2.0) ** 2
        return np.maximum(base, np.where(large[lab], second, 0.0).astype(np.float32))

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
        prob = self.with_large_pores(prob, run_img)
        if run_img is not gray_roi:
            prob = cv2.resize(np.asarray(prob, np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        return prob

    def pore_params(self, params: AnalysisParams):
        """The pore parameters this model runs with (merge rule and split rule)."""
        n_ch = getattr(self._get_predictor(), "n_channels", 1)
        pore_params = params.pores
        if n_ch < 3 and getattr(pore_params, "merge_oversplit", True):
            # Pore-only models (Builder V1's network, which Arya 1 shares) get no over-split
            # rejoin: their masks fuse real neighbours across thin walls, so the
            # watershed cuts are mostly right and the rule would undo them.
            # Multi-channel models and the classical path keep it.
            pore_params = pore_params.model_copy(update={"merge_oversplit": False})
        if getattr(pore_params, "split_rule", None) is None:
            # How touching pores are separated is the model's choice (profile
            # key "pore_split") unless the caller set a rule.
            pore_params = pore_params.model_copy(
                update={"split_rule": self.profile.get("pore_split") or "seeds"})
        return pore_params

    def evidence(self, gray_roi: np.ndarray, cal: Calibration, params: AnalysisParams,
                 progress: Optional[ProgressFn] = None) -> "Evidence":
        """Run the network(s) and return their maps at full resolution.

        Everything :meth:`detect` decides afterwards is geometry on these maps,
        so the two halves can be tested and timed apart.
        """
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
                rf = self.region_run_factor((h, w), cal)
                if rf < 1.0:
                    rimg = cv2.resize(gray_roi, (max(self.MIN_SIDE_PX, int(round(w * rf))),
                                                 max(self.MIN_SIDE_PX, int(round(h * rf)))),
                                      interpolation=cv2.INTER_AREA)
                else:
                    rimg = gray_roi
                rch = region.predict_all(rimg)
                where = self.region_channel_indices(len(rch))
                if where is not None:
                    plate_prob, tube_prob = rch[where[0]], rch[where[1]]
                if rimg is not gray_roi and plate_prob is not None:
                    plate_prob = cv2.resize(plate_prob, (w, h), interpolation=cv2.INTER_LINEAR)
                    tube_prob = cv2.resize(tube_prob, (w, h), interpolation=cv2.INTER_LINEAR)

        pore_prob = self.with_large_pores(pore_prob, run_img)
        if run_img is not gray_roi:
            # Back to full resolution so every downstream mask matches the image.
            up = lambda m: cv2.resize(np.asarray(m, np.float32), (w, h),
                                      interpolation=cv2.INTER_LINEAR)
            pore_prob = up(pore_prob)
            plate_prob = up(plate_prob) if plate_prob is not None else None
            tube_prob = up(tube_prob) if tube_prob is not None else None
        return Evidence(pre=pre, pore_prob=pore_prob, plate_prob=plate_prob, tube_prob=tube_prob,
                        gray=gray_roi)

    def detect(self, gray_roi: np.ndarray, cal: Calibration, params: AnalysisParams,
               progress: Optional[ProgressFn] = None) -> DetectionOutput:
        report = progress or _noop
        ev = self.evidence(gray_roi, cal, params, progress)
        return self.detect_from_evidence(ev, cal, params, report)

    def detect_from_evidence(self, ev: Evidence, cal: Calibration, params: AnalysisParams,
                             progress: Optional[ProgressFn] = None) -> DetectionOutput:
        """Turn the network maps into tubes, plates and pores (geometry only)."""
        report = progress or _noop
        report(50, "Finding sieve tube")
        tubes = self.find_tubes(ev, cal, params)
        if not tubes:
            return DetectionOutput(plates=[], tubes=[], preprocessed=ev.pre)

        report(72, "Segmenting pores")
        plates: list[PlateDetection] = []
        for i, tube_mask in enumerate(tubes):
            # --- Pores inside the tube (learned pore evidence) ---
            # With automatic area limits, ``used`` carries the limits found
            # for this tube; otherwise it is the parameters as given.
            pore_labels, used = pore_ops.pores_and_params_from_probability(
                ev.pore_prob, tube_mask, cal, self.pore_params(params))
            if i > 0 and len(np.unique(pore_labels)) - 1 < self.MIN_FIELD_PORES:
                continue                    # a further tube must show a plate

            # --- Plate ---
            # Default: the convex hull of the pores, clipped to the tube. That is
            # what the Adjust Tube route builds. A region network trained on small crops draws a plate
            # channel that follows the wrong outline, so that channel only
            # anchors the tube. A card may ask for it with ``"plate": "learned"``.
            plate_mask = None
            learned_plate = False
            if self.profile.get("plate") == "refined":
                plate_mask = self.refined_plate(ev.gray, ev.pore_prob, tube_mask,
                                                pore_labels > 0, cal)
                learned_plate = plate_mask is not None
            elif self.profile.get("plate") == "learned" and ev.plate_prob is not None:
                plate_mask = self.learned_plate(ev.plate_prob, tube_mask, pore_labels > 0, cal)
                learned_plate = plate_mask is not None
            if plate_mask is None or not plate_mask.any():
                others = [t for j, t in enumerate(tubes) if j != i]
                plate_mask, wider = self.hull_plate_and_tube(
                    ev.gray, tube_mask, pore_labels > 0, cal, params, others)
                if (wider & ~tube_mask).any():
                    # The tube was short of the cell (a cut plate), so the pores
                    # were looked for in too small a region: find them again in
                    # the completed tube and draw the plate from those.
                    tube_mask = wider
                    again, used = pore_ops.pores_and_params_from_probability(
                        ev.pore_prob, tube_mask, cal, self.pore_params(params))
                    pore_labels = cut_edge_pores(again, plate_mask, pore_labels)
                    plate_mask, wider = self.hull_plate_and_tube(
                        ev.gray, tube_mask, pore_labels > 0, cal, params, others)
                    tube_mask = tube_mask | wider
            if not plate_mask.any():
                plate_mask = tube_mask
            plates.append(PlateDetection(plate_mask=plate_mask, tube_mask=tube_mask,
                                         pore_labels=pore_labels, plate_learned=learned_plate,
                                         pore_params=used))
        return DetectionOutput(plates=plates, tubes=[p.tube_mask for p in plates],
                               preprocessed=ev.pre)

    # ---- plate ---------------------------------------------------------- #
    def follows_cut_edge(self, params: AnalysisParams) -> bool:
        """Whether a hull plate has its cut end moved out to the real edge."""
        return (self.profile.get("cut_edge") == "trace"
                and bool(getattr(params.segmentation, "follow_cut_edge", True)))

    def hull_plate_and_tube(self, gray: Optional[np.ndarray], tube_mask: np.ndarray,
                            pore_mask: np.ndarray, cal: Calibration, params: AnalysisParams,
                            other_tubes: Sequence[np.ndarray] = ()
                            ) -> tuple[np.ndarray, np.ndarray]:
        """The hull plate of a tube the app drew, and that tube completed.

        As :meth:`hull_plate`, for the analysis: the cut end may lie past the
        tube outline, and the tube is then made to hold it. Where open lumen
        lies behind the cut end, the tube becomes the whole cell: the convex
        hull of tube, plate and that lumen (:func:`cut_edge.tube_with_lumen`).
        A tube never takes ground from another tube in the frame.
        """
        hull = segmentation.convex_hull_mask(pore_mask) & tube_mask
        if gray is None or not hull.any() or not self.follows_cut_edge(params):
            return hull, tube_mask
        from . import cut_edge
        found = cut_edge.find_cut_end(gray, hull, tube_mask, pore_mask, cal, beyond_tube=True)
        if found.plate is None:
            # No cut end was found, so nothing says the tube is short of the cell.
            return hull, tube_mask
        plate = found.plate
        px = cal.area_um2_per_px2
        bounds = tuple(a / px for a in params.segmentation.tube_area_bounds_um2())
        wider = cut_edge.tube_with_lumen(tube_mask, plate, found.lumen, bounds)
        if wider is None and (plate & ~tube_mask).any():
            # Tubes are convex (segmentation.regular_tube): the smooth outline
            # around tube and plate.
            wider = segmentation.convex_hull_mask(tube_mask | plate)
        if wider is None:
            return plate, tube_mask
        for other in other_tubes:
            wider = wider & ~other
        return plate, wider | tube_mask | plate

    def hull_plate(self, gray: Optional[np.ndarray], tube_mask: np.ndarray,
                   pore_mask: np.ndarray, cal: Calibration,
                   params: AnalysisParams, *, beyond_tube: bool = False) -> np.ndarray:
        """The convex hull of the pores clipped to the tube.

        With the profile's ``"cut_edge": "trace"`` (and the option left on) the
        end of a cut plate follows its real edge instead of the hull's chord
        (:mod:`phloemetry.core.cut_edge`). Where the plate meets the wall the
        outline is the hull's either way. ``beyond_tube`` lets that edge lie
        past the tube outline, as far as lumen that reaches into the tube; the
        caller then has to widen the tube.
        """
        hull = segmentation.convex_hull_mask(pore_mask) & tube_mask
        if gray is not None and hull.any() and self.follows_cut_edge(params):
            from . import cut_edge
            traced = cut_edge.trace_cut_end(gray, hull, tube_mask, pore_mask, cal,
                                            beyond_tube=beyond_tube)
            if traced is not None:
                return traced
        return hull

    #: A learned plate must hold at least this share of the pore area found in
    #: the tube. Below it the plate channel has marked something else, and the
    #: hull of the pores is used as before.
    LEARNED_PLATE_MIN_PORE_SHARE = 0.5

    @classmethod
    def learned_plate(cls, plate_prob: np.ndarray, tube_mask: np.ndarray,
                      pore_mask: np.ndarray, cal: Calibration) -> Optional[np.ndarray]:
        """The plate channel as a plate outline inside ``tube_mask``, or None.

        The part of the channel that holds the most pore area is kept (a second
        patch elsewhere in the tube is not plate), small gaps are closed and
        holes filled. None when nothing usable is left, or when the result
        misses most of the pores: the caller then falls back on their hull.
        """
        mask = (plate_prob >= 0.5) & tube_mask
        if not mask.any():
            return None
        from scipy import ndimage as ndi
        labels, n = ndi.label(mask)
        if n > 1 and pore_mask.any():
            share = ndi.sum(pore_mask, labels, range(1, n + 1))
            if share.max() > 0:
                mask = labels == (int(np.argmax(share)) + 1)
        plate = segmentation.clean_region_mask(mask, cal, min_area_um2=4.0, close_um=0.3)
        if plate is None:
            return None
        plate &= tube_mask
        total = int(pore_mask.sum())
        if total and (plate & pore_mask).sum() < cls.LEARNED_PLATE_MIN_PORE_SHARE * total:
            return None
        return plate

    def _get_plate_refiner(self):
        if self._plate_refiner is None and self.plate_model:
            self._plate_refiner = _load_plate_refiner(self.plate_model)
        return self._plate_refiner

    def refined_plate(self, gray: Optional[np.ndarray], pore_prob: np.ndarray,
                      tube_mask: np.ndarray, pore_mask: np.ndarray,
                      cal: Calibration) -> Optional[np.ndarray]:
        """The plate of one tube from the second-stage plate model, or None.

        The model sees the tube, the image and the pore map together, so its
        outline follows the porous plate: it stops at the edge of a cut and
        goes around material lying over the plate. None when the profile has
        no plate model, the model cannot be loaded, or its plate fails the
        checks of :meth:`learned_plate`; the caller then falls back.
        """
        if gray is None or not tube_mask.any():
            return None
        try:
            refiner = self._get_plate_refiner()
        except Exception:                   # noqa: BLE001 - a missing model is not fatal
            refiner = None
        if refiner is None:
            return None
        prob = refiner.predict(gray, pore_prob, tube_mask)
        if prob is None:
            return None
        return self.learned_plate(prob, tube_mask, pore_mask, cal)

    # ---- tubes ---------------------------------------------------------- #
    def find_tubes(self, ev: Evidence, cal: Calibration, params: AnalysisParams
                   ) -> list[np.ndarray]:
        """The sieve tube masks in the image, the tube of interest first.

        The first tube is chosen as it always was: the tube around the largest
        pore field nearest the centre, by the route the profile names. With
        ``params.segmentation.single_tube`` off, every further tube that shows
        a sieve plate follows (:meth:`_further_tubes`). Tubes never overlap.
        """
        pre, tube_prob, plate_prob = ev.pre, ev.tube_prob, ev.plate_prob
        # --- Tube: closed wall cell around the learned plate, else the hull of
        # the learned tube, else the classical clustering path (see choose_tube).
        learned_tube = learned_plate = None
        if tube_prob is not None:
            learned_tube = segmentation.clean_region_mask(tube_prob >= 0.5, cal, min_area_um2=8.0)
        if plate_prob is not None:
            learned_plate = segmentation.clean_region_mask(plate_prob >= 0.5, cal, min_area_um2=4.0)
        barrier = segmentation.thick_walls(pre, cal, min_thickness_um=1.0)
        pore_mask = ev.pore_prob >= 0.5
        fields = segmentation.pore_fields(pore_mask, cal, bridge_um=1.5, barrier=barrier)
        cluster = fields[0] if fields else np.zeros(pore_mask.shape, dtype=bool)

        instances: list[np.ndarray] = []
        tube_mask = None
        if self.profile.get("tube") == "learned" and tube_prob is not None:
            # A whole-frame region model draws the tube itself. It marks every
            # plate-bearing tube it recognises, so take the one with the
            # largest central plate (see _central_plate_tube), else the one
            # holding the chosen pore field, else the largest.
            instances = self.learned_tube_instances(ev, cal)
            tube_mask = self._central_plate_tube(instances, cluster, ev, cal)
            if tube_mask is not None:
                pass
            elif cluster.any():
                tube_mask = _holding(instances, cluster, self.LEARNED_TUBE_MIN_PORE_SHARE)
                if tube_mask is None:
                    # The region model missed the pore field: do not borrow
                    # some other cell it marked. Build the tube from the pores.
                    tube_mask = segmentation.find_tube_cell(
                        pre, cluster, cal, params.segmentation)
            elif instances:
                tube_mask = (_holding(instances, learned_plate, 0.0)
                             if learned_plate is not None else None)
                if tube_mask is None:
                    tube_mask = max(instances, key=lambda m: int(m.sum()))
            if tube_mask is not None and any(tube_mask is m for m in instances):
                # The network's mask is ragged; a tube outline is not.
                tube_mask = segmentation.regular_tube(tube_mask, cal, open_um=self.TUBE_SPUR_UM)
        if tube_mask is None or not tube_mask.any():
            tube_mask = self.choose_tube(pre, learned_tube, learned_plate, cluster, cal, params)
        if tube_mask is None or not tube_mask.any():
            return []
        tubes = [tube_mask]
        if not params.segmentation.single_tube:
            tubes += self._further_tubes(tube_mask, instances, fields, pre, cal, params)
        return tubes

    def _central_plate_tube(self, instances: list[np.ndarray], cluster: np.ndarray,
                            ev: Evidence, cal: Calibration) -> Optional[np.ndarray]:
        """The learned tube whose learned plate is the largest, most central plate.

        The pore field picks the tube well when the pore network finds the
        plate. It fails on a plate with few detectable pores: a smaller field
        in a neighbouring cell then outranks it. The region model's plate
        channel sees such a plate as a region, so plates are compared as
        regions: each learned tube scores its learned plate area, the chosen
        pore field scores the area of its convex hull, both weighted toward
        the image centre exactly as pore fields are ranked. The learned tube
        wins unless the pore field lies elsewhere and is the bigger plate, in
        which case ``None`` is returned and the pore field decides.
        """
        if ev.plate_prob is None or not instances:
            return None
        plate = ev.plate_prob >= 0.5
        h, w = plate.shape
        diag = float(np.hypot(h, w))

        def score(mask: np.ndarray) -> float:
            ys, xs = np.nonzero(mask)
            if ys.size == 0:
                return 0.0
            d = np.hypot(ys.mean() - h / 2.0, xs.mean() - w / 2.0) / diag
            return float(ys.size) * float(np.exp(-2.0 * d))

        best, best_score = None, 0.0
        for m in instances:
            pm = plate & m
            if pm.sum() * cal.area_um2_per_px2 < 4.0:
                continue
            sc = score(pm)
            if sc > best_score:
                best, best_score = m, sc
        if best is None or not cluster.any():
            return best
        if (cluster & best).sum() >= self.LEARNED_TUBE_MIN_PORE_SHARE * cluster.sum():
            return best                     # both lines of evidence agree
        return best if best_score >= score(segmentation.convex_hull_mask(cluster)) else None

    def learned_tube_instances(self, ev: Evidence, cal: Calibration) -> list[np.ndarray]:
        """The region model's tube mask, one mask per sieve tube.

        Connected parts of the tube channel, with small gaps closed and holes
        filled. A part that covers two plates (two components of the plate
        channel, each with pores in it) is two tubes whose shared wall the
        network painted over; it is divided between the plates along that wall
        (:func:`segmentation.split_region`).
        """
        if ev.tube_prob is None:
            return []
        px = cal.area_um2_per_px2
        r = max(1, int(round(0.5 * cal.px_per_um)))
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        closed = cv2.morphologyEx((ev.tube_prob >= 0.5).astype(np.uint8), cv2.MORPH_CLOSE, k)
        labels, n = ndi.label(closed)
        if n == 0:
            return []
        areas = np.bincount(labels.ravel(), minlength=n + 1)
        seeds = self._plate_seeds(ev, cal)
        out: list[np.ndarray] = []
        for lab in range(1, n + 1):
            if areas[lab] * px < self.MIN_LEARNED_TUBE_UM2:
                continue
            comp = _fill(labels == lab)
            inside = [sd for sd in seeds if (sd & comp).sum() >= 0.5 * sd.sum()]
            if len(inside) < 2:
                out.append(comp)
                continue
            for part in segmentation.split_region(comp, inside, ev.pre, cal):
                if part.sum() * px >= self.MIN_LEARNED_TUBE_UM2:
                    out.append(_fill(_largest(part)))
        return out

    def _plate_seeds(self, ev: Evidence, cal: Calibration) -> list[np.ndarray]:
        """Parts of the plate channel that are plates: big enough, with pores."""
        if ev.plate_prob is None:
            return []
        labels, n = ndi.label(ev.plate_prob >= 0.5)
        if n < 2:
            return []                       # one plate cannot divide anything
        areas = np.bincount(labels.ravel(), minlength=n + 1) * cal.area_um2_per_px2
        pore_lab, _ = ndi.label(ev.pore_prob >= 0.5)
        seeds = []
        for lab in range(1, n + 1):
            if areas[lab] < self.MIN_PLATE_SEED_UM2:
                continue
            seed = labels == lab
            if len(np.unique(pore_lab[seed])) - 1 >= self.MIN_FIELD_PORES:
                seeds.append(seed)
        return seeds

    def _is_plate_field(self, field: np.ndarray, cal: Calibration) -> bool:
        """Whether a pore field is enough pores to stand for a sieve plate."""
        if field.sum() * cal.area_um2_per_px2 < self.MIN_FIELD_PORE_AREA_UM2:
            return False
        return ndi.label(field)[1] >= self.MIN_FIELD_PORES

    def _further_tubes(self, primary: np.ndarray, instances: list[np.ndarray],
                       fields: list[np.ndarray], pre: np.ndarray, cal: Calibration,
                       params: AnalysisParams) -> list[np.ndarray]:
        """Every other sieve tube that shows a plate, best pore field first.

        A further tube needs two things that agree: a pore field of its own
        (:meth:`_is_plate_field`), and an outline from a second line of
        evidence, either the region model's tube around that field or a closed
        bright-wall cell around it. A pore field with neither is left alone:
        the fallback that scales up the field's hull is a guess, acceptable for
        the one tube the user framed and not for extra ones. Tubes cut by the
        image border are left out too, since their area cannot be measured.
        """
        lo_px = params.segmentation.tube_area_bounds_um2()[0] / cal.area_um2_per_px2
        taken = primary.copy()
        found: list[np.ndarray] = []
        for field in fields:
            if not self._is_plate_field(field, cal):
                continue
            n_field = int(field.sum())
            if (field & taken).sum() >= 0.5 * n_field:
                continue                    # belongs to a tube already listed
            tube = _holding(instances, field, self.LEARNED_TUBE_MIN_PORE_SHARE)
            if tube is not None:
                tube = segmentation.regular_tube(tube, cal, open_um=self.TUBE_SPUR_UM)
            if tube is None:
                # No learned tube: a closed wall cell will do, but only around
                # a field with real pore area. Cells holding a few dark specks
                # close just as well.
                if n_field * cal.area_um2_per_px2 < self.MIN_WALL_CELL_PORE_AREA_UM2:
                    continue
                wall, route = segmentation.find_tube_cell_ex(pre, field, cal, params.segmentation)
                tube = wall if route == "wall_cell" else None
            if tube is None:
                continue
            if (tube & taken).any():
                # Tubes do not overlap: the earlier one keeps the shared strip,
                # and what is left is made convex again inside its own ground.
                rest = _fill(_largest(tube & ~taken))
                tube = segmentation.convex_hull_mask(rest) & ~taken if rest.any() else rest
                tube = _fill(_largest(tube)) if tube.any() else tube
            if not tube.any():
                continue
            if (tube.sum() < lo_px or segmentation._touches_border(tube)
                    or (field & tube).sum() < 0.5 * n_field):
                continue
            found.append(tube)
            taken |= tube
        return found


def _largest(mask: np.ndarray) -> np.ndarray:
    """The largest connected part of a mask."""
    labels, n = ndi.label(mask)
    if n <= 1:
        return mask
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    return labels == int(sizes.argmax())


def _fill(mask: np.ndarray) -> np.ndarray:
    """``mask`` with its holes filled, working inside its bounding box."""
    if not mask.any():
        return mask
    ys, xs = np.nonzero(mask)
    box = (slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1))
    out = np.zeros(mask.shape, dtype=bool)
    out[box] = ndi.binary_fill_holes(mask[box])
    return out


def _holding(masks: list[np.ndarray], anchor: Optional[np.ndarray],
             min_share: float) -> Optional[np.ndarray]:
    """The mask that overlaps ``anchor`` most, if it holds ``min_share`` of it."""
    if anchor is None or not masks:
        return None
    total = int(anchor.sum())
    if total == 0:
        return None
    overlaps = [int((m & anchor).sum()) for m in masks]
    best = int(np.argmax(overlaps))
    if overlaps[best] == 0 or overlaps[best] < min_share * total:
        return None
    return masks[best]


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


_REFINERS: dict[str, object] = {}


def _load_plate_refiner(model_path: str):
    """One session per plate model file for the process (as :func:`_load_predictor`)."""
    key = str(Path(model_path).resolve())
    ref = _REFINERS.get(key)
    if ref is None:
        from ..ml.predictor import PlateRefiner
        ref = _REFINERS[key] = PlateRefiner(model_path)
    return ref


#: What a model without a card (or a card without a profile) does: the
#: route of Builder V1. A browsed custom model therefore behaves like it.
DEFAULT_PROFILE = {"regions": "classical", "plate": "pore_hull", "tube": "wall_or_hull",
                   "pore_split": "seeds", "cut_edge": "hull"}


def model_profile(model_name: Optional[str]) -> dict:
    """The detection profile declared in the model's card, over the defaults.

    A stored path whose file is gone is read as the bundled model of the same
    name. If there is none, the user's own list may hold a profile for it
    (:func:`phloemetry.paths.model_aliases`): no image can be analysed with a
    missing model, but a result of it can still be edited, and an edit asks
    whether the plate's cut end is looked for.
    """
    if not model_name:
        return dict(DEFAULT_PROFILE)
    try:
        from ..paths import current_model_path, model_aliases, model_card
        path = current_model_path(model_name)
        prof = model_card(path).get("profile") or {}
        if not prof and not Path(str(path)).exists():
            prof = dict(model_aliases().get("profiles", {}).get(Path(str(path)).parent.name) or {})
    except Exception:                       # noqa: BLE001
        prof = {}
    return dict(DEFAULT_PROFILE, **{k: v for k, v in prof.items() if v is not None})


def plate_model_for(model_name: Optional[str]) -> Optional[str]:
    """Path of the second-stage plate model the profile names, or None."""
    return _companion(model_name, model_profile(model_name).get("plate_model"))


def large_pore_model_for(model_name: Optional[str]) -> Optional[str]:
    """Path of the second pore network the profile names under "large_pores", or None."""
    spec = model_profile(model_name).get("large_pores")
    return _companion(model_name, spec.get("model")) if isinstance(spec, dict) else None


def region_model_for(model_name: Optional[str]) -> Optional[str]:
    """Path of the companion region model the profile names, or None.

    The name is looked up among the bundled models (hidden ones included, which
    is how "Arya 1 tube" is shipped); a path is accepted as is.
    """
    return _companion(model_name, model_profile(model_name).get("regions"))


def _companion(model_name: Optional[str], regions) -> Optional[str]:
    """A companion model named in a profile: a bundled model's name or an ``.onnx`` path."""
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
        from ..paths import current_model_path
        model = current_model_path(params.model_name)
        return ModelStrategy(model,
                             region_model=region_model_for(model),
                             plate_model=plate_model_for(model),
                             large_pore_model=large_pore_model_for(model),
                             profile=model_profile(model))
    return ClassicalStrategy()
