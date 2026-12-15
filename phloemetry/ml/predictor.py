"""Pore-probability predictors.

A *predictor* maps an 8-bit grayscale image to a per-pixel pore-foreground
probability in ``[0, 1]`` (same H×W). :class:`ModelStrategy` turns that map into
pore instances, exactly as the classical strategy turns a dark-blob mask into
instances — so the two paths stay swappable.

* :class:`OnnxPredictor` runs a trained fully-convolutional U-Net via ONNX Runtime
  (offline; the lightweight ``phloemetry[ml]`` extra). Large images are tiled with
  overlap to bound memory.
* :class:`CallablePredictor` wraps any Python function, used for tests and for
  plugging in a custom detector without ONNX.
* :class:`PlateRefiner` runs a second-stage plate model on one sieve tube.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Callable, Optional, Protocol

import numpy as np


class Predictor(Protocol):
    def predict(self, gray: np.ndarray) -> np.ndarray:
        """Return an H×W float32 pore-foreground probability map in [0, 1]."""
        ...


def _pad_to_multiple(arr: np.ndarray, m: int) -> tuple[np.ndarray, tuple[int, int]]:
    h, w = arr.shape[-2:]
    ph, pw = (-h) % m, (-w) % m
    if ph or pw:
        arr = np.pad(arr, ((0, 0), (0, 0), (0, ph), (0, pw)), mode="reflect")
    return arr, (h, w)


class CallablePredictor:
    """Wrap ``fn(gray) -> prob`` as a :class:`Predictor`."""

    def __init__(self, fn: Callable[[np.ndarray], np.ndarray]):
        self._fn = fn

    def predict(self, gray: np.ndarray) -> np.ndarray:
        prob = np.asarray(self._fn(gray), dtype=np.float32)
        return np.clip(prob, 0.0, 1.0)


class OnnxPredictor:
    """Run a U-Net ONNX model to produce per-pixel probability maps.

    The model takes input ``(1, 1, H, W)`` float32 in [0, 1] and outputs
    ``(1, C, H, W)`` logits or probabilities (sigmoid applied if it looks like
    logits). ``C`` is discovered from the model:

    * ``C == 1`` — the original pore-only model (Builder V1).
    * ``C == 3`` — the multi-region model, channel order
      ``[pore, plate, tube]``.

    :meth:`predict` always returns the pore channel as ``(H, W)`` so existing
    callers are unaffected; :meth:`predict_all` returns every channel as
    ``(C, H, W)`` for strategies that use the learned plate/tube.
    """

    #: Output-channel order of the multi-region model, mirrored from training.
    REGION_CHANNELS = ("pore", "plate", "tube")

    def __init__(self, model_path: str | Path, *, tile: int = 1024, overlap: int = 64,
                 providers: list[str] | None = None):
        try:
            import onnxruntime as ort
        except ImportError as e:  # pragma: no cover - environment dependent
            raise RuntimeError(
                "onnxruntime is required for model-based detection. Install it with "
                "`pip install 'phloemetry[ml]'`.") from e
        self.model_path = str(model_path)
        if not Path(self.model_path).exists():
            raise FileNotFoundError(f"Model file not found: {self.model_path}")
        # Batch scripts that run several analyses side by side can cap the
        # threads per session (PHLOEMETRY_ORT_THREADS); by default ONNX Runtime
        # takes every core, and three such processes on eight cores ran each
        # image three times slower than one alone. Unset means the default.
        opts = ort.SessionOptions()
        threads = os.environ.get("PHLOEMETRY_ORT_THREADS")
        if threads and threads.isdigit() and int(threads) > 0:
            opts.intra_op_num_threads = int(threads)
            opts.inter_op_num_threads = 1
            # Batch mode also gives back memory between images instead of
            # keeping an ever-growing arena: on an 8 GB machine that arena
            # was what pushed the run into swap.
            opts.enable_cpu_mem_arena = False
        self._sess = ort.InferenceSession(
            self.model_path, opts, providers=providers or ["CPUExecutionProvider"])
        self._input = self._sess.get_inputs()[0].name
        # Output channel count from the model's declared shape (static in export).
        out_shape = self._sess.get_outputs()[0].shape
        self.n_channels = int(out_shape[1]) if len(out_shape) >= 2 and isinstance(
            out_shape[1], int) else 1
        self.tile = int(tile)
        self.overlap = int(overlap)

    def _run(self, chip: np.ndarray) -> np.ndarray:
        """Run one padded chip ``(1,1,h,w)`` float32; return probs ``(C,h,w)``."""
        padded, (h, w) = _pad_to_multiple(chip, 16)
        out = self._sess.run(None, {self._input: padded})[0]
        out = np.asarray(out)[0, :, :h, :w].astype(np.float32)      # (C, h, w)
        if out.min() < 0.0 or out.max() > 1.0:          # logits -> sigmoid
            out = 1.0 / (1.0 + np.exp(-out))
        return out

    def predict_all(self, gray: np.ndarray) -> np.ndarray:
        """Return every output channel as a ``(C, H, W)`` float32 map in [0, 1]."""
        g = gray.astype(np.float32) / 255.0
        h, w = g.shape
        if max(h, w) <= self.tile:
            return self._run(g[None, None])
        # Tiled inference with overlap; average the overlapping predictions.
        c = self.n_channels
        prob = np.zeros((c, h, w), np.float32)
        weight = np.zeros((h, w), np.float32)
        step = self.tile - self.overlap
        for y0 in range(0, h, step):
            for x0 in range(0, w, step):
                y1, x1 = min(y0 + self.tile, h), min(x0 + self.tile, w)
                chip = g[y0:y1, x0:x1][None, None]
                prob[:, y0:y1, x0:x1] += self._run(chip)
                weight[y0:y1, x0:x1] += 1.0
        return prob / np.maximum(weight, 1e-6)[None]

    def predict(self, gray: np.ndarray) -> np.ndarray:
        """Return the pore-foreground probability as ``(H, W)`` (channel 0)."""
        return self.predict_all(gray)[0]


class PlateRefiner:
    """Run a second-stage plate model: the plate of one sieve tube at a time.

    The whole-frame region model marks the plate without knowing where the
    pores are. This model is given one tube: a square crop around it,
    resampled to the model's input size, with three channels
    ``[image, pore probability, tube mask]``, and returns the probability that
    a pixel is freely observable porous plate ("Arya 1 plate"; see
    ``docs/ML.md``). The crop geometry is part of the model:
    ``scripts/train_plate_refiner.py`` cuts its training crops with
    :meth:`square` and the same margin.
    """

    #: Crop side over the longer side of the tube's bounding box.
    MARGIN = 1.25

    def __init__(self, model_path: str | Path, *, providers: list[str] | None = None):
        try:
            import onnxruntime as ort
        except ImportError as e:  # pragma: no cover - environment dependent
            raise RuntimeError(
                "onnxruntime is required for model-based detection. Install it with "
                "`pip install 'phloemetry[ml]'`.") from e
        self.model_path = str(model_path)
        if not Path(self.model_path).exists():
            raise FileNotFoundError(f"Model file not found: {self.model_path}")
        self._sess = ort.InferenceSession(
            self.model_path, providers=providers or ["CPUExecutionProvider"])
        inp = self._sess.get_inputs()[0]
        self._input = inp.name
        side = inp.shape[2] if len(inp.shape) == 4 else None
        self.size = int(side) if isinstance(side, int) else 320

    @classmethod
    def square(cls, tube: np.ndarray) -> Optional[tuple[float, float, float]]:
        """Centre ``(x, y)`` and side of the crop for a tube mask, or None if empty."""
        ys, xs = np.nonzero(tube)
        if ys.size == 0:
            return None
        x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        return (x0 + x1) / 2.0, (y0 + y1) / 2.0, cls.MARGIN * float(max(x1 - x0, y1 - y0))

    def _matrix(self, cx: float, cy: float, side: float) -> np.ndarray:
        """Affine map taking the crop square onto the model's input."""
        s = self.size / side
        return np.array([[s, 0.0, self.size / 2.0 - s * cx],
                         [0.0, s, self.size / 2.0 - s * cy]], np.float64)

    def predict(self, gray: np.ndarray, pore_prob: np.ndarray, tube: np.ndarray) -> Optional[np.ndarray]:
        """Plate probability ``(H, W)`` float32 for the tube ``tube``; zero outside its crop."""
        import cv2
        sq = self.square(tube)
        if sq is None:
            return None
        m = self._matrix(*sq)
        n = (self.size, self.size)
        shrink = self.size < sq[2]
        g = cv2.warpAffine(np.ascontiguousarray(gray), m, n,
                           flags=cv2.INTER_AREA if shrink else cv2.INTER_LINEAR)
        p = cv2.warpAffine(np.ascontiguousarray(np.clip(pore_prob, 0.0, 1.0), dtype=np.float32), m, n,
                           flags=cv2.INTER_AREA if shrink else cv2.INTER_LINEAR)
        t = cv2.warpAffine(tube.astype(np.uint8), m, n, flags=cv2.INTER_NEAREST)
        x = np.stack([g.astype(np.float32) / 255.0, p, t.astype(np.float32)])[None]
        out = np.asarray(self._sess.run(None, {self._input: x})[0])[0, 0].astype(np.float32)
        if out.min() < 0.0 or out.max() > 1.0:          # logits -> sigmoid
            out = 1.0 / (1.0 + np.exp(-out))
        h, w = gray.shape[:2]
        return cv2.warpAffine(out, m, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                              borderValue=0)
