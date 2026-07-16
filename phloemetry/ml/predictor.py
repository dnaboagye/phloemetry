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
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Protocol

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
    """Run a U-Net ONNX model to produce a pore-probability map.

    The model is expected to take input ``(1, 1, H, W)`` float32 in [0, 1] and
    output ``(1, 1, H, W)`` logits or probabilities. If the output looks like
    logits (values outside [0, 1]), a sigmoid is applied.
    """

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
        self._sess = ort.InferenceSession(
            self.model_path, providers=providers or ["CPUExecutionProvider"])
        self._input = self._sess.get_inputs()[0].name
        self.tile = int(tile)
        self.overlap = int(overlap)

    def _run(self, chip: np.ndarray) -> np.ndarray:
        """Run one padded chip ``(1,1,h,w)`` float32; return prob ``(h,w)``."""
        padded, (h, w) = _pad_to_multiple(chip, 16)
        out = self._sess.run(None, {self._input: padded})[0]
        out = np.asarray(out)[0, 0, :h, :w].astype(np.float32)
        if out.min() < 0.0 or out.max() > 1.0:          # logits -> sigmoid
            out = 1.0 / (1.0 + np.exp(-out))
        return out

    def predict(self, gray: np.ndarray) -> np.ndarray:
        g = gray.astype(np.float32) / 255.0
        h, w = g.shape
        if max(h, w) <= self.tile:
            return self._run(g[None, None])
        # Tiled inference with overlap; average the overlapping predictions.
        prob = np.zeros((h, w), np.float32)
        weight = np.zeros((h, w), np.float32)
        step = self.tile - self.overlap
        for y0 in range(0, h, step):
            for x0 in range(0, w, step):
                y1, x1 = min(y0 + self.tile, h), min(x0 + self.tile, w)
                chip = g[y0:y1, x0:x1][None, None]
                prob[y0:y1, x0:x1] += self._run(chip)
                weight[y0:y1, x0:x1] += 1.0
        return prob / np.maximum(weight, 1e-6)
