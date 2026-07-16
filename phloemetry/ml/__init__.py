"""Phase 3 machine-learning: a trainable pore-segmentation model.

Runtime inference uses **ONNX Runtime** (the lightweight ``phloemetry[ml]`` extra),
so the shipped desktop app stays lean and fully offline. Model *training* uses
PyTorch (the developer-only ``phloemetry[train]`` extra) and is not needed to run
a trained model.

Only :mod:`phloemetry.ml.predictor` is imported here — it lazy-imports
onnxruntime so importing the package never requires torch.
"""

from .predictor import CallablePredictor, OnnxPredictor, Predictor

__all__ = ["Predictor", "OnnxPredictor", "CallablePredictor"]
