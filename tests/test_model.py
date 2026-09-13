"""Phase 3 model path: ONNX predictor + ModelStrategy (no torch needed).

A tiny hand-built ONNX graph stands in for a trained U-Net: it maps dark pixels to
high pore probability, which is enough to exercise the whole inference→instances→
result pipeline without training.
"""

import numpy as np
import pytest

from phloemetry.core import analyze_array
from phloemetry.core.calibration import calibration_from_um_per_px
from phloemetry.core.imageio import LoadedImage
from phloemetry.core.schema import AnalysisParams, DetectionStrategyName
from phloemetry.core.strategy import ModelStrategy
from phloemetry.ml.predictor import CallablePredictor, OnnxPredictor
from tests.fixtures.synthetic import make_synthetic_plate

onnx = pytest.importorskip("onnx")


def _build_dummy_onnx(path):
    """prob = sigmoid((30 - 255*x)/8): dark pixels -> high pore probability."""
    from onnx import TensorProto, helper
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 1, "H", "W"])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 1, "H", "W"])
    c1 = helper.make_tensor("c1", TensorProto.FLOAT, [], [-255.0 / 8.0])
    c2 = helper.make_tensor("c2", TensorProto.FLOAT, [], [30.0 / 8.0])
    g = helper.make_graph(
        [helper.make_node("Mul", ["x", "c1"], ["t1"]),
         helper.make_node("Add", ["t1", "c2"], ["t2"]),
         helper.make_node("Sigmoid", ["t2"], ["y"])],
        "porenet", [x], [y], [c1, c2])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
    m.ir_version = 9
    onnx.save(m, str(path))
    return str(path)


def _loaded():
    syn = make_synthetic_plate()
    return syn, LoadedImage(path="synthetic.tif", gray=syn.gray, sha1="0" * 40,
                            databar_height=syn.databar_height)


def _dark_predictor():
    return CallablePredictor(lambda g: 1.0 / (1.0 + np.exp((g.astype(np.float32) - 30.0) / 8.0)))


def test_callable_predictor_range():
    syn, _ = _loaded()
    prob = _dark_predictor().predict(syn.gray)
    assert prob.shape == syn.gray.shape
    assert prob.min() >= 0.0 and prob.max() <= 1.0


def test_model_strategy_with_callable():
    syn, loaded = _loaded()
    cal = calibration_from_um_per_px(syn.um_per_px)
    out = ModelStrategy(predictor=_dark_predictor()).detect(
        loaded.analysis_gray(), cal, AnalysisParams())
    assert len(out.tubes) == 1
    assert int(out.plates[0].pore_labels.max()) >= len(syn.pores) - 2


def test_onnx_predictor_and_full_pipeline(tmp_path):
    onnx_path = _build_dummy_onnx(tmp_path / "m.onnx")
    syn, loaded = _loaded()

    pred = OnnxPredictor(onnx_path)
    prob = pred.predict(syn.gray)
    assert prob.shape == syn.gray.shape and 0.0 <= prob.min() and prob.max() <= 1.0

    params = AnalysisParams()
    params.strategy = DetectionStrategyName.MODEL
    params.model_name = onnx_path
    result = analyze_array(loaded, calibration_from_um_per_px(syn.um_per_px), params)
    assert len(result.tubes) == 1
    assert abs(result.image_stats.count - len(syn.pores)) <= 2


def test_onnx_predictor_tiling(tmp_path):
    onnx_path = _build_dummy_onnx(tmp_path / "m.onnx")
    syn, _ = _loaded()
    # Force tiling by setting a small tile; result should match the whole-image run.
    whole = OnnxPredictor(onnx_path).predict(syn.gray)
    tiled = OnnxPredictor(onnx_path, tile=256, overlap=32).predict(syn.gray)
    assert np.allclose(whole, tiled, atol=1e-4)


def test_redetect_in_region_uses_model(tmp_path):
    """Tube-driven re-detection must use the model when the model strategy is set."""
    from phloemetry.core import detect_pores_in_region
    onnx_path = _build_dummy_onnx(tmp_path / "m.onnx")
    syn, loaded = _loaded()
    cal = calibration_from_um_per_px(syn.um_per_px)
    gray = loaded.analysis_gray()
    h, w = gray.shape
    poly = [(2, 2), (w - 2, 2), (w - 2, h - 2), (2, h - 2)]   # whole ROI

    params = AnalysisParams()
    params.strategy = DetectionStrategyName.MODEL
    params.model_name = onnx_path
    pores, _ = detect_pores_in_region(gray, poly, cal, params)
    # The dark-pixel model finds the synthetic pores inside the region.
    assert len(pores) >= len(syn.pores) - 2


def test_missing_model_raises():
    with pytest.raises(ValueError):
        ModelStrategy(model_name=None).detect(
            np.zeros((10, 10), np.uint8), calibration_from_um_per_px(0.02), AnalysisParams())


# --------------------------------------------------------------------------- #
# Inference at the training scale
# --------------------------------------------------------------------------- #
def test_fine_images_are_downscaled_to_the_training_scale_for_inference():
    """A 0.0096 um/px frame shows the network pores 3.7x larger than it knows.

    Inference must run on a resampled image; the probability map that comes
    back must still be full-resolution so downstream masks match the image.
    """
    import numpy as np
    from phloemetry.core.schema import AnalysisParams, Calibration, CalibrationSource
    from phloemetry.core.strategy import ModelStrategy

    class Spy:
        n_channels = 1
        def __init__(self):
            self.shapes = []
        def predict(self, g):
            self.shapes.append(g.shape)
            return np.zeros(g.shape, np.float32)

    spy = Spy()
    strat = ModelStrategy(predictor=spy, train_um_per_px=0.0358)
    gray = np.full((600, 900), 128, np.uint8)
    fine = Calibration(um_per_px_x=0.0096, um_per_px_y=0.0096,
                       source=CalibrationSource.MANUAL_ENTRY)
    strat.detect(gray, fine, AnalysisParams())
    assert spy.shapes[-1] == (161, 241)            # 600*0.268, 900*0.268

    native = Calibration(um_per_px_x=0.0358, um_per_px_y=0.0358,
                         source=CalibrationSource.MANUAL_ENTRY)
    strat.detect(gray, native, AnalysisParams())
    assert spy.shapes[-1] == (600, 900)            # within tolerance: untouched

    coarse = Calibration(um_per_px_x=0.08, um_per_px_y=0.08,
                         source=CalibrationSource.MANUAL_ENTRY)
    strat.detect(gray, coarse, AnalysisParams())
    assert spy.shapes[-1] == (600, 900)            # never upscaled


def test_model_without_a_card_runs_at_native_resolution(tmp_path):
    from phloemetry.core.schema import Calibration, CalibrationSource
    from phloemetry.core.strategy import ModelStrategy
    strat = ModelStrategy(model_name=str(tmp_path / "model.onnx"))
    assert strat.training_scale() is None
    cal = Calibration(um_per_px_x=0.001, um_per_px_y=0.001,
                      source=CalibrationSource.MANUAL_ENTRY)
    assert strat._inference_factor(cal) == 1.0


def test_bundled_model_card_declares_its_training_scale():
    import glob, json
    cards = glob.glob("phloemetry/models/*/model_card.json")
    assert cards
    for c in cards:
        v = json.load(open(c)).get("train_um_per_px")
        assert v and 0.01 < v < 0.1
