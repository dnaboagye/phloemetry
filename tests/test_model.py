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


# --------------------------------------------------------------------------- #
# Tube choice and the companion region model
# --------------------------------------------------------------------------- #
def _blob(shape, cx, cy, r):
    import numpy as np
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    return (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r


def test_choose_tube_prefers_a_closed_wall_cell_that_holds_the_learned_plate(monkeypatch):
    import numpy as np
    from phloemetry.core import segmentation
    from phloemetry.core.schema import AnalysisParams, Calibration, CalibrationSource
    from phloemetry.core.strategy import ModelStrategy
    shape = (300, 300)
    wall_cell = _blob(shape, 150, 150, 120)
    monkeypatch.setattr(segmentation, "find_tube_cell_ex", lambda *a, **k: (wall_cell, "wall_cell"))
    plate = _blob(shape, 150, 150, 60)
    learned_tube = _blob(shape, 150, 150, 80)           # under-sized learned tube
    cal = Calibration(um_per_px_x=0.05, um_per_px_y=0.05, source=CalibrationSource.MANUAL_ENTRY)
    out = ModelStrategy.choose_tube(np.zeros(shape, np.uint8), learned_tube, plate, plate, cal, AnalysisParams())
    assert out.sum() == wall_cell.sum()


def test_choose_tube_rejects_a_wall_cell_that_misses_the_plate(monkeypatch):
    """A neighbouring cell also reads as a closed wall cell; it must not win."""
    import numpy as np
    from phloemetry.core import segmentation
    from phloemetry.core.schema import AnalysisParams, Calibration, CalibrationSource
    from phloemetry.core.strategy import ModelStrategy
    shape = (300, 300)
    wrong_cell = _blob(shape, 60, 60, 50)
    monkeypatch.setattr(segmentation, "find_tube_cell_ex", lambda *a, **k: (wrong_cell, "wall_cell"))
    plate = _blob(shape, 200, 200, 40)
    learned_tube = _blob(shape, 200, 200, 70)
    cal = Calibration(um_per_px_x=0.05, um_per_px_y=0.05, source=CalibrationSource.MANUAL_ENTRY)
    out = ModelStrategy.choose_tube(np.zeros(shape, np.uint8), learned_tube, plate, plate, cal, AnalysisParams())
    # Falls through to the hull of the learned tube (+plate), which is convex
    # and at least as large as the learned tube.
    assert out.sum() >= learned_tube.sum() and (out & wrong_cell).sum() < 0.05 * wrong_cell.sum()


def test_choose_tube_hulls_the_learned_tube_when_no_wall_cell(monkeypatch):
    import numpy as np
    import cv2
    from phloemetry.core import segmentation
    from phloemetry.core.schema import AnalysisParams, Calibration, CalibrationSource
    from phloemetry.core.strategy import ModelStrategy
    shape = (300, 300)
    monkeypatch.setattr(segmentation, "find_tube_cell_ex", lambda *a, **k: (_blob(shape, 150, 150, 30), "field_hull"))
    # A ragged learned tube: a disc with a bite out of it.
    learned_tube = _blob(shape, 150, 150, 90) & ~_blob(shape, 230, 150, 50)
    plate = _blob(shape, 150, 150, 50)
    cal = Calibration(um_per_px_x=0.05, um_per_px_y=0.05, source=CalibrationSource.MANUAL_ENTRY)
    out = ModelStrategy.choose_tube(np.zeros(shape, np.uint8), learned_tube, plate, plate, cal, AnalysisParams())
    cnts, _ = cv2.findContours(out.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c = max(cnts, key=cv2.contourArea)
    assert cv2.contourArea(c) / cv2.contourArea(cv2.convexHull(c)) > 0.98      # convex
    assert out.sum() > learned_tube.sum()                                       # the bite is filled


def test_model_profiles_v2_borrows_v21_regions_and_v1_is_classical():
    """The cards decide: v2 names v2.1 as its region companion, v1 names none,
    and v2.1 itself is shipped hidden (it only serves v2)."""
    from phloemetry.core.strategy import get_strategy, model_profile, region_model_for
    from phloemetry.core.schema import AnalysisParams, DetectionStrategyName
    from phloemetry.paths import bundled_models, bundled_model_path
    listed = [m["name"] for m in bundled_models()]
    assert listed == ["Desmond_unet_v1", "Desmond_unet_v2"]
    assert "Desmond_unet_v2.1" in [m["name"] for m in bundled_models(include_hidden=True)]
    v1, v2 = bundled_model_path("Desmond_unet_v1"), bundled_model_path("Desmond_unet_v2")
    assert region_model_for(v2).endswith("Desmond_unet_v2.1/model.onnx")
    assert region_model_for(v1) is None
    assert region_model_for(bundled_model_path("Desmond_unet_v2.1")) is None
    assert model_profile(v1)["regions"] == "classical"
    assert model_profile(v2)["plate"] == "pore_hull"
    p = AnalysisParams(strategy=DetectionStrategyName.MODEL, model_name=v1)
    assert not get_strategy(p).uses_region_model()
    p = AnalysisParams(strategy=DetectionStrategyName.MODEL, model_name=v2)
    assert get_strategy(p).uses_region_model()


def test_learned_plate_is_only_an_anchor_the_plate_is_the_hull_of_pores():
    """A 3-channel model's plate channel is not the plate: the plate is the
    convex hull of the pores clipped to the tube, and lies inside the tube."""
    import cv2
    import numpy as np
    from phloemetry.core.schema import AnalysisParams, Calibration, CalibrationSource
    from phloemetry.core.strategy import ModelStrategy
    shape = (240, 240)
    yy, xx = np.mgrid[0:240, 0:240]
    tube = ((xx - 120) ** 2 + (yy - 120) ** 2 <= 100 ** 2).astype(np.float32)
    pores = np.zeros(shape, np.float32)
    for cx, cy in ((90, 90), (150, 90), (90, 150), (150, 150), (120, 120)):
        pores[(xx - cx) ** 2 + (yy - cy) ** 2 <= 8 ** 2] = 1.0
    # A wrong plate channel: a wide band sticking out of the tube.
    plate = ((yy >= 60) & (yy <= 180)).astype(np.float32)
    class Three:
        n_channels = 3
        def predict_all(self, g): return np.stack([pores, plate, tube])
    cal = Calibration(um_per_px_x=0.05, um_per_px_y=0.05, source=CalibrationSource.MANUAL_ENTRY)
    out = ModelStrategy(predictor=Three()).detect(np.full(shape, 120, np.uint8), cal, AnalysisParams())
    assert out.plates
    det = out.plates[0]
    assert not (det.plate_mask & ~det.tube_mask).any()            # plate inside tube
    assert det.plate_mask.sum() < 0.5 * plate.sum()               # not the learned band
    cnts, _ = cv2.findContours(det.plate_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c = max(cnts, key=cv2.contourArea)
    assert cv2.contourArea(c) / cv2.contourArea(cv2.convexHull(c)) > 0.98
    assert not ((det.pore_labels > 0) & ~det.plate_mask).any()    # pores inside plate


def test_pore_only_model_skips_the_oversplit_merge_but_multichannel_keeps_it(monkeypatch):
    """Per-model switch: v1's rejoin was net-negative on the reviewed pores."""
    import numpy as np
    from phloemetry.core import pores as pore_ops
    from phloemetry.core.schema import AnalysisParams, Calibration, CalibrationSource
    from phloemetry.core.strategy import ModelStrategy
    seen = []
    real = pore_ops.pores_from_probability
    def spy(prob, region, cal, params):
        seen.append(params.merge_oversplit); return real(prob, region, cal, params)
    monkeypatch.setattr(pore_ops, "pores_from_probability", spy)
    shape = (200, 200)
    yy, xx = np.mgrid[0:200, 0:200]
    disc = ((xx - 100) ** 2 + (yy - 100) ** 2 <= 60 ** 2).astype(np.float32)
    class One:
        n_channels = 1
        def predict(self, g): return disc
    class Three:
        n_channels = 3
        def predict_all(self, g): return np.stack([disc, disc, disc])
    cal = Calibration(um_per_px_x=0.05, um_per_px_y=0.05, source=CalibrationSource.MANUAL_ENTRY)
    gray = np.full(shape, 120, np.uint8)
    # v1 as shipped: pore-only primary with the multi-region model as its
    # companion for plate and tube (a flat synthetic image gives the classical
    # fallback no tube to find, so the companion is also what lets the pore
    # step run at all).
    ModelStrategy(predictor=One(), region_predictor=Three()).detect(gray, cal, AnalysisParams())
    ModelStrategy(predictor=Three()).detect(gray, cal, AnalysisParams())
    assert seen == [False, True]


def test_pore_probability_runs_at_training_scale_and_returns_full_resolution():
    """The redraw routes share this with the analysis: on an image finer than
    the training scale the network sees the downscaled frame, and the map
    comes back at the image's own size."""
    import numpy as np
    from phloemetry.core.schema import Calibration, CalibrationSource
    from phloemetry.core.strategy import ModelStrategy
    seen = []
    class Spy:
        n_channels = 1
        def predict(self, g):
            seen.append(g.shape); return np.zeros(g.shape, np.float32)
    strat = ModelStrategy(predictor=Spy(), train_um_per_px=0.0358)
    fine = Calibration(um_per_px_x=0.0096, um_per_px_y=0.0096, source=CalibrationSource.MANUAL_ENTRY)
    prob = strat.pore_probability(np.zeros((400, 600), np.uint8), fine)
    assert prob.shape == (400, 600)
    assert seen[-1][0] < 200 and seen[-1][1] < 300          # ran ~0.27x
    coarse = Calibration(um_per_px_x=0.04, um_per_px_y=0.04, source=CalibrationSource.MANUAL_ENTRY)
    strat.pore_probability(np.zeros((400, 600), np.uint8), coarse)
    assert seen[-1] == (400, 600)                            # not upscaled
