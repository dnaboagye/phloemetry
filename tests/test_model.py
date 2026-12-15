"""The model route: ONNX predictor + ModelStrategy (no torch needed).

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
        card = json.load(open(c))
        if card.get("role") == "plate":
            # The per-tube plate model has no pixel size: its crop is scaled to
            # the tube. It states the crop instead.
            assert card["crop_px"] == 320 and card["crop_margin"] == 1.25
            continue
        v = card.get("train_um_per_px")
        # Pore networks run near the native pixel size; a whole-frame region
        # model (output_channels without "pore") runs several times coarser.
        coarse = "pore" not in card.get("output_channels", ["pore"])
        assert v and (0.08 < v < 0.3 if coarse else 0.01 < v < 0.1)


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


def test_model_profiles_arya_borrows_its_tube_model_and_builder_is_classical():
    """The cards decide: Arya 1 names "Arya 1 tube" as its region companion,
    Builder V1 names none, and the companions are shipped hidden."""
    from phloemetry.core.strategy import get_strategy, model_profile, region_model_for
    from phloemetry.core.schema import AnalysisParams, DetectionStrategyName
    from phloemetry.paths import bundled_models, bundled_model_path
    listed = [m["name"] for m in bundled_models()]
    assert listed == ["Builder V1", "Arya 1", "Builder V2"]   # the menu order; the first is the default
    hidden = [m["name"] for m in bundled_models(include_hidden=True)]
    assert sorted(hidden) == ["Arya 1", "Arya 1 plate", "Arya 1 tube", "Builder V1", "Builder V2",
                              "Builder V2 large pores", "Builder V2 plate", "Builder V2 tube"]
    v1, arya = bundled_model_path("Builder V1"), bundled_model_path("Arya 1")
    assert region_model_for(arya).endswith("Arya 1 tube/model.onnx")
    assert region_model_for(v1) is None
    assert region_model_for(bundled_model_path("Arya 1 tube")) is None
    assert model_profile(v1)["regions"] == "classical"
    assert model_profile(v1)["plate"] == "pore_hull"
    p = AnalysisParams(strategy=DetectionStrategyName.MODEL, model_name=v1)
    assert not get_strategy(p).uses_region_model()
    p = AnalysisParams(strategy=DetectionStrategyName.MODEL, model_name=arya)
    assert get_strategy(p).uses_region_model()


def test_stored_model_paths_and_the_users_own_names(tmp_path, monkeypatch):
    """A result holds the full path of its model. The path goes stale when the
    app moves, and the model may be under another name or gone by then."""
    import json
    from phloemetry.core import appconfig
    from phloemetry.core.pipeline import looks_for_cut_ends
    from phloemetry.core.schema import AnalysisParams, DetectionStrategyName
    from phloemetry.core.strategy import DEFAULT_PROFILE, get_strategy, model_profile
    from phloemetry.paths import (bundled_model_path, bundled_models, current_model_path,
                                  model_aliases, model_label)
    monkeypatch.setattr(appconfig, "CONFIG_DIR", tmp_path / "config")
    assert model_aliases() == {}
    arya = bundled_model_path("Arya 1")
    assert {m["name"] for m in bundled_models()} == {"Builder V1", "Arya 1", "Builder V2"}

    # a path stored by another copy of the app is read as this copy's model
    stale = "/Applications/Elsewhere.app/phloemetry/models/Arya 1/model.onnx"
    assert current_model_path(stale) == arya
    assert current_model_path(arya) == arya and current_model_path(None) is None
    assert model_profile(stale) == model_profile(arya)
    p = AnalysisParams(strategy=DetectionStrategyName.MODEL, model_name=stale)
    assert get_strategy(p).model_name == arya and get_strategy(p).uses_region_model()
    # a loose file that exists is left alone; one that does not is reported as given
    loose = tmp_path / "mine.onnx"
    loose.write_bytes(b"")
    assert current_model_path(str(loose)) == str(loose)
    assert current_model_path("/nowhere/mine.onnx") == "/nowhere/mine.onnx"
    assert model_label(arya) == "Arya 1" and model_label(str(loose)) == "mine"

    # a name no bundled model has means nothing until the user's file explains it
    other = "/Applications/Elsewhere.app/phloemetry/models/My name for it/model.onnx"
    gone = "/Applications/Elsewhere.app/phloemetry/models/My old model/model.onnx"
    assert bundled_model_path("My name for it") is None
    assert model_profile(gone) == DEFAULT_PROFILE
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "models.json").write_text(json.dumps({
        "names": {"My name for it": "Arya 1", "Builder V1": "Arya 1", "Bad": 3},
        "profiles": {"My old model": {"tube": "learned", "cut_edge": "trace"}}}), encoding="utf-8")
    assert bundled_model_path("My name for it") == arya and current_model_path(other) == arya
    assert bundled_model_path("Builder V1") != arya             # a bundled name is never redirected
    assert bundled_model_path("Bad") is None
    # a result of a missing model keeps what an edit needs to know
    assert current_model_path(gone) == gone and model_label(gone) == "My old model"
    assert model_profile(gone)["cut_edge"] == "trace" and model_profile(gone)["tube"] == "learned"
    params = AnalysisParams(strategy=DetectionStrategyName.MODEL, model_name=gone)
    assert looks_for_cut_ends(params) and get_strategy(params).follows_cut_edge(params)
    # a damaged file is ignored
    (tmp_path / "config" / "models.json").write_text("[1, 2", encoding="utf-8")
    assert model_aliases() == {} and bundled_model_path("My name for it") is None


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
    """Per-model switch: the pore-only model's rejoin undoes correct splits."""
    import numpy as np
    from phloemetry.core import pores as pore_ops
    from phloemetry.core.schema import AnalysisParams, Calibration, CalibrationSource
    from phloemetry.core.strategy import ModelStrategy
    seen = []
    real = pore_ops.pores_and_params_from_probability
    def spy(prob, region, cal, params):
        seen.append(params.merge_oversplit); return real(prob, region, cal, params)
    monkeypatch.setattr(pore_ops, "pores_and_params_from_probability", spy)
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
    # a pore-only primary with a multi-region model as its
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


# --------------------------------------------------------------------------- #
# Whole-frame region model (plate + tube) and the "learned" tube profile
# --------------------------------------------------------------------------- #
def _two_tube_scene():
    """Two sieve tubes side by side; the pores are in the right-hand one."""
    import numpy as np
    shape = (240, 400)
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    left = (xx - 100) ** 2 + (yy - 120) ** 2 <= 70 ** 2
    right = (xx - 290) ** 2 + (yy - 120) ** 2 <= 80 ** 2
    pores = np.zeros(shape, np.float32)
    for cx, cy in ((260, 100), (320, 100), (260, 150), (320, 150), (290, 125)):
        pores[(xx - cx) ** 2 + (yy - cy) ** 2 <= 8 ** 2] = 1.0
    plate = (xx - 290) ** 2 + (yy - 125) ** 2 <= 50 ** 2
    return shape, left, right, pores, plate


def _two_tube_gray():
    """A grey frame for the scene above: thin bright walls around both tubes,
    so the wall threshold has two classes and the pore field is not cut away."""
    import cv2
    import numpy as np
    gray = np.full((240, 400), 90, np.uint8)
    cv2.circle(gray, (100, 120), 72, 220, 3)
    cv2.circle(gray, (290, 120), 82, 220, 3)
    return gray


def test_select_region_component_keeps_the_part_that_holds_the_anchor():
    import numpy as np
    from phloemetry.core import segmentation
    from phloemetry.core.schema import Calibration, CalibrationSource
    shape, left, right, pores, _ = _two_tube_scene()
    cal = Calibration(um_per_px_x=0.1, um_per_px_y=0.1, source=CalibrationSource.MANUAL_ENTRY)
    both = left | right
    picked = segmentation.select_region_component(both, pores > 0, cal)
    assert (picked & right).sum() > 0.95 * right.sum() and not (picked & left).any()
    # With nothing to anchor on, the largest part is taken.
    assert (segmentation.select_region_component(both, None, cal) & right).any()
    assert segmentation.select_region_component(np.zeros(shape, bool), None, cal) is None
    # A mask that misses the anchor is refused when a share is required.
    assert segmentation.select_region_component(left, pores > 0, cal,
                                                min_anchor_share=0.5) is None
    assert segmentation.select_region_component(left, pores > 0, cal) is not None


def test_learned_tube_profile_falls_back_to_the_pore_field_when_the_mask_misses_it():
    """If the region model marks only another cell, that cell is not taken as
    the tube: the tube is built from the pore field instead."""
    import numpy as np
    from phloemetry.core.schema import AnalysisParams, Calibration, CalibrationSource
    from phloemetry.core.strategy import ModelStrategy
    shape, left, right, pores, plate = _two_tube_scene()

    class Pores:
        n_channels = 1
        def predict(self, g): return pores

    class WrongCell:
        n_channels = 2
        def predict_all(self, g):
            return np.stack([np.zeros(shape, np.float32), left.astype(np.float32)])

    cal = Calibration(um_per_px_x=0.1, um_per_px_y=0.1, source=CalibrationSource.MANUAL_ENTRY)
    strat = ModelStrategy(predictor=Pores(), region_predictor=WrongCell(),
                          region_channels=("plate", "tube"),
                          profile={"regions": "x", "plate": "pore_hull", "tube": "learned"})
    det = strat.detect(_two_tube_gray(), cal, AnalysisParams()).plates[0]
    assert not (det.tube_mask & left).any()
    assert (det.tube_mask & (pores > 0)).sum() == (pores > 0).sum()
    assert det.pore_labels.max() == 5


def test_region_channels_are_looked_up_by_name():
    from phloemetry.core.strategy import ModelStrategy
    assert ModelStrategy(region_channels=("plate", "tube")).region_channel_indices(2) == (0, 1)
    assert ModelStrategy(region_channels=("tube", "plate")).region_channel_indices(2) == (1, 0)
    # No names: the older three-channel layout [pore, plate, tube].
    assert ModelStrategy().region_channel_indices(3) == (1, 2)
    assert ModelStrategy(region_channels=("pore", "plate")).region_channel_indices(2) is None


def test_learned_tube_profile_takes_the_tube_holding_the_pores_not_a_hull_of_both():
    """A whole-frame region model marks both tubes in view. The 'learned' tube
    profile keeps the one with the pore field; the older rule would hull them."""
    import numpy as np
    from phloemetry.core.schema import AnalysisParams, Calibration, CalibrationSource
    from phloemetry.core.strategy import ModelStrategy
    shape, left, right, pores, plate = _two_tube_scene()

    class Pores:
        n_channels = 1
        def predict(self, g): return pores

    class Regions:                                  # [plate, tube], as its card says
        n_channels = 2
        def predict_all(self, g):
            return np.stack([plate.astype(np.float32), (left | right).astype(np.float32)])

    cal = Calibration(um_per_px_x=0.1, um_per_px_y=0.1, source=CalibrationSource.MANUAL_ENTRY)
    gray = _two_tube_gray()
    strat = ModelStrategy(predictor=Pores(), region_predictor=Regions(),
                          region_channels=("plate", "tube"),
                          profile={"regions": "x", "plate": "pore_hull", "tube": "learned"})
    det = strat.detect(gray, cal, AnalysisParams()).plates[0]
    assert not (det.tube_mask & left).any()
    assert (det.tube_mask & right).sum() > 0.95 * right.sum()
    assert not (det.plate_mask & ~det.tube_mask).any()
    assert det.pore_labels.max() == 5


def test_context_unet_and_region_trainer_export_a_two_channel_model(tmp_path):
    """The whole-frame trainer writes an ONNX model the app can load, with the
    channel names, pixel size and a test score in its card."""
    pytest.importorskip("torch")
    import cv2
    import json
    import numpy as np
    from phloemetry.ml.train import REGION_CHANNELS, select_tube_component, train_region_model
    ds = tmp_path / "ds"
    for sub in ("images", "masks/plate", "masks/tube"):
        (ds / sub).mkdir(parents=True)
    rng = np.random.default_rng(0)
    names = []
    for i in range(6):
        img = rng.integers(60, 90, (64, 80), dtype=np.uint8)
        tube = np.zeros((64, 80), np.uint8); cv2.circle(tube, (30 + 3 * i, 32), 20, 255, -1)
        plate = np.zeros((64, 80), np.uint8); cv2.circle(plate, (30 + 3 * i, 32), 12, 255, -1)
        img[tube > 0] = 160
        cv2.imwrite(str(ds / "images" / f"im{i}.png"), img)
        cv2.imwrite(str(ds / "masks/plate" / f"im{i}.png"), plate)
        cv2.imwrite(str(ds / "masks/tube" / f"im{i}.png"), tube)
        names.append(f"im{i}.png")
    (ds / "splits.json").write_text(json.dumps(
        {"train": names[:4], "val": names[4:5], "test": names[5:]}))
    (ds / "dataset_stats.json").write_text(json.dumps({"train_um_per_px": 0.12}))
    card = train_region_model(ds, tmp_path / "m", epochs=2, canvas=64, base=4, batch_size=2)
    assert card["output_channels"] == list(REGION_CHANNELS) == ["plate", "tube"]
    assert card["train_um_per_px"] == 0.12 and card["listed"] is False
    assert card["test"]["n"] == 1 and 0.0 <= card["test"]["tube_iou_mean"] <= 1.0
    pred = OnnxPredictor(tmp_path / "m" / "model.onnx")
    assert pred.n_channels == 2
    out = pred.predict_all(np.full((50, 70), 100, np.uint8))        # padded to 16 inside
    assert out.shape == (2, 50, 70)
    # Component selection: the part holding the plate wins over a larger stray part.
    tube = np.zeros((40, 80), bool); tube[5:35, 5:30] = True; tube[10:30, 50:60] = True
    plate = np.zeros((40, 80), bool); plate[15:25, 52:58] = True
    assert not select_tube_component(tube, plate)[:, :40].any()


def test_arya_takes_its_tube_from_the_whole_frame_region_model():
    """Arya 1 is Builder V1's pore network with "Arya 1 tube" (plate + tube,
    whole frame) for the regions and the 'learned' tube; Builder V1 keeps the
    wall-cell-or-hull rule."""
    import json
    from phloemetry.core.schema import AnalysisParams, DetectionStrategyName
    from phloemetry.core.strategy import get_strategy, model_profile, region_model_for
    from phloemetry.paths import bundled_model_path, model_card
    v1, arya = bundled_model_path("Builder V1"), bundled_model_path("Arya 1")
    assert model_profile(arya)["regions"] == "Arya 1 tube" and model_profile(arya)["tube"] == "learned"
    assert model_profile(v1)["tube"] == "wall_or_hull"
    region = region_model_for(arya)
    assert region.endswith("Arya 1 tube/model.onnx")
    card = model_card(region)
    assert card["output_channels"] == ["plate", "tube"] and card["listed"] is False
    strat = get_strategy(AnalysisParams(strategy=DetectionStrategyName.MODEL, model_name=arya))
    assert strat.uses_region_model() and strat.region_channel_indices(2) == (0, 1)
    # Same pore weights as Builder V1, so pore detection is unchanged by the bundle.
    assert open(v1, "rb").read() == open(arya, "rb").read()


# --- Separating touching pores on the model route: the waist rule ---------------

def _split_cal():
    from phloemetry.core.schema import Calibration, CalibrationSource
    return Calibration(um_per_px_x=0.0358, um_per_px_y=0.0358, source=CalibrationSource.MANUAL_ENTRY)


def _ellipse(shape, cx, cy, a, b, angle=0.0):
    import numpy as np
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]].astype(np.float32)
    c, s = np.cos(angle), np.sin(angle)
    u = (xx - cx) * c + (yy - cy) * s
    v = -(xx - cx) * s + (yy - cy) * c
    return (u / a) ** 2 + (v / b) ** 2 <= 1.0


def _count(prob, rule):
    import numpy as np
    from phloemetry.core import pores as pore_ops
    from phloemetry.core.schema import PoreParams
    pp = PoreParams(merge_oversplit=False, split_rule=rule)
    lab = pore_ops.pores_from_probability(prob.astype(np.float32), np.ones(prob.shape, bool), _split_cal(), pp)
    return int(lab.max()), lab


def test_waist_rule_keeps_large_and_elongated_pores_whole():
    """A plate of round pores with one large pore and one long pore, as on an
    older or tilted plate. The waist rule returns one label for each."""
    import numpy as np
    shape = (260, 420)
    prob = np.zeros(shape, bool)
    for i in range(6):                                   # typical pores, radius 10 px
        prob |= _ellipse(shape, 30 + 32 * i, 30, 10, 10)
    prob |= _ellipse(shape, 90, 150, 34, 30)             # large pore
    prob |= _ellipse(shape, 290, 150, 60, 11, angle=0.5)  # elongated pore
    n_waist, lab = _count(prob, "waist")
    assert n_waist == 8
    assert len(np.unique(lab[_ellipse(shape, 90, 150, 30, 26)])) == 1
    assert len(np.unique(lab[_ellipse(shape, 290, 150, 55, 8, angle=0.5)])) == 1


def test_waist_rule_separates_pores_that_meet_at_a_waist():
    import numpy as np
    shape = (120, 200)
    two = _ellipse(shape, 70, 60, 22, 22) | _ellipse(shape, 110, 60, 22, 22)   # waist 0.42 of the width
    n, lab = _count(two, "waist")
    assert n == 2
    assert lab[60, 60] != lab[60, 120]
    peanut = _ellipse(shape, 80, 60, 22, 22) | _ellipse(shape, 100, 60, 22, 22)  # waist 0.89: one pore
    assert _count(peanut, "waist")[0] == 1


def test_waist_rule_is_a_ratio_so_pore_size_does_not_matter():
    shape = (400, 700)
    for r in (8, 16, 40):                                # waist 0.31 of the width at every size
        two = _ellipse(shape, 200, 200, r, r) | _ellipse(shape, 200 + round(1.9 * r), 200, r, r)
        assert _count(two, "waist")[0] == 2, r
        one = _ellipse(shape, 200, 200, 2.6 * r, r)
        assert _count(one, "waist")[0] == 1, r


def test_waist_rule_fills_pinholes_and_drops_slivers():
    import numpy as np
    shape = (140, 200)
    pore = _ellipse(shape, 60, 70, 26, 22)
    prob = pore.copy()
    for x, y in ((50, 62), (58, 75), (70, 66), (66, 80), (48, 74)):   # specks
        prob[y, x] = False
    prob[20, 120:160] = True                                          # a one-pixel line
    n, lab = _count(prob, "waist")
    assert n == 1
    assert (lab > 0).sum() == pore.sum()                              # the specks are part of the pore
    assert not lab[20, 120:160].any()


def test_fill_pinholes_leaves_large_holes_and_edge_background():
    import numpy as np
    from phloemetry.core.pores import _fill_pinholes
    fg = np.zeros((40, 40), bool)
    fg[5:35, 5:35] = True
    fg[10, 10] = False                       # pinhole
    fg[18:28, 18:28] = False                 # a 100 px hole
    out = _fill_pinholes(fg, 20)
    assert out[10, 10] and not out[20, 20] and not out[0, 0]


def test_split_rule_comes_from_the_model_profile_unless_set():
    import numpy as np
    from phloemetry.core.schema import AnalysisParams
    from phloemetry.core.strategy import ModelStrategy, model_profile, DEFAULT_PROFILE
    from phloemetry.paths import bundled_model_path
    assert DEFAULT_PROFILE["pore_split"] == "seeds"
    assert model_profile(bundled_model_path("Builder V1"))["pore_split"] == "seeds"
    assert model_profile(bundled_model_path("Arya 1"))["pore_split"] == "waist"

    class One:
        n_channels = 1
        def predict(self, g): return np.zeros(g.shape, np.float32)
    params = AnalysisParams()
    assert ModelStrategy(predictor=One()).pore_params(params).split_rule == "seeds"
    waist = ModelStrategy(predictor=One(), profile={"pore_split": "waist"})
    assert waist.pore_params(params).split_rule == "waist"
    params.pores.split_rule = "seeds"                    # an explicit choice wins
    assert waist.pore_params(params).split_rule == "seeds"
    assert params.pores.split_rule == "seeds"


def test_region_model_frame_rule(tmp_path):
    """A card with ``max_frame_px`` brings a wide frame down until it fits;
    without it the model runs at ``train_um_per_px`` as before (Arya 1 tube)."""
    import json
    from phloemetry.core.calibration import calibration_from_um_per_px
    from phloemetry.core.strategy import ModelStrategy

    def strategy(card):
        d = tmp_path / str(len(list(tmp_path.iterdir())))
        d.mkdir()
        (d / "model_card.json").write_text(json.dumps(card), encoding="utf-8")
        return ModelStrategy(predictor=object(), region_model=str(d / "model.onnx"))

    plain = strategy({"train_um_per_px": 0.12})
    capped = strategy({"train_um_per_px": 0.12, "max_frame_px": 512})
    shape = (1024, 1536)
    # 4000x: 52 µm across. At 0.12 µm/px that is 432 px, under the cap: no change.
    fine = calibration_from_um_per_px(0.0337)
    assert plain.region_run_factor(shape, fine) == pytest.approx(0.0337 / 0.12)
    assert capped.region_run_factor(shape, fine) == pytest.approx(0.0337 / 0.12)
    # 1000x: 207 µm across. At 0.12 µm/px the frame would be 1727 px, so the
    # uncapped model runs it as it is; the capped one brings it to 512 px.
    wide = calibration_from_um_per_px(0.1349)
    assert plain.region_run_factor(shape, wide) == 1.0
    assert capped.region_run_factor(shape, wide) == pytest.approx(512 / 1536)
    # A small coarse image is never enlarged.
    small = calibration_from_um_per_px(0.16)
    assert capped.region_run_factor((430, 465), small) == 1.0
    # No calibration, or no card: run as it is.
    assert capped.region_run_factor(shape, None) == 1.0
    assert ModelStrategy(predictor=object()).region_run_factor(shape, wide) == 1.0


def test_builder_v2_names_its_three_companions():
    """Builder V2 is Builder V1's pore network with its own tube model, plate
    model and large-pore network; Arya 1 and Builder V1 have no large-pore step."""
    import json
    from pathlib import Path
    from phloemetry.core.schema import AnalysisParams, DetectionStrategyName
    from phloemetry.core.strategy import (get_strategy, large_pore_model_for, model_profile,
                                          plate_model_for, region_model_for)
    from phloemetry.paths import bundled_model_path
    v2 = bundled_model_path("Builder V2")
    assert Path(v2).read_bytes() == Path(bundled_model_path("Builder V1")).read_bytes()
    assert region_model_for(v2).endswith("Builder V2 tube/model.onnx")
    assert plate_model_for(v2).endswith("Builder V2 plate/model.onnx")
    assert large_pore_model_for(v2).endswith("Builder V2 large pores/model.onnx")
    prof = model_profile(v2)
    assert (prof["plate"], prof["tube"], prof["pore_split"]) == ("refined", "learned", "waist")
    card = json.loads(Path(region_model_for(v2)).with_name("model_card.json").read_text(encoding="utf-8"))
    assert card["max_frame_px"] == 512 and card["listed"] is False
    strat = get_strategy(AnalysisParams(strategy=DetectionStrategyName.MODEL, model_name=v2))
    assert strat.uses_region_model() and strat.uses_large_pore_model()
    for name in ("Builder V1", "Arya 1"):
        p = bundled_model_path(name)
        assert large_pore_model_for(p) is None
        assert not get_strategy(AnalysisParams(strategy=DetectionStrategyName.MODEL,
                                               model_name=p)).uses_large_pore_model()


def test_large_pore_network_adds_only_large_pores():
    """Profile "large_pores": parts of the second network's map at least
    ``min_diameter_px`` across are laid over the first map; smaller parts and
    everything the first network marked are left as they were."""
    import cv2

    shape = (240, 320)
    first = np.zeros(shape, np.float32)
    cv2.circle(first, (60, 60), 8, 0.9, -1)            # a small pore the first network found
    cv2.circle(first, (200, 120), 6, 0.9, -1)          # the dark middle of a large pore
    second = np.zeros(shape, np.float32)
    cv2.circle(second, (200, 120), 24, 0.95, -1)       # the large pore, whole (48 px across)
    cv2.circle(second, (60, 60), 12, 0.95, -1)         # the small pore, drawn larger (24 px)
    cv2.circle(second, (280, 200), 5, 0.95, -1)        # a speck only the second network marks

    class Net:
        def __init__(self, out):
            self.out, self.n_channels, self.calls = out, 1, 0

        def predict(self, img):
            self.calls += 1
            return self.out.copy()

    gray = np.full(shape, 128, np.uint8)
    cal = calibration_from_um_per_px(0.05)
    one, two = Net(first), Net(second)
    strat = ModelStrategy(predictor=one, large_pore_predictor=two,
                          profile={"large_pores": {"model": "unused", "min_diameter_px": 30}})
    assert strat.uses_large_pore_model()
    out = strat.pore_probability(gray, cal)
    assert two.calls == 1
    assert out[120, 200 + 20] > 0.9                     # the large pore is whole now
    assert out[60, 60 + 11] == 0.0                      # the small pore keeps the first outline
    assert out[200, 280] == 0.0                         # the speck is not taken
    assert (out >= first).all()                         # nothing of the first map is lost
    # The analysis and a redraw read the same map.
    ev = strat.evidence(gray, cal, AnalysisParams())
    assert np.array_equal(ev.pore_prob >= 0.5, out >= 0.5)
    # Without the profile key the second network is never run.
    plain = ModelStrategy(predictor=Net(first), large_pore_predictor=two, profile={})
    assert not plain.uses_large_pore_model()
    assert np.array_equal(plain.pore_probability(gray, cal), first) and two.calls == 2
