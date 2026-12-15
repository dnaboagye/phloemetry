"""Arya 1: the per-tube plate model (profile ``"plate": "refined"``)."""
import numpy as np
import pytest

from phloemetry.core import segmentation
from phloemetry.core.calibration import calibration_from_um_per_px
from phloemetry.core.schema import AnalysisParams, DetectionStrategyName
from phloemetry.core.strategy import (
    Evidence, ModelStrategy, get_strategy, model_profile, plate_model_for, region_model_for)
from phloemetry.ml.predictor import PlateRefiner

pytest.importorskip("onnxruntime")
CAL = calibration_from_um_per_px(0.04)


def _scene():
    """A round tube; pores on its left half only (the right half is bare)."""
    h = w = 400
    yy, xx = np.mgrid[:h, :w]
    tube = np.hypot(xx - 200, yy - 200) <= 150
    prob = np.zeros((h, w), np.float32)
    for cy in range(90, 320, 28):
        for cx in range(80, 200, 28):
            if np.hypot(cx - 200, cy - 200) < 130:
                prob[np.hypot(xx - cx, yy - cy) <= 7] = 0.95
    gray = np.where(prob > 0.5, 25, 120).astype(np.uint8)
    return gray, prob, tube


class _Refiner:
    """Stands in for the plate model: returns the mask it was built with."""
    def __init__(self, mask):
        self.mask, self.calls = mask, 0

    def predict(self, gray, pore_prob, tube):
        self.calls += 1
        assert gray.shape == pore_prob.shape == tube.shape
        return self.mask.astype(np.float32)


def _strategy(refiner):
    return ModelStrategy(predictor=object(), plate_refiner=refiner,
                         profile={"plate": "refined", "pore_split": "waist"})


def test_refined_plate_is_the_models_outline_not_the_pore_hull():
    gray, prob, tube = _scene()
    xx = np.mgrid[:400, :400][1]
    left = tube & (xx < 215)                    # an L-free but non-hull shape: a half disc
    strat = _strategy(_Refiner(left))
    pores = prob >= 0.5
    plate = strat.refined_plate(gray, prob, tube, pores, CAL)
    assert plate is not None and (plate & ~tube).sum() == 0
    assert (plate ^ left).sum() < 0.02 * left.sum()
    hull = segmentation.convex_hull_mask(pores) & tube
    assert plate.sum() > 1.15 * hull.sum()      # the hull stops at the outermost pores


def test_refined_plate_that_misses_the_pores_gives_way_to_the_hull(monkeypatch):
    gray, prob, tube = _scene()
    xx = np.mgrid[:400, :400][1]
    wrong = tube & (xx > 260)                   # the bare half: no pores in it
    strat = _strategy(_Refiner(wrong))
    assert strat.refined_plate(gray, prob, tube, prob >= 0.5, CAL) is None
    monkeypatch.setattr(strat, "find_tubes", lambda ev, cal, params: [tube])
    ev = Evidence(pre=gray, pore_prob=prob, gray=gray)
    det = strat.detect_from_evidence(ev, CAL, AnalysisParams())
    assert det.plates[0].plate_learned is False
    hull = segmentation.convex_hull_mask(det.plates[0].pore_labels > 0) & tube
    assert (det.plates[0].plate_mask ^ hull).sum() == 0


def test_detection_marks_a_refined_plate_as_learned(monkeypatch):
    gray, prob, tube = _scene()
    xx = np.mgrid[:400, :400][1]
    refiner = _Refiner(tube & (xx < 215))
    strat = _strategy(refiner)
    monkeypatch.setattr(strat, "find_tubes", lambda ev, cal, params: [tube])
    det = strat.detect_from_evidence(Evidence(pre=gray, pore_prob=prob, gray=gray), CAL, AnalysisParams())
    assert refiner.calls == 1 and det.plates[0].plate_learned is True
    # Without the image the plate model cannot run: hull, as before.
    det = strat.detect_from_evidence(Evidence(pre=gray, pore_prob=prob), CAL, AnalysisParams())
    assert det.plates[0].plate_learned is False


def test_crop_square_and_matrix():
    tube = np.zeros((300, 500), bool)
    tube[100:200, 150:350] = True               # 200 wide, 100 high, centre (250, 150)
    cx, cy, side = PlateRefiner.square(tube)
    assert (cx, cy, side) == (250.0, 150.0, 250.0)
    assert PlateRefiner.square(np.zeros((10, 10), bool)) is None


def test_arya_bundle_names_its_tube_and_plate_models():
    from phloemetry.paths import bundled_model_path, bundled_models, model_card
    arya = bundled_model_path("Arya 1")
    assert model_profile(arya) == {"regions": "Arya 1 tube", "plate": "refined",
                                 "plate_model": "Arya 1 plate", "tube": "learned",
                                 "pore_split": "waist", "cut_edge": "hull"}
    assert region_model_for(arya).endswith("Arya 1 tube/model.onnx")
    plate = plate_model_for(arya)
    assert plate.endswith("Arya 1 plate/model.onnx")
    assert model_card(plate)["listed"] is False and model_card(plate)["role"] == "plate"
    hidden = {m["name"] for m in bundled_models(include_hidden=True)} - {m["name"] for m in bundled_models()}
    assert hidden == {"Arya 1 tube", "Arya 1 plate", "Builder V2 tube", "Builder V2 plate",
                      "Builder V2 large pores"}
    # Same pore weights as Builder V1, which names no plate model.
    v1 = bundled_model_path("Builder V1")
    assert open(arya, "rb").read() == open(v1, "rb").read()
    assert plate_model_for(v1) is None
    strat = get_strategy(AnalysisParams(strategy=DetectionStrategyName.MODEL, model_name=arya))
    assert strat.plate_model == plate and strat.uses_region_model()


def test_bundled_plate_model_runs_on_one_tube():
    from phloemetry.paths import bundled_model_path
    gray, prob, tube = _scene()
    big = np.zeros((500, 700), np.uint8); bp = np.zeros((500, 700), np.float32); bt = np.zeros((500, 700), bool)
    big[50:450, 250:650], bp[50:450, 250:650], bt[50:450, 250:650] = gray, prob, tube
    out = PlateRefiner(bundled_model_path("Arya 1 plate")).predict(big, bp, bt)
    assert out.shape == big.shape and out.dtype == np.float32
    assert 0.0 <= out.min() and out.max() <= 1.0
    assert out[:, :150].max() == 0.0            # outside the tube's crop: nothing


def test_redrawn_tube_gets_the_models_plate(monkeypatch, tmp_path):
    from phloemetry.core import detect_pores_in_region
    from tests.test_model import _build_dummy_onnx
    gray, prob, tube = _scene()
    xx = np.mgrid[:400, :400][1]
    half = tube & (xx < 150)                    # leaves the pores at x >= 150 outside
    monkeypatch.setattr(ModelStrategy, "refined_plate",
                        lambda self, g, p, region, pores, cal: half & region)
    monkeypatch.setattr("phloemetry.core.strategy.model_profile",
                        lambda name: {"regions": "classical", "plate": "refined",
                                      "tube": "wall_or_hull", "pore_split": "waist"})
    params = AnalysisParams(strategy=DetectionStrategyName.MODEL,
                            model_name=_build_dummy_onnx(tmp_path / "m.onnx"))
    poly = [(200 + 150 * np.cos(a), 200 + 150 * np.sin(a)) for a in np.linspace(0, 2 * np.pi, 80, endpoint=False)]
    pores, plate_poly = detect_pores_in_region(gray, poly, CAL, params)
    xs = [x for x, _ in plate_poly]
    assert max(xs) <= 151                        # the model's plate, not the pore hull
    outside = [p for p in pores if p.centroid_px[0] >= 152]
    assert outside and all(p.excluded and p.exclude_reason == "outside plate" for p in outside)
    assert any(not p.excluded for p in pores)
    # A plate the user drew keeps every pore found in it.
    pores, _ = detect_pores_in_region(gray, poly, CAL, params, find_plate=False)
    assert not any(p.exclude_reason == "outside plate" for p in pores)
