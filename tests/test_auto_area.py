"""Pore-area limits set from the image (``PoreParams.auto_area``)."""

import math

import numpy as np
import pytest

from phloemetry.core import pores as pore_ops
from phloemetry.core.calibration import calibration_from_um_per_px
from phloemetry.core.imageio import LoadedImage
from phloemetry.core.pipeline import analyze_array, with_area_limits_used
from phloemetry.core.schema import AnalysisParams, PoreParams
from tests.fixtures.synthetic import PoreSpec, make_synthetic_plate


def test_typical_pore_is_the_area_weighted_median():
    # Forty specks do not move it: half of the area lies in the pores of 10.
    assert pore_ops.typical_pore_area([0.01] * 40 + [10.0] * 5) == 10.0
    assert pore_ops.typical_pore_area([1.0, 2.0, 3.0]) == 2.0
    assert pore_ops.typical_pore_area([]) is None


def test_limits_are_multiples_of_the_typical_pore():
    lo, hi = pore_ops.auto_area_bounds([1.0] * 20)
    assert lo == pytest.approx(0.02) and hi == pytest.approx(12.0)   # the fixed defaults
    lo, hi = pore_ops.auto_area_bounds([30.0] * 20)
    assert lo == pytest.approx(0.6) and hi == pytest.approx(360.0)
    assert pore_ops.auto_area_bounds([]) is None


def test_upper_limit_is_capped_by_the_region_but_never_below_the_typical_pore():
    lo, hi = pore_ops.auto_area_bounds([30.0] * 5, region_area_um2=1000.0)
    assert hi == pytest.approx(150.0)                    # 15 % of the region
    lo, hi = pore_ops.auto_area_bounds([30.0] * 5, region_area_um2=100.0)
    assert hi == pytest.approx(30.0)


def test_candidates_of_a_few_pixels_do_not_count():
    # One-pixel candidates carry no size; without them the typical pore is 4.
    lo, hi = pore_ops.auto_area_bounds([0.01] * 1000 + [4.0] * 3, px_area_um2=0.01)
    assert hi == pytest.approx(48.0)


def _discs(shape, centres, radius):
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    prob = np.zeros(shape, np.float32)
    for cx, cy in centres:
        prob[(xx - cx) ** 2 + (yy - cy) ** 2 <= radius ** 2] = 1.0
    return prob


def test_large_pores_survive_with_automatic_limits_and_not_with_the_fixed_ones():
    cal = calibration_from_um_per_px(0.2)
    centres = [(60 + 70 * i, 60 + 70 * j) for i in range(4) for j in range(3)]
    prob = _discs((260, 320), centres, 15)               # each about 28 µm²
    region = np.ones(prob.shape, bool)
    fixed = PoreParams(split_rule="waist")
    assert pore_ops.pores_from_probability(prob, region, cal, fixed).max() == 0
    labels, used = pore_ops.pores_and_params_from_probability(
        prob, region, cal, fixed.model_copy(update={"auto_area": True}))
    assert len(np.unique(labels)) - 1 == len(centres)
    assert used.auto_area is False                       # plain limits from here on
    assert used.max_area_um2 > 28 and used.min_area_um2 == pytest.approx(used.max_area_um2 / 600)


def test_fixed_limits_are_left_alone():
    cal = calibration_from_um_per_px(0.05)
    prob = _discs((200, 200), [(60, 60), (140, 60), (100, 140)], 12)
    p = PoreParams(split_rule="waist")
    labels, used = pore_ops.pores_and_params_from_probability(prob, np.ones(prob.shape, bool), cal, p)
    assert used is p and len(np.unique(labels)) - 1 == 3


def test_nothing_found_keeps_the_given_limits():
    cal = calibration_from_um_per_px(0.05)
    p = PoreParams(auto_area=True, min_area_um2=0.5, max_area_um2=7.0)
    labels, used = pore_ops.pores_and_params_from_probability(
        np.zeros((50, 50), np.float32), np.ones((50, 50), bool), cal, p)
    assert labels.max() == 0
    assert (used.min_area_um2, used.max_area_um2, used.auto_area) == (0.5, 7.0, False)


def test_the_result_records_the_limits_used():
    params = AnalysisParams()
    params.pores.auto_area = True
    a = PoreParams(min_area_um2=0.1, max_area_um2=60.0)
    b = PoreParams(min_area_um2=0.3, max_area_um2=180.0)
    out = with_area_limits_used(params, [a, None, b])
    assert (out.pores.min_area_um2, out.pores.max_area_um2) == (0.1, 180.0)
    assert out.pores.auto_area is True                   # the record says they were found
    assert params.pores.max_area_um2 == 12.0             # the caller's copy is untouched
    fixed = AnalysisParams()
    assert with_area_limits_used(fixed, [b]) is fixed


def _large_pored_plate():
    """A 44 µm tube with ten pores of about 21 µm² each, at 0.08 µm/px."""
    field = (64.0, 56.0)
    cx, cy = field[0] / 2, field[1] / 2
    specs = [PoreSpec(cx + 12 * math.cos(2 * math.pi * k / 9),
                      cy + 12 * math.sin(2 * math.pi * k / 9), 2.6) for k in range(9)]
    specs.append(PoreSpec(cx, cy, 2.6))
    return make_synthetic_plate(um_per_px=0.08, field_um=field, tube_radius_um=22.0,
                                wall_thickness_um=3.0, pores=specs, databar_um=3.0)


def test_classical_detection_finds_large_pores_with_automatic_limits():
    syn = _large_pored_plate()
    loaded = LoadedImage(path="large.tif", gray=syn.gray, sha1="1" * 40,
                         databar_height=syn.databar_height)
    cal = calibration_from_um_per_px(syn.um_per_px)
    fixed = analyze_array(loaded, cal, AnalysisParams())
    params = AnalysisParams()
    params.pores.auto_area = True
    auto = analyze_array(loaded, cal, params)
    # A detector sized for 12 µm² cannot see a pore of 21: it finds specks.
    assert fixed.image_stats.total_pore_area_um2 < 0.1 * syn.expected_total_pore_area_um2()
    assert abs(auto.image_stats.count - len(syn.pores)) <= 1
    assert auto.image_stats.total_pore_area_um2 == pytest.approx(
        syn.expected_total_pore_area_um2(), rel=0.15)
    assert auto.params.pores.auto_area and auto.params.pores.max_area_um2 > 21
    assert params.pores.max_area_um2 == 12.0


def test_default_parameters_keep_fixed_limits(loaded_from_synthetic, synthetic_calibration):
    # Automatic limits are something the app and the command line switch on;
    # a result saved without the field reads as the fixed limits it had.
    assert PoreParams().auto_area is False
    assert PoreParams.model_validate({"min_area_um2": 0.02}).auto_area is False
    r = analyze_array(loaded_from_synthetic, synthetic_calibration)
    assert (r.params.pores.min_area_um2, r.params.pores.max_area_um2) == (0.02, 12.0)


def test_small_pored_plate_reads_the_same_with_automatic_limits(
        loaded_from_synthetic, synthetic_calibration, synthetic):
    params = AnalysisParams()
    params.pores.auto_area = True
    auto = analyze_array(loaded_from_synthetic, synthetic_calibration, params)
    fixed = analyze_array(loaded_from_synthetic, synthetic_calibration)
    assert abs(auto.image_stats.count - len(synthetic.pores)) <= 1
    assert auto.params.pores.max_area_um2 >= 12.0        # never a smaller detector
    assert auto.image_stats.total_pore_area_um2 == pytest.approx(
        fixed.image_stats.total_pore_area_um2, rel=0.10)


@pytest.fixture
def app():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def test_the_panel_sets_limits_from_the_image_until_one_is_typed(app):
    from phloemetry.ui.widgets import ParamsPanel
    panel = ParamsPanel()
    assert panel.auto_area.isChecked()
    assert panel.params().pores.auto_area

    # After an analysis the boxes show what was found, and the tick stays on.
    panel.show_area_limits(PoreParams(auto_area=True, min_area_um2=0.6, max_area_um2=360.0))
    assert panel.auto_area.isChecked()
    assert (panel.min_area.value(), panel.max_area.value()) == (0.6, 360.0)
    # The next image starts from the defaults, not from this image's limits.
    p = panel.params().pores
    assert p.auto_area and (p.min_area_um2, p.max_area_um2) == (0.02, 12.0)

    # A typed limit is the user's: it is used as typed from then on.
    panel.max_area.setValue(100.0)
    assert not panel.auto_area.isChecked()
    p = panel.params().pores
    assert not p.auto_area and (p.min_area_um2, p.max_area_um2) == (0.6, 100.0)

    # Ticking the box again hands the limits back to the image.
    panel.auto_area.setChecked(True)
    assert panel.params().pores.auto_area


def test_a_result_with_fixed_limits_shows_them_and_unticks_the_box(app):
    from phloemetry.ui.widgets import ParamsPanel
    panel = ParamsPanel()
    panel.show_area_limits(PoreParams(min_area_um2=0.05, max_area_um2=40.0))
    assert not panel.auto_area.isChecked()
    assert (panel.min_area.value(), panel.max_area.value()) == (0.05, 40.0)


def test_command_line_limits_switch_the_automatic_ones_off(tmp_path, monkeypatch):
    from phloemetry import cli
    seen = []
    monkeypatch.setattr(cli, "_iter_images", lambda inputs: [])
    real = cli._apply_model
    def spy(params, model):
        out = real(params, model); seen.append(out); return out
    monkeypatch.setattr(cli, "_apply_model", spy)
    cli.main(["analyze", str(tmp_path), "-o", str(tmp_path / "out")])
    assert seen[-1].pores.auto_area
    cli.main(["analyze", str(tmp_path), "-o", str(tmp_path / "out"), "--max-pore-area", "80"])
    assert not seen[-1].pores.auto_area and seen[-1].pores.max_area_um2 == 80.0
