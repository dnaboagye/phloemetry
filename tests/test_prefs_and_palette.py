"""User preferences and the configurable contribution palette."""

import json

import numpy as np
import pytest

from phloemetry.core import appconfig
from phloemetry.core.overlay import DEFAULT_BAND_COLORS, hex_to_bgr, render_overlay
from phloemetry.core.schema import (
    AnalysisParams,
    Calibration,
    CalibrationSource,
    ImageAnalysisResult,
    PlateMeasurement,
    PoreMeasurement,
)


@pytest.fixture
def prefs_in_tmp(tmp_path, monkeypatch):
    monkeypatch.setattr(appconfig, "CONFIG_DIR", tmp_path)
    monkeypatch.setattr(appconfig, "PREFS_FILE", tmp_path / "prefs.json")
    return tmp_path


# --------------------------------------------------------------------------- #
# preferences
# --------------------------------------------------------------------------- #
def test_missing_prefs_file_returns_the_default(prefs_in_tmp):
    assert appconfig.get_pref("nope", "fallback") == "fallback"


def test_pref_round_trips(prefs_in_tmp):
    appconfig.set_pref("contribution_band_colors", ["#111111", "#222222", "#333333"])
    assert appconfig.get_pref("contribution_band_colors") == [
        "#111111", "#222222", "#333333"]


def test_setting_one_pref_keeps_the_others(prefs_in_tmp):
    appconfig.set_pref("a", 1)
    appconfig.set_pref("b", 2)
    assert appconfig.get_pref("a") == 1 and appconfig.get_pref("b") == 2


def test_corrupt_prefs_file_does_not_raise(prefs_in_tmp):
    (prefs_in_tmp / "prefs.json").write_text("{not json", encoding="utf-8")
    assert appconfig.get_pref("anything", "default") == "default"


def test_prefs_are_separate_from_the_project_registry(prefs_in_tmp):
    """Display choices must never end up in project or result records."""
    appconfig.set_pref("contribution_band_colors", ["#010101"] * 3)
    written = json.loads((prefs_in_tmp / "prefs.json").read_text())
    assert set(written) == {"contribution_band_colors"}


# --------------------------------------------------------------------------- #
# palette
# --------------------------------------------------------------------------- #
def test_hex_to_bgr_reverses_the_channels():
    assert hex_to_bgr("#FF8000") == (0, 128, 255)
    assert hex_to_bgr("112233") == (0x33, 0x22, 0x11)


def test_default_palette_is_three_hex_colours():
    assert len(DEFAULT_BAND_COLORS) == 3
    for c in DEFAULT_BAND_COLORS:
        assert hex_to_bgr(c)


def _result_with_banded_pores():
    cal = Calibration(um_per_px_x=0.1, um_per_px_y=0.1,
                      source=CalibrationSource.MANUAL_ENTRY)
    pores = []
    for i, band in enumerate((1, 2, 3), start=1):
        x = 20 + i * 30
        poly = [(x - 8, 40), (x + 8, 40), (x + 8, 56), (x - 8, 56)]
        pores.append(PoreMeasurement(
            id=i, area_um2=1.0, area_px=100.0, perimeter_um=4.0,
            equivalent_diameter_um=1.1, centroid_px=(x, 48), polygon=poly,
            k_contribution_frac=0.3, k_contribution_band=band, plate_id=1))
    plate = PlateMeasurement(id=1, area_um2=50.0, perimeter_um=30.0,
                             centroid_px=(60, 48), pore_ids=[1, 2, 3])
    return ImageAnalysisResult(
        image_path="x.tif", image_sha1="0" * 40, image_width=160, image_height=96,
        calibration=cal, params=AnalysisParams(), plates=[plate], pores=pores)


def test_custom_band_colours_reach_the_rendered_image():
    r = _result_with_banded_pores()
    base = np.zeros((96, 160), dtype=np.uint8)
    default = render_overlay(base, r, show_contributions=True, show_labels=False)
    custom = render_overlay(base, r, show_contributions=True, show_labels=False,
                            band_colors=["#FF0000", "#00FF00", "#0000FF"])
    assert not np.array_equal(default, custom)


def test_band_colours_are_optional():
    """Omitting them must fall back to the shared default, not raise."""
    r = _result_with_banded_pores()
    base = np.zeros((96, 160), dtype=np.uint8)
    a = render_overlay(base, r, show_contributions=True, show_labels=False)
    b = render_overlay(base, r, show_contributions=True, show_labels=False,
                       band_colors=list(DEFAULT_BAND_COLORS))
    assert np.array_equal(a, b)


def test_contribution_layer_off_ignores_the_palette():
    r = _result_with_banded_pores()
    base = np.zeros((96, 160), dtype=np.uint8)
    a = render_overlay(base, r, show_labels=False)
    b = render_overlay(base, r, show_labels=False, band_colors=["#FF0000"] * 3)
    assert np.array_equal(a, b)
