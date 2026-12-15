"""Integration tests against real sample micrographs, when present.

These run only if a folder ``Sample Measurements`` with a list ``test_samples.txt``
(one file name per line) is beside the code. Micrographs are not part of the
repository, so without them the tests are skipped. They guard the automatic
pipeline against regressions on real plates with many pores.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from phloemetry.core import analyze_file, load_image

_SAMPLES = Path(__file__).resolve().parents[1] / "Sample Measurements"
_LIST = _SAMPLES / "test_samples.txt"
_NAMES = _LIST.read_text(encoding="utf-8").splitlines() if _LIST.exists() else []
_PRESENT = [n for n in _NAMES if (_SAMPLES / n).exists()]

pytestmark = pytest.mark.skipif(not _PRESENT, reason="real sample micrographs not present")


@pytest.mark.parametrize("name", _PRESENT)
def test_real_sample_detects_tube_and_pores(name):
    path = _SAMPLES / name
    img = load_image(path)
    assert img.suggested_calibration is not None, f"{name}: expected embedded FEI calibration"

    result = analyze_file(path)

    # A single complete sieve tube is detected...
    assert len(result.tubes) == 1, f"{name}: expected exactly one tube"
    tube = result.tubes[0]
    # ...of a biologically plausible size (literature ~6-80 µm diameter)...
    assert 6.0 <= tube.equivalent_diameter_um <= 80.0, \
        f"{name}: implausible tube diameter {tube.equivalent_diameter_um:.1f} µm"
    # ...with a plausible tube polygon (complete, not a sliver).
    assert len(tube.polygon) >= 5

    # A dense plate yields many pores, and porosity is a valid fraction.
    assert result.image_stats.count >= 30, f"{name}: too few pores detected"
    plate = result.plates[0]
    assert 0.0 < plate.porosity < 1.0
    # The plate sits within (or equal to) the tube it belongs to.
    assert plate.area_um2 <= tube.area_um2 * 1.05
