import math

import pytest

from phloemetry.core import units


def test_to_micron_conversions():
    assert units.to_micron(10, "um") == 10
    assert units.to_micron(10, "µm") == 10          # micro sign
    assert units.to_micron(10, "μm") == 10          # greek mu
    assert units.to_micron(500, "nm") == pytest.approx(0.5)
    assert units.to_micron(2, "mm") == pytest.approx(2000)
    assert units.to_micron(1, "m") == pytest.approx(1e6)


def test_meters_to_micron():
    assert units.meters_to_micron(1.92708e-08) == pytest.approx(0.0192708)


def test_unknown_unit_raises():
    with pytest.raises(ValueError):
        units.to_micron(1, "furlong")
