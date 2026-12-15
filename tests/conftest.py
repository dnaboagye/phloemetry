"""Shared pytest fixtures."""

from __future__ import annotations

import pytest

from phloemetry.core.calibration import calibration_from_um_per_px
from phloemetry.core.imageio import LoadedImage
from tests.fixtures.synthetic import make_synthetic_plate


@pytest.fixture
def synthetic():
    """A synthetic plate with known geometry (default parameters)."""
    return make_synthetic_plate()


@pytest.fixture
def loaded_from_synthetic(synthetic):
    """Wrap the synthetic array in a LoadedImage with its databar recorded."""
    return LoadedImage(
        path="synthetic.tif",
        gray=synthetic.gray,
        sha1="0" * 40,
        databar_height=synthetic.databar_height,
    )


@pytest.fixture
def synthetic_calibration(synthetic):
    return calibration_from_um_per_px(synthetic.um_per_px)
