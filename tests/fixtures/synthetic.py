"""Synthetic micrograph generator with exactly known ground-truth geometry.

Used by the test suite to assert that measured areas/perimeters/counts match
analytic values within tolerance, independent of any real image. A synthetic
"plate" is a bright filled disk (the cell/plate/tube region) punctured by dark
circular pores of known radius, optionally with an appended dark databar strip
and additive noise / a shading gradient to exercise the preprocessing.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class PoreSpec:
    cx_um: float
    cy_um: float
    radius_um: float

    def area_um2(self) -> float:
        return math.pi * self.radius_um ** 2


@dataclass
class SyntheticPlate:
    gray: np.ndarray
    um_per_px: float
    plate_center_um: tuple[float, float]
    plate_radius_um: float
    pores: list[PoreSpec]
    databar_height: int

    def expected_plate_area_um2(self) -> float:
        return math.pi * self.plate_radius_um ** 2

    def expected_total_pore_area_um2(self) -> float:
        return sum(p.area_um2() for p in self.pores)


def make_synthetic_plate(
    um_per_px: float = 0.02,
    field_um: tuple[float, float] = (24.0, 20.0),   # (width, height) of imaged field
    plate_radius_um: float = 8.0,
    pores: list[PoreSpec] | None = None,
    databar_um: float = 1.5,
    noise_sigma: float = 4.0,
    shading: bool = True,
    seed: int = 0,
) -> SyntheticPlate:
    rng = np.random.default_rng(seed)
    w = int(round(field_um[0] / um_per_px))
    h_img = int(round(field_um[1] / um_per_px))
    databar_px = int(round(databar_um / um_per_px))
    h = h_img + databar_px

    def to_px(v_um: float) -> float:
        return v_um / um_per_px

    if pores is None:
        # Ring of well-separated pores plus a couple near the middle.
        pores = []
        cx, cy = field_um[0] / 2, field_um[1] / 2
        for k in range(8):
            ang = 2 * math.pi * k / 8
            pores.append(PoreSpec(cx + 4.0 * math.cos(ang),
                                  cy + 4.0 * math.sin(ang), 0.6))
        pores.append(PoreSpec(cx, cy, 0.8))
        pores.append(PoreSpec(cx - 1.6, cy + 1.0, 0.5))

    img = np.full((h, w), 18.0, dtype=np.float64)  # dark background

    # Bright plate disk.
    yy, xx = np.mgrid[0:h_img, 0:w]
    pcx, pcy = to_px(field_um[0] / 2), to_px(field_um[1] / 2)
    disk = (xx - pcx) ** 2 + (yy - pcy) ** 2 <= to_px(plate_radius_um) ** 2
    img[:h_img][disk] = 205.0

    # Dark pores punched through the plate.
    for p in pores:
        m = (xx - to_px(p.cx_um)) ** 2 + (yy - to_px(p.cy_um)) ** 2 <= to_px(p.radius_um) ** 2
        img[:h_img][m] = 12.0

    if shading:  # gentle diagonal illumination gradient
        grad = np.linspace(-15, 15, w)[None, :] + np.linspace(-10, 10, h_img)[:, None]
        img[:h_img] += grad

    if noise_sigma > 0:
        img += rng.normal(0, noise_sigma, size=img.shape)

    # Databar: black strip with a few bright "text"/scalebar pixels.
    if databar_px > 0:
        img[h_img:] = 0.0
        img[h_img + databar_px // 2, 10:10 + int(to_px(5.0))] = 255.0  # a 5 µm "scale bar"

    gray = np.clip(img, 0, 255).astype(np.uint8)
    return SyntheticPlate(
        gray=gray, um_per_px=um_per_px,
        plate_center_um=(field_um[0] / 2, field_um[1] / 2),
        plate_radius_um=plate_radius_um, pores=pores, databar_height=databar_px,
    )
