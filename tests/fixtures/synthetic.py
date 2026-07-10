"""Synthetic micrograph generator with exactly known ground-truth geometry.

Models the real morphology (see the reference imagery): one central sieve tube
is a darker cell **lumen** enclosed by a **bright wall ring**, and the sieve
**pores** are dark holes clustered inside it (the sieve plate). A dark databar is
appended at the bottom, with additive noise and a shading gradient to exercise
preprocessing.

Used by the test suite to assert measured areas/counts against analytic values.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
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
    tube_center_um: tuple[float, float]
    tube_radius_um: float
    pores: list[PoreSpec]
    databar_height: int

    def expected_tube_area_um2(self) -> float:
        return math.pi * self.tube_radius_um ** 2

    def expected_total_pore_area_um2(self) -> float:
        return sum(p.area_um2() for p in self.pores)


def make_synthetic_plate(
    um_per_px: float = 0.02,
    field_um: tuple[float, float] = (24.0, 20.0),
    tube_radius_um: float = 7.0,
    wall_thickness_um: float = 0.8,
    pores: list[PoreSpec] | None = None,
    databar_um: float = 1.5,
    noise_sigma: float = 3.0,
    shading: bool = True,
    seed: int = 0,
) -> SyntheticPlate:
    rng = np.random.default_rng(seed)
    w = int(round(field_um[0] / um_per_px))
    h_img = int(round(field_um[1] / um_per_px))
    databar_px = int(round(databar_um / um_per_px))
    h = h_img + databar_px

    def px(v_um: float) -> int:
        return int(round(v_um / um_per_px))

    cx_um, cy_um = field_um[0] / 2, field_um[1] / 2
    pcx, pcy = px(cx_um), px(cy_um)

    if pores is None:
        pores = []
        for k in range(9):
            ang = 2 * math.pi * k / 9
            pores.append(PoreSpec(cx_um + 3.2 * math.cos(ang),
                                  cy_um + 3.2 * math.sin(ang), 0.6))
        pores.append(PoreSpec(cx_um, cy_um, 0.7))

    img = np.full((h, w), 95.0, dtype=np.float64)          # surrounding tissue (mid-gray)

    # Central tube: dark lumen enclosed by a bright wall ring.
    yy, xx = np.mgrid[0:h_img, 0:w]
    r2 = (xx - pcx) ** 2 + (yy - pcy) ** 2
    r_in = px(tube_radius_um)
    r_out = px(tube_radius_um + wall_thickness_um)
    img[:h_img][r2 <= r_out ** 2] = 225.0                  # bright wall
    img[:h_img][r2 <= r_in ** 2] = 70.0                    # dark lumen

    # Dark sieve pores punched into the lumen.
    for p in pores:
        m = (xx - px(p.cx_um)) ** 2 + (yy - px(p.cy_um)) ** 2 <= px(p.radius_um) ** 2
        img[:h_img][m] = 14.0

    if shading:
        grad = np.linspace(-12, 12, w)[None, :] + np.linspace(-8, 8, h_img)[:, None]
        img[:h_img] += grad
    if noise_sigma > 0:
        img += rng.normal(0, noise_sigma, size=img.shape)

    if databar_px > 0:
        img[h_img:] = 0.0
        img[h_img + databar_px // 2, 10:10 + px(5.0)] = 255.0   # a 5 µm "scale bar"

    gray = np.clip(img, 0, 255).astype(np.uint8)
    return SyntheticPlate(
        gray=gray, um_per_px=um_per_px, tube_center_um=(cx_um, cy_um),
        tube_radius_um=tube_radius_um, pores=pores, databar_height=databar_px,
    )
