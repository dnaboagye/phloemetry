"""Data contracts shared across the whole application.

These pydantic models are the single source of truth for:

* what an analysis *result* contains (measurements + provenance),
* the *parameters* used (so any run is reproducible), and
* the on-disk JSON format (results sidecars and ground-truth annotations).

Geometry convention
-------------------
* All coordinates are **pixel** coordinates in ``(x, y)`` order, with the origin
  at the top-left of the *full* image (including any instrument databar).
* Polygons are open rings: the last vertex is implicitly connected to the first.
* All physical measurements are micrometres (``um``) / square micrometres
  (``um2``); the field names carry the unit suffix to avoid ambiguity.
"""

from __future__ import annotations

import datetime as _dt
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field

from ..version import __version__

Point = tuple[float, float]
Polygon = list[Point]


# --------------------------------------------------------------------------- #
# Calibration
# --------------------------------------------------------------------------- #
class CalibrationSource(str, Enum):
    """How a pixel size was determined, most-trusted last is *not* implied;
    provenance only. The user can always override."""

    MANUAL_SCALEBAR = "manual_scalebar"   # user drew a line over the scale bar
    MANUAL_ENTRY = "manual_entry"         # user typed µm/px directly
    FEI_METADATA = "fei_metadata"         # Thermo/FEI TIFF tag pixel size
    OME_METADATA = "ome_metadata"         # OME-TIFF PhysicalSizeX/Y
    IMAGEJ_METADATA = "imagej_metadata"   # ImageJ 'unit' + spacing
    RESOLUTION_TAG = "resolution_tag"     # TIFF XResolution + ResolutionUnit
    UNCALIBRATED = "uncalibrated"


class ScaleBar(BaseModel):
    """A manually drawn scale bar: two endpoints and its stated physical length."""

    p1: Point
    p2: Point
    length_value: float = Field(gt=0, description="Stated length as printed, e.g. 10.")
    length_unit: str = Field(description="Unit as printed, e.g. 'um' or 'nm'.")

    @property
    def length_px(self) -> float:
        (x1, y1), (x2, y2) = self.p1, self.p2
        return ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5


class Calibration(BaseModel):
    """Pixels <-> micrometres mapping, persisted per image.

    ``um_per_px_x`` / ``um_per_px_y`` allow non-square pixels (rare on SEM but
    possible). Most code uses :meth:`um_per_px` (the geometric mean).
    """

    um_per_px_x: float = Field(gt=0)
    um_per_px_y: float = Field(gt=0)
    source: CalibrationSource = CalibrationSource.UNCALIBRATED
    scalebar: Optional[ScaleBar] = None
    # 1-sigma relative uncertainty on the pixel size (fraction, e.g. 0.02 = 2%).
    rel_uncertainty: float = Field(default=0.0, ge=0.0)
    notes: str = ""

    @property
    def um_per_px(self) -> float:
        """Isotropic pixel size (geometric mean of x/y)."""
        return (self.um_per_px_x * self.um_per_px_y) ** 0.5

    @property
    def px_per_um(self) -> float:
        return 1.0 / self.um_per_px

    @property
    def area_um2_per_px2(self) -> float:
        """Area conversion factor. Uses x*y so anisotropic pixels are correct."""
        return self.um_per_px_x * self.um_per_px_y


# --------------------------------------------------------------------------- #
# Parameters (reproducibility)
# --------------------------------------------------------------------------- #
class DetectionStrategyName(str, Enum):
    CLASSICAL = "classical"
    MODEL = "model"


class PreprocessingParams(BaseModel):
    """Illumination / noise / contrast handling for real SEM artifacts."""

    subtract_background: bool = True
    background_ball_um: float = Field(default=5.0, gt=0,
        description="Rolling-ball / morphological background radius, in µm.")
    denoise: bool = True
    denoise_strength: float = Field(default=1.0, ge=0.0)
    clahe: bool = True
    clahe_clip: float = Field(default=2.0, gt=0)
    clahe_grid: int = Field(default=8, ge=1)


class PoreParams(BaseModel):
    # Sieve-pore size bounds. Literature equivalent diameters span ~0.1–15 µm
    # across species (soybean ~0.4, bean ~1.5, squash ~6 µm); defaults cover the
    # common woody/herbaceous range while rejecting noise and whole-cell holes.
    min_diameter_um: float = Field(default=0.15, gt=0,
        description="Smallest credible sieve-pore diameter (literature floor).")
    max_diameter_um: float = Field(default=4.0, gt=0,
        description="Largest expected sieve-pore diameter; sizes the dark-blob "
                    "detector. Typical angiosperms ~0.4–2 µm; raise to ~10–15 for "
                    "large-pored species (e.g. Cucurbita ~6 µm).")
    min_area_um2: Optional[float] = Field(default=None,
        description="Override min area (µm²). If None, derived from min_diameter_um.")
    max_area_um2: Optional[float] = Field(default=None,
        description="Override max area (µm²). If None, derived from max_diameter_um.")
    exclude_edge: bool = True
    min_solidity: float = Field(default=0.5, ge=0.0, le=1.0)
    watershed: bool = Field(default=True,
        description="Split touching pores by distance-transform watershed.")
    close_um: float = Field(default=0.05, ge=0.0,
        description="Morphological closing radius to bridge broken pore rims, µm.")

    def area_bounds_um2(self) -> tuple[float, float]:
        """Effective (min, max) pore area in µm², from diameters or overrides."""
        lo = self.min_area_um2 if self.min_area_um2 is not None \
            else 3.14159265 * (self.min_diameter_um / 2.0) ** 2
        hi = self.max_area_um2 if self.max_area_um2 is not None \
            else 3.14159265 * (self.max_diameter_um / 2.0) ** 2
        return float(lo), float(hi)


class SegmentationParams(BaseModel):
    detect_databar: bool = True
    single_tube: bool = Field(default=True,
        description="Keep only the one central sieve tube (the pore-bearing cell).")
    # Sieve-tube element diameters are ~10–50 µm (up to ~50 in lianas); bounds are
    # generous to admit small/large species while rejecting spurious regions.
    min_tube_diameter_um: float = Field(default=6.0, gt=0)
    max_tube_diameter_um: float = Field(default=80.0, gt=0)

    def tube_area_bounds_um2(self) -> tuple[float, float]:
        lo = 3.14159265 * (self.min_tube_diameter_um / 2.0) ** 2
        hi = 3.14159265 * (self.max_tube_diameter_um / 2.0) ** 2
        return float(lo), float(hi)


class AnalysisParams(BaseModel):
    """The complete, serializable parameter set for one analysis run."""

    strategy: DetectionStrategyName = DetectionStrategyName.CLASSICAL
    model_name: Optional[str] = None            # for MODEL strategy
    preprocessing: PreprocessingParams = Field(default_factory=PreprocessingParams)
    segmentation: SegmentationParams = Field(default_factory=SegmentationParams)
    pores: PoreParams = Field(default_factory=PoreParams)

    # pydantic v2: `model_` prefix is reserved; silence the protected-namespace warning.
    model_config = {"protected_namespaces": ()}


# --------------------------------------------------------------------------- #
# Measurements
# --------------------------------------------------------------------------- #
class MeasurementSource(str, Enum):
    AUTO = "auto"          # produced by a detection strategy
    MANUAL = "manual"      # drawn/edited by the user
    CORRECTED = "corrected"  # auto detection that the user adjusted


class PoreMeasurement(BaseModel):
    id: int
    area_um2: float
    area_px: float
    perimeter_um: float
    equivalent_diameter_um: float
    centroid_px: Point
    eccentricity: float = 0.0
    solidity: float = 1.0
    edge_touching: bool = False
    excluded: bool = False               # excluded from stats (edge / filtered)
    exclude_reason: str = ""
    source: MeasurementSource = MeasurementSource.AUTO
    polygon: Polygon = Field(default_factory=list)
    plate_id: Optional[int] = None


class TubeMeasurement(BaseModel):
    id: int
    area_um2: float
    perimeter_um: float
    equivalent_diameter_um: float
    centroid_px: Point
    edge_touching: bool = False
    source: MeasurementSource = MeasurementSource.AUTO
    polygon: Polygon = Field(default_factory=list)


class PoreStats(BaseModel):
    """Summary statistics over the *included* pores of one plate (or whole image)."""

    count: int = 0
    mean_area_um2: float = 0.0
    median_area_um2: float = 0.0
    sd_area_um2: float = 0.0
    min_area_um2: float = 0.0
    max_area_um2: float = 0.0
    total_pore_area_um2: float = 0.0
    excluded_count: int = 0


class PlateMeasurement(BaseModel):
    id: int
    area_um2: float
    perimeter_um: float
    centroid_px: Point
    source: MeasurementSource = MeasurementSource.AUTO
    polygon: Polygon = Field(default_factory=list)
    tube_id: Optional[int] = None        # parent sieve tube, if attributed
    pore_ids: list[int] = Field(default_factory=list)
    stats: PoreStats = Field(default_factory=PoreStats)

    @property
    def porosity(self) -> float:
        """Total included-pore area / plate area (0..1). Guards divide-by-zero."""
        if self.area_um2 <= 0:
            return 0.0
        return self.stats.total_pore_area_um2 / self.area_um2


# --------------------------------------------------------------------------- #
# Top-level result
# --------------------------------------------------------------------------- #
class ImageAnalysisResult(BaseModel):
    """Everything produced for a single micrograph. Serialized as the JSON sidecar."""

    schema_version: int = 1
    app_version: str = __version__
    created_utc: str = Field(default_factory=lambda: _dt.datetime.now(_dt.timezone.utc).isoformat())

    image_path: str
    image_sha1: Optional[str] = None
    image_width: int
    image_height: int
    # Region actually analyzed (full image minus instrument databar), in pixels:
    analysis_roi: Optional[tuple[int, int, int, int]] = None  # (x, y, w, h)

    calibration: Calibration
    params: AnalysisParams

    tubes: list[TubeMeasurement] = Field(default_factory=list)
    plates: list[PlateMeasurement] = Field(default_factory=list)
    pores: list[PoreMeasurement] = Field(default_factory=list)

    # Image-level aggregate over all included pores (across all plates):
    image_stats: PoreStats = Field(default_factory=PoreStats)
    warnings: list[str] = Field(default_factory=list)

    model_config = {"protected_namespaces": ()}
