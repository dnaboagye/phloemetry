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
from typing import Literal, Optional

from pydantic import BaseModel, Field, model_validator

from ..version import __version__

Point = tuple[float, float]
Polygon = list[Point]


class _Tolerant(BaseModel):
    """Base model that ignores explicit ``null`` for fields that have defaults.

    Annotation sidecars are long-lived: a project analysed by an older build may
    contain ``null`` where a parameter later became a required number (e.g.
    ``pores.max_area_um2``). Without this, loading such a project fails validation
    and the whole project refuses to open. Dropping the nulls lets the current
    default apply, so old annotations keep working.
    """

    @model_validator(mode="before")
    @classmethod
    def _drop_nulls(cls, data):
        if isinstance(data, dict):
            return {k: v for k, v in data.items() if v is not None}
        return data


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


class PreprocessingParams(_Tolerant):
    """Illumination / noise / contrast handling for real SEM artifacts."""

    subtract_background: bool = True
    background_ball_um: float = Field(default=5.0, gt=0,
        description="Rolling-ball / morphological background radius, in µm.")
    denoise: bool = True
    denoise_strength: float = Field(default=1.0, ge=0.0)
    clahe: bool = True
    clahe_clip: float = Field(default=2.0, gt=0)
    clahe_grid: int = Field(default=8, ge=1)


class PoreParams(_Tolerant):
    # Sieve-pore size bounds expressed as **area** (the user-facing knobs).
    # Literature equivalent diameters span ~0.1–15 µm across species (soybean ~0.4,
    # bean ~1.5, squash ~6 µm); the area defaults cover the common range while
    # rejecting noise and whole-cell holes.
    min_area_um2: float = Field(default=0.02, ge=0.0,
        description="Smallest counted pore area (µm²). Noise floor.")
    max_area_um2: float = Field(default=12.0, gt=0,
        description="Largest counted pore area (µm²) — also sizes the detector. "
                    "≈3.9 µm diameter; raise for large-pored species.")
    # Sieve pores span more than two orders of magnitude in area between
    # species, so no fixed pair of limits fits them all: 12 µm² cuts off the
    # pores of tree phloem. With ``auto_area`` the two limits above are only
    # the starting values, and the analysis sets them from the pores it finds
    # in the image (pores.auto_area_bounds). The limits it used are written
    # back into the result's parameters. Off by default, so a result saved
    # before the field existed reads as the fixed limits it was made with.
    auto_area: bool = Field(default=False,
        description="Set min_area_um2 and max_area_um2 from the pores found in the image.")
    # Discrimination controls (added to separate true holes from shadows, and to
    # avoid over-splitting single pores).
    min_depth: float = Field(default=14.0, ge=0.0,
        description="Minimum local darkness (0–255 gray levels) of a real pore vs "
                    "its rim, on the raw image. Rejects soft surface shadows.")
    split_merge_factor: float = Field(default=1.8, ge=1.0,
        description="Only split a blob into multiple pores if it is larger than this "
                    "× the typical (median) pore area. Higher = less splitting.")
    exclude_edge: bool = True
    min_solidity: float = Field(default=0.5, ge=0.0, le=1.0)
    # Rejoin adjacent labels that a watershed cut from one pore (convex union,
    # no waist). See pores.merge_oversplit_labels.
    merge_oversplit: bool = Field(default=True,
        description="Rejoin watershed over-splits: adjacent fragments whose union is convex with no waist.")
    watershed: bool = Field(default=True,
        description="Split touching/merged pores by distance-transform watershed.")
    # Model route only. How a blob of the learned pore mask is divided into
    # pores: "seeds" is Builder V1's rule (probability maxima a typical radius
    # apart), "waist" cuts only where the blob pinches. None leaves the choice
    # to the model's profile ("pore_split" in its card). See pores.split_at_waists.
    split_rule: Optional[Literal["seeds", "waist"]] = Field(default=None,
        description="Model route: how touching pores are separated. None = the model's profile decides.")
    waist_ratio: float = Field(default=0.5, gt=0.0, lt=1.0,
        description="Waist rule: cut a blob only where its width falls below this "
                    "fraction of the narrower side's width. Lower = fewer cuts.")
    close_um: float = Field(default=0.05, ge=0.0,
        description="Morphological closing radius to bridge broken pore rims, µm.")

    def area_bounds_um2(self) -> tuple[float, float]:
        """Effective (min, max) pore area in µm²."""
        return float(self.min_area_um2), float(self.max_area_um2)

    @property
    def max_diameter_um(self) -> float:
        """Diameter of the largest pore, used to size the detector kernel."""
        return 2.0 * (self.max_area_um2 / 3.14159265) ** 0.5

    @property
    def min_diameter_um(self) -> float:
        return 2.0 * (self.min_area_um2 / 3.14159265) ** 0.5


class SegmentationParams(_Tolerant):
    detect_databar: bool = True
    single_tube: bool = Field(default=True,
        description="Keep only the one central sieve tube (the pore-bearing cell).")
    follow_cut_edge: bool = Field(default=True,
        description="Where a hull plate ends in open lumen (a cut plate), move the "
                    "outline out to the real edge (core/cut_edge.py). Applies to "
                    "models whose profile asks for it.")
    # Sieve-tube element diameters are ~10–50 µm (up to ~50 in lianas); bounds are
    # generous to admit small/large species while rejecting spurious regions.
    min_tube_diameter_um: float = Field(default=6.0, gt=0)
    max_tube_diameter_um: float = Field(default=50.0, gt=0)
    # What to do with material found lying over a sieve plate (see
    # core/occlusion.py). "ask" records it as undecided, for the reviewer;
    # "off" does not look for it. It needs a model with a learned plate.
    occlusion: Literal["off", "ask", "exclude", "estimate", "complete"] = Field(
        default="ask",
        description="Treatment of plate parts covered by other material.")

    def tube_area_bounds_um2(self) -> tuple[float, float]:
        lo = 3.14159265 * (self.min_tube_diameter_um / 2.0) ** 2
        hi = 3.14159265 * (self.max_tube_diameter_um / 2.0) ** 2
        return float(lo), float(hi)


class ConductivityParams(_Tolerant):
    """Inputs for sieve tube–specific conductivity k (Mullendore et al., 2010).

    Sieve element length (l) and sieve plate thickness (lp) cannot be measured
    from a face-on micrograph — Mullendore et al. took both from longitudinal
    sections — so they are supplied by the user, per species/sample. When
    ``enabled`` is off (or either value is 0) k is simply not reported.
    """

    enabled: bool = False
    sieve_element_length_um: float = Field(
        default=0.0, ge=0.0, description="l — sieve element length (µm), from longitudinal views.")
    plate_thickness_um: float = Field(
        default=0.0, ge=0.0, description="lp — sieve plate thickness (µm), from longitudinal views.")
    # Sampson pore entrance/exit resistance. This is not a choice: k is
    # always reported both with the term (Knoblauch et al. 2016
    # eq. A3; the primary figure, and the one every derived estimate uses) and
    # without it (Mullendore et al. 2010 eq. 2 as printed). The field is kept
    # so saved parameters that hold it load; its value is not read.
    entrance_correction: bool = Field(
        default=True,
        description="Kept for compatibility; k is always reported with and without the term.")
    # Count-percentile cut points for the per-pore contribution display.
    # The bottom band is whatever is left over.
    contribution_top_pct: float = Field(default=15.0, ge=0.0, le=100.0)
    contribution_mid_pct: float = Field(default=60.0, ge=0.0, le=100.0)
    # The two plate corrections. They are kept in this group because results
    # hold them here, but neither depends on
    # ``enabled`` or on l and lp: the corrected plate geometry (area, pores,
    # porosity) needs none of them. Only the corrected k does. When one is on
    # and accepted for a plate, the reported results describe the corrected
    # plate (see core/corrected.py); the measured values stay in the record.
    reconstruct_partial: bool = Field(
        default=False,
        description="Estimate the intact plate for plates that were cut through.")
    correct_tilt: bool = Field(
        default=False,
        description="Detect an angled plate and undo the foreshortening of its areas.")
    # Common-direction pore elongation of a flat plate (axis ratio), which the
    # tilt fit cannot tell from foreshortening and so divides out. 0.79 was
    # set on one species; others may differ.
    intrinsic_pore_ratio: float = Field(
        default=0.79, gt=0.0, le=1.0,
        description="Pore axis ratio a flat plate of this material already shows; 1.0 disables the zeroing.")

    def is_usable(self) -> bool:
        return bool(self.enabled and self.sieve_element_length_um > 0
                    and self.plate_thickness_um > 0)


class AnalysisParams(_Tolerant):
    """The complete, serializable parameter set for one analysis run."""

    strategy: DetectionStrategyName = DetectionStrategyName.CLASSICAL
    model_name: Optional[str] = None            # for MODEL strategy
    preprocessing: PreprocessingParams = Field(default_factory=PreprocessingParams)
    segmentation: SegmentationParams = Field(default_factory=SegmentationParams)
    pores: PoreParams = Field(default_factory=PoreParams)
    conductivity: ConductivityParams = Field(default_factory=ConductivityParams)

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
    # Share of the parent plate's conductance carried by this pore (0..1), and
    # the count-percentile band it falls in (1 = top). Both are None unless
    # conductivity was computed. Relative quantities: they are recomputed
    # whenever the plate's pore set changes.
    k_contribution_frac: Optional[float] = None
    k_contribution_band: Optional[int] = None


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


class PlateReconstructionRecord(BaseModel):
    """Estimated intact geometry of a plate that was only partly imaged.

    Every field here is an *estimate*. It sits beside the measured values and
    never replaces them, so a reader can always tell which is which. ``ok`` is
    False when the estimate was refused, in which case ``notes`` says why and
    ``conductivity_k_um2`` stays None rather than being filled with a guess.
    """

    ok: bool = False
    # "estimated": the tube-inset estimator. "drawn": the reviewer traced the
    # intact outline, so the geometry is theirs and only the missing pore
    # conductance is estimated.
    source: str = "estimated"
    reconstructed_area_um2: Optional[float] = None
    visible_fraction: Optional[float] = None
    inset_um: Optional[float] = None
    gap_uniformity: Optional[float] = None
    conductivity_k_um2: Optional[float] = None
    estimated_missing_pores: Optional[float] = None
    # Total area of those pores (µm²). None when a record lacks it.
    estimated_missing_pore_area_um2: Optional[float] = None
    # Plate conductance terms (sum of per-pore weights, Sampson form): what was
    # measured on the visible pores and what the missing part is estimated to
    # add. Kept so the tilt correction can be built on the intact estimate.
    observed_weight: Optional[float] = None
    estimated_missing_weight: Optional[float] = None
    # The same estimate without the Sampson entrance term (Mullendore eq. 2
    # as printed): k and the two plate terms it was built from.
    conductivity_k_plain_um2: Optional[float] = None
    observed_weight_plain: Optional[float] = None
    estimated_missing_weight_plain: Optional[float] = None
    # Outline of the estimated intact plate, for drawing over the image.
    reconstructed_polygon: Polygon = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class PlateTiltRecord(BaseModel):
    """How far a plate is tilted out of the viewing plane, and the resulting k.

    Like the reconstruction record, everything here is an estimate reported beside
    the measured values. ``ok`` False means no trustworthy tilt was found, which
    most often means the plate is square to the viewer.

    A compound plate divided by wall bars is treated as one surface with one
    angle: the bars carry no flow but are part of the plate, so they stay in the
    plate area rather than being excluded.
    """

    ok: bool = False
    cos_theta: Optional[float] = None
    theta_deg: Optional[float] = None
    axis_deg: Optional[float] = None
    outline_ratio: Optional[float] = None
    angle_disagreement_deg: Optional[float] = None
    orientation_signal: Optional[float] = None
    bore_offset_ratio: Optional[float] = None
    severe_bore_occlusion: bool = False
    # What every in-plane area is multiplied by to undo the foreshortening
    # (1 / cos theta). None when not ok.
    area_factor: Optional[float] = None
    corrected_plate_area_um2: Optional[float] = None
    conductivity_k_um2: Optional[float] = None
    # Same corrected k without the Sampson entrance term.
    conductivity_k_plain_um2: Optional[float] = None
    # "measured": the correction undoes the foreshortening of the measured
    # plate. "reconstructed": the intact-plate estimate was on and accepted, so
    # the correction is applied to that estimate instead (tilted plates are the
    # ones most often cut through, so the two estimates belong together).
    basis: str = "measured"
    notes: list[str] = Field(default_factory=list)


class PlateOcclusion(BaseModel):
    """Material lying over part of a sieve plate, and what was decided about it."""

    id: int
    polygon: Polygon = Field(default_factory=list)
    area_um2: float = 0.0
    # One of occlusion.TREATMENTS. "ask" is undecided and measured as "exclude".
    treatment: Literal["ask", "exclude", "estimate", "complete", "dismissed"] = "ask"
    source: MeasurementSource = MeasurementSource.AUTO
    # How much of the part lies inside the plate outline as found (µm²). That
    # much is already plate area; only the rest can add area to the plate. None
    # until worked out (occlusion.apply_treatments), read as 0: a part the app
    # finds is a notch in the outline and lies outside it.
    inside_area_um2: Optional[float] = None

    @property
    def outside_area_um2(self) -> float:
        """The part beyond the plate outline, which the outline goes around (µm²)."""
        return max(0.0, float(self.area_um2) - float(self.inside_area_um2 or 0.0))

    @property
    def position(self) -> str:
        """``inside`` the plate outline, ``outside`` it, or ``partly`` inside."""
        share = float(self.inside_area_um2 or 0.0) / self.area_um2 if self.area_um2 > 0 else 0.0
        return "inside" if share >= 0.9 else ("outside" if share <= 0.1 else "partly")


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
    # Reviewer's judgement that the plate is cut through or occluded. Relaxes
    # the reconstruction gates, which cannot tell a large cutaway from a small
    # plate in an oblique tube on geometry alone.
    partial: bool = False
    # The plate as the reviewer judges it would be without the cut or overhang,
    # traced through the missing region. Never a measurement: it drives the
    # reconstruction estimate and is exported as the ``plate_intact`` training
    # label. The measured ``polygon`` stays the visible plate.
    intact_polygon: Polygon = Field(default_factory=list)
    # The plate's cut end as the app found it: stretches of ``polygon`` that
    # border open lumen (core/cut_edge.py, cut_edges), each an open line of
    # points. Empty when none was found or none was looked for (Builder V1, or the
    # "Follow the edge of a cut plate" option off). Never a measurement: it
    # tells the cut-through estimate that the plate is cut, and where the plate
    # still meets the wall.
    cut_edges: list[Polygon] = Field(default_factory=list)
    # Sieve tube–specific conductivity k (µm²), per Mullendore et al. 2010.
    # None when the user has not supplied sieve element length / plate thickness.
    conductivity_k_um2: Optional[float] = None
    # Same k without the Sampson entrance term (Mullendore et al. 2010 eq. 2
    # as printed). ``conductivity_k_um2`` is the figure with the term.
    conductivity_k_plain_um2: Optional[float] = None
    # Summed conductance share of each contribution band [top, middle, bottom].
    # Empty unless conductivity was computed. Bands are by pore count, so these
    # shares vary per plate and are themselves a reported result.
    contribution_band_shares: list[float] = Field(default_factory=list)
    # Partial-plate estimate, when reconstruction was enabled and attempted.
    # None means it was never run; a record with ok=False means it was refused.
    reconstruction: Optional[PlateReconstructionRecord] = None
    # Angled-plate estimate, when tilt correction was enabled and attempted.
    tilt: Optional[PlateTiltRecord] = None
    # Material lying over the plate, found by the app (source auto) or drawn by
    # the reviewer (source manual). ``polygon`` is the plate outline: the
    # visible plate, extended over the occlusions treated as "complete".
    # ``area_um2`` is the area of that outline less the parts of it covered by
    # an occlusion that is left out (a drawn cover in the middle of the plate is
    # a hole, which an outline cannot show). ``visible_polygon`` and
    # ``visible_area_um2`` keep the plate as it was found, so a treatment can be
    # changed later; empty / None when the plate has no occlusion record.
    occlusions: list[PlateOcclusion] = Field(default_factory=list)
    visible_polygon: Polygon = Field(default_factory=list)
    visible_area_um2: Optional[float] = None
    # The whole plate when covered parts are included with estimated pores
    # (treatment "estimate"): area, estimated pores, their area, and k. None
    # when no part has that treatment. ``reconstructed_area_um2`` is the
    # whole-plate area; ``source`` is "covered".
    cover_estimate: Optional[PlateReconstructionRecord] = None

    def covered_area_um2(self, *treatments: str) -> float:
        """Area of the occlusions with one of ``treatments`` (all but dismissed if none given)."""
        keep = treatments or ("ask", "exclude", "estimate", "complete")
        return float(sum(o.area_um2 for o in self.occlusions if o.treatment in keep))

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
    # Outlines of detected pores the reviewer deleted. A tube or plate redraw
    # detects the pores again; one that coincides with an outline here is left
    # out, so the deletion stands (core/edits.py). Empty when there are none.
    removed_pores: list[list[tuple[float, float]]] = Field(default_factory=list)

    # Image-level aggregate over all included pores (across all plates):
    image_stats: PoreStats = Field(default_factory=PoreStats)
    warnings: list[str] = Field(default_factory=list)
    # True once a human has reviewed/edited this result (for annotation QC).
    reviewed: bool = False

    model_config = {"protected_namespaces": ()}
