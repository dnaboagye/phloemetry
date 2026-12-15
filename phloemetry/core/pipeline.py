"""End-to-end analysis: image + calibration + params -> ImageAnalysisResult.

This is the single code path shared by the GUI, the batch CLI, and the tests, so
interactive and batch results are byte-for-byte comparable and every run is
reproducible from the recorded parameters.
"""

from __future__ import annotations

from pathlib import Path
import math
from typing import Callable, Optional

import numpy as np

from . import conductivity as conductivity_ops
from . import occlusion as occlusion_ops
from . import reconstruct as reconstruct_ops
from . import tilt as tilt_ops
from . import measure as measure_ops
from . import stats as stats_ops
from .imageio import LoadedImage, load_image
from .schema import (
    AnalysisParams,
    Calibration,
    CalibrationSource,
    DetectionStrategyName,
    ImageAnalysisResult,
    MeasurementSource,
    PlateMeasurement,
    PlateReconstructionRecord,
    PlateTiltRecord,
    PoreMeasurement,
    TubeMeasurement,
)
from .strategy import DetectionOutput, get_strategy


class UncalibratedError(ValueError):
    """Raised when analysis is attempted without a usable pixel size."""


def _filter_pore(m: measure_ops.RegionMeasurement, params: AnalysisParams,
                 pore_params=None) -> tuple[bool, str]:
    """Return (excluded, reason) for a measured pore under the current params.

    ``pore_params`` are the pore parameters the detection ran with, when they
    differ from ``params.pores`` (area limits set from the image).
    """
    p = pore_params or params.pores
    lo_um2, hi_um2 = p.area_bounds_um2()
    if p.exclude_edge and m.edge_touching:
        return True, "edge-touching (partial)"
    if m.area_um2 < lo_um2:
        return True, "below min area"
    if m.area_um2 > hi_um2:
        return True, "above max area"
    if m.solidity < p.min_solidity:
        return True, "below min solidity"
    return False, ""


def with_area_limits_used(params: AnalysisParams, used: list) -> AnalysisParams:
    """``params`` with the pore-area limits the analysis ran with written in.

    With ``pores.auto_area`` the limits are set from the image, per tube. The
    result records them, so that an export states the limits that were applied:
    the smallest lower and the largest upper limit of the tubes analysed.
    ``auto_area`` stays on in the record. Without it, or when nothing was
    found, ``params`` is returned as it is.
    """
    used = [u for u in used if u is not None]
    if not getattr(params.pores, "auto_area", False) or not used:
        return params
    out = params.model_copy(deep=True)
    out.pores.min_area_um2 = float(min(u.min_area_um2 for u in used))
    out.pores.max_area_um2 = float(max(u.max_area_um2 for u in used))
    return out


#: The per-pore resistance every derived estimate (contribution shares,
#: reconstruction, tilt) is computed with: the Sampson entrance term included,
#: as in Knoblauch et al. (2016) eq. A3. The measured k is reported both ways.
PRIMARY_ENTRANCE_CORRECTION = True


def compute_plate_conductivity(plate_area_um2: float,
                               plate_pores: list[PoreMeasurement],
                               params: AnalysisParams,
                               *, entrance_correction: bool = PRIMARY_ENTRANCE_CORRECTION,
                               ) -> Optional[float]:
    """Sieve tube–specific conductivity k (µm²) for one plate, or None.

    Uses the *included* pores only (the same set behind porosity), matching
    Mullendore et al.'s per-pore formulation. Returns None unless the user has
    supplied sieve element length and plate thickness. ``entrance_correction``
    selects the form: with the Sampson term (the primary figure) or without it
    (Mullendore et al. 2010 eq. 2 as printed).
    """
    cp = getattr(params, "conductivity", None)
    if cp is None or not cp.is_usable():
        return None
    areas = [p.area_um2 for p in plate_pores if not p.excluded]
    return conductivity_ops.sieve_tube_specific_conductivity(
        areas, plate_area_um2, cp.sieve_element_length_um, cp.plate_thickness_um,
        entrance_correction=entrance_correction)


def set_plate_conductivity(plate: PlateMeasurement,
                           plate_pores: list[PoreMeasurement],
                           params: AnalysisParams) -> None:
    """Fill both k figures of a plate (with and without the entrance term)."""
    plate.conductivity_k_um2 = compute_plate_conductivity(
        plate.area_um2, plate_pores, params, entrance_correction=True)
    plate.conductivity_k_plain_um2 = compute_plate_conductivity(
        plate.area_um2, plate_pores, params, entrance_correction=False)


def assign_pore_contributions(plate: PlateMeasurement,
                              plate_pores: list[PoreMeasurement],
                              params: AnalysisParams) -> None:
    """Set each pore's share of its plate's conductance, and the band totals.

    Mutates ``plate_pores`` and ``plate`` in place. Only the *included* pores get
    a share, matching the set that feeds k and porosity; excluded pores are reset
    to None so a pore that gets excluded does not keep a stale figure.

    Contributions are relative, so this must run after every change to the plate's
    pore set, not only at analysis time.
    """
    cp = getattr(params, "conductivity", None)
    usable = cp is not None and cp.is_usable()
    for p in plate_pores:
        p.k_contribution_frac = None
        p.k_contribution_band = None
    if not usable:
        plate.contribution_band_shares = []
        return

    included = [p for p in plate_pores if not p.excluded]
    if not included:
        plate.contribution_band_shares = []
        return

    fracs = conductivity_ops.pore_contribution_fractions(
        [p.area_um2 for p in included], cp.plate_thickness_um,
        entrance_correction=PRIMARY_ENTRANCE_CORRECTION)
    bands, shares = conductivity_ops.contribution_bands(
        fracs,
        getattr(cp, "contribution_top_pct", 15.0),
        getattr(cp, "contribution_mid_pct", 60.0))
    for p, f, b in zip(included, fracs, bands):
        p.k_contribution_frac = f
        p.k_contribution_band = b
    plate.contribution_band_shares = shares


def looks_for_cut_ends(params: AnalysisParams) -> bool:
    """Whether the cut end of a plate is looked for under these settings.

    It is for a model that draws the plate with a plate model (Arya 1) or whose
    profile follows the edge of a cut plate (``"cut_edge": "trace"``), with the
    "Follow the edge of a cut plate" option on. Never for Builder V1 or
    classical detection, whose plate is the hull of the pores.
    """
    if getattr(params, "strategy", None) != DetectionStrategyName.MODEL:
        return False
    if not bool(getattr(params.segmentation, "follow_cut_edge", True)):
        return False
    from .strategy import model_profile
    profile = model_profile(getattr(params, "model_name", None))
    return profile.get("cut_edge") == "trace" or profile.get("plate") == "refined"


def find_plate_cut_edges(gray: Optional[np.ndarray], plate: PlateMeasurement, tube_polygon,
                         plate_pores: list[PoreMeasurement], calibration: Calibration,
                         params: AnalysisParams) -> list:
    """The stretches of a plate's outline that border open lumen (its cut end).

    Works on the outline as it stands, drawn by the app or by the reviewer
    (:func:`phloemetry.core.cut_edge.cut_edges`). Empty when cut ends are not
    looked for (:func:`looks_for_cut_ends`) or none is there.
    """
    if (gray is None or len(plate.polygon) < 3 or len(tube_polygon or []) < 3
            or not looks_for_cut_ends(params)):
        return []
    from . import cut_edge as cut_edge_ops
    from .edits import footprint_mask
    shape = gray.shape[:2]
    pores = footprint_mask([p.polygon for p in plate_pores if not p.excluded], shape).astype(bool)
    if not pores.any():
        return []
    return cut_edge_ops.cut_edges(
        gray, measure_ops.polygon_to_mask(plate.polygon, shape),
        measure_ops.polygon_to_mask(tube_polygon, shape), pores, calibration)


def compute_plate_reconstruction(plate: PlateMeasurement,
                                 tube_polygon,
                                 plate_pores: list[PoreMeasurement],
                                 image_shape: tuple[int, int],
                                 um_per_px: float,
                                 params: AnalysisParams) -> Optional[PlateReconstructionRecord]:
    """Estimate the intact geometry of a partially imaged plate, or None.

    Returns None when reconstruction is switched off, so a plate that was never
    assessed is distinguishable from one that was assessed and refused (which
    comes back as a record with ``ok=False`` and the reason in ``notes``).

    The geometry (intact area, visible fraction, missing pores and their area)
    needs no conductivity input. The k of the intact plate does: it stays None
    unless sieve element length and plate thickness were supplied.
    """
    cp = getattr(params, "conductivity", None)
    if cp is None or not getattr(cp, "reconstruct_partial", False):
        return None
    usable = cp.is_usable()
    length = cp.sieve_element_length_um if usable else 0.0
    thickness = cp.plate_thickness_um if usable else 0.0
    if len(tube_polygon or []) < 3 or len(plate.polygon) < 3:
        return PlateReconstructionRecord(
            ok=False,
            notes=["No sieve tube boundary, so there is nothing to extrapolate from."])

    def _num(x):
        """NaN means "not measurable here"; store null rather than a fake number."""
        return None if x is None or (isinstance(x, float) and math.isnan(x)) else float(x)

    included = [p for p in plate_pores if not p.excluded]
    # A covered part that is left out is plate that could not be seen, like
    # the part beyond a cut: the estimate fills it with pores the same way.
    unseen = [o.polygon for o in getattr(plate, "occlusions", []) or []
              if o.treatment in occlusion_ops.LEFT_OUT and len(o.polygon) >= 3]

    def _run(entrance: bool):
        common = dict(element_length_um=length, plate_thickness_um=thickness,
                      entrance_correction=entrance)
        if len(getattr(plate, "intact_polygon", []) or []) >= 3:
            # The reviewer drew where the plate is; use it, estimate only the pores.
            return reconstruct_ops.reconstruct_from_intact(
                plate.polygon, plate.intact_polygon, tube_polygon, included,
                image_shape, um_per_px, unseen_polygons=unseen, **common), "drawn"
        return reconstruct_ops.reconstruct_plate(
            plate.polygon, tube_polygon, included, image_shape, um_per_px,
            force_partial=bool(getattr(plate, "partial", False)),
            unseen_polygons=unseen,
            cut_edges=getattr(plate, "cut_edges", None) or (), **common), "estimated"

    # The geometry is the same either way; the conductance terms, and so k,
    # differ with the entrance term. Both forms are reported, as for the
    # measured k.
    res, source = _run(PRIMARY_ENTRANCE_CORRECTION)
    plain, _ = _run(not PRIMARY_ENTRANCE_CORRECTION) if usable else (None, None)

    def _w(r, name):
        """A conductance term, or None when k was not asked for."""
        return _num(getattr(r, name, None)) if usable and r is not None else None

    return PlateReconstructionRecord(
        ok=res.ok,
        source=source,
        reconstructed_area_um2=_num(res.reconstructed_area_um2),
        visible_fraction=_num(res.visible_fraction),
        inset_um=_num(res.inset_um),
        gap_uniformity=_num(res.gap_uniformity),
        conductivity_k_um2=_w(res, "k_reconstructed_um2"),
        conductivity_k_plain_um2=_w(plain, "k_reconstructed_um2"),
        estimated_missing_pores=_num(res.estimated_missing_pores),
        estimated_missing_pore_area_um2=_num(res.estimated_missing_pore_area_um2),
        observed_weight=_w(res, "observed_weight"),
        estimated_missing_weight=_w(res, "estimated_missing_weight"),
        observed_weight_plain=_w(plain, "observed_weight"),
        estimated_missing_weight_plain=_w(plain, "estimated_missing_weight"),
        reconstructed_polygon=[(float(x), float(y)) for x, y in res.reconstructed_polygon],
        notes=list(res.warnings),
    )


def compute_plate_cover_estimate(plate: PlateMeasurement,
                                 plate_pores: list[PoreMeasurement],
                                 image_shape: tuple[int, int],
                                 um_per_px: float,
                                 params: AnalysisParams) -> Optional[PlateReconstructionRecord]:
    """The whole plate for covered parts treated as ``estimate``, or None.

    None when no covered part has that treatment. The geometry needs no
    conductivity input; k of the whole plate is filled when sieve element
    length and plate thickness were supplied.
    """
    occ = [o for o in getattr(plate, "occlusions", []) or [] if len(o.polygon) >= 3]
    wanted = [o.polygon for o in occ if o.treatment == "estimate"]
    if not wanted or len(plate.polygon) < 3:
        return None
    left_out = [o.polygon for o in occ if o.treatment in occlusion_ops.LEFT_OUT]
    cp = getattr(params, "conductivity", None)
    usable = cp is not None and cp.is_usable()
    included = [p for p in plate_pores if not p.excluded]

    def _run(entrance: bool):
        return reconstruct_ops.estimate_covered(
            plate.polygon, wanted, left_out, included, image_shape, um_per_px,
            element_length_um=cp.sieve_element_length_um if usable else 0.0,
            plate_thickness_um=cp.plate_thickness_um if usable else 0.0,
            entrance_correction=entrance, seen_area_um2=plate.area_um2)

    res = _run(PRIMARY_ENTRANCE_CORRECTION)
    plain = _run(not PRIMARY_ENTRANCE_CORRECTION) if usable else None

    def _num(x):
        return None if x is None or (isinstance(x, float) and math.isnan(x)) else float(x)

    def _w(r, name):
        return _num(getattr(r, name, None)) if usable and r is not None else None

    return PlateReconstructionRecord(
        ok=res.ok, source="covered",
        reconstructed_area_um2=_num(res.reconstructed_area_um2),
        visible_fraction=_num(res.visible_fraction),
        conductivity_k_um2=_w(res, "k_reconstructed_um2"),
        conductivity_k_plain_um2=_w(plain, "k_reconstructed_um2"),
        estimated_missing_pores=_num(res.estimated_missing_pores),
        estimated_missing_pore_area_um2=_num(res.estimated_missing_pore_area_um2),
        observed_weight=_w(res, "observed_weight"),
        estimated_missing_weight=_w(res, "estimated_missing_weight"),
        observed_weight_plain=_w(plain, "observed_weight"),
        estimated_missing_weight_plain=_w(plain, "estimated_missing_weight"),
        notes=list(res.warnings))


def whole_plate_record(plate: PlateMeasurement) -> Optional[PlateReconstructionRecord]:
    """The record the reported plate is built on beyond what was seen, or None.

    The cut-through estimate when it is on and accepted: the intact plate, in
    which a covered part that is left out is already counted as plate that was
    not seen. Otherwise the whole plate of the covered parts treated as
    ``estimate``. Never both, so nothing is added twice.
    """
    rc = getattr(plate, "reconstruction", None)
    if rc is not None and rc.ok and rc.reconstructed_area_um2:
        return rc
    ce = getattr(plate, "cover_estimate", None)
    if ce is not None and ce.ok and ce.reconstructed_area_um2:
        return ce
    return None


def compute_plate_tilt(plate: PlateMeasurement,
                       plate_pores: list[PoreMeasurement],
                       params: AnalysisParams) -> Optional[PlateTiltRecord]:
    """Estimate the plate's tilt and the k that follows from undoing it, or None.

    The stored areas are never mutated: the record holds the factor, the
    corrected plate area and the corrected k, and :mod:`phloemetry.core.corrected`
    applies them to what is reported.

    The angle and the corrected areas need no conductivity input. The corrected
    k, and the check that the plate thickness does not hide part of each pore
    at this angle, need sieve element length and plate thickness; without them
    k stays None and that check is not made (a note says so).
    """
    cp = getattr(params, "conductivity", None)
    if cp is None or not getattr(cp, "correct_tilt", False):
        return None
    usable = cp.is_usable()

    included = [p for p in plate_pores if not p.excluded]
    est = tilt_ops.estimate_tilt(
        plate.polygon, included,
        plate_thickness_um=cp.plate_thickness_um if usable else 0.0,
        intrinsic_compression=getattr(cp, "intrinsic_pore_ratio", tilt_ops.INTRINSIC_PORE_COMPRESSION))

    rec = PlateTiltRecord(
        ok=est.ok, cos_theta=est.cos_theta, theta_deg=est.theta_deg,
        axis_deg=est.axis_deg, outline_ratio=est.outline_ratio,
        angle_disagreement_deg=est.angle_disagreement_deg,
        orientation_signal=est.orientation_signal,
        bore_offset_ratio=est.bore_offset_ratio,
        severe_bore_occlusion=est.severe_bore_occlusion,
        notes=list(est.notes))
    if not est.ok:
        return rec

    # Foreshortening scales every in-plane area by cos(theta), so undoing it is a
    # single multiplier on the plate and on each pore alike.
    f = est.area_factor
    rec.area_factor = f
    # The plate the correction is applied to: the intact estimate when that is
    # on and accepted, else the whole plate of covered parts that are included
    # with estimated pores, else the plate as measured.
    rc = whole_plate_record(plate)
    on_intact = rc is not None
    basis = "measured" if rc is None else ("covered" if rc.source == "covered" else "reconstructed")
    basis_note = ("Applied to the whole plate, covered part included with estimated pores."
                  if basis == "covered"
                  else "Applied to the estimated intact plate (reconstruction on and accepted).")
    if not usable:
        # Geometry only: the corrected plate area, on the same plate as below.
        rec.basis = basis
        rec.corrected_plate_area_um2 = (rc.reconstructed_area_um2 if on_intact
                                        else plate.area_um2) * f
        if on_intact:
            rec.notes.append(basis_note)
        rec.notes.append(
            "No plate thickness was given, so whether the plate thickness hides part "
            "of each pore at this angle was not checked, and no corrected k is reported.")
        return rec
    areas_now = [p.area_um2 for p in included]
    areas_corr = [p.area_um2 * f for p in included]

    def _on_reconstruction(entrance: bool, obs_w, miss_w):
        # The visible pores are un-foreshortened exactly; the missing
        # conductance, an aggregate, is scaled by the same ratio the visible
        # pores' conductance changes by.
        obs_now = sum(conductivity_ops.pore_conductance_weights(
            areas_now, cp.plate_thickness_um, entrance_correction=entrance))
        obs_corr = sum(conductivity_ops.pore_conductance_weights(
            areas_corr, cp.plate_thickness_um, entrance_correction=entrance))
        ratio = (obs_corr / obs_now) if obs_now > 0 else f
        return conductivity_ops.conductivity_from_plate_term(
            obs_corr + miss_w * ratio, rc.reconstructed_area_um2 * f, cp.sieve_element_length_um)

    if (rc is not None and rc.ok and rc.reconstructed_area_um2
            and rc.observed_weight is not None and rc.estimated_missing_weight is not None):
        # The intact-plate estimate is on and accepted: correct that, not the
        # cut plate. Tilted plates are the ones most often truncated, so a tilt
        # correction of the visible part alone would still be a fraction of
        # the plate.
        rec.basis = basis
        rec.corrected_plate_area_um2 = rc.reconstructed_area_um2 * f
        rec.conductivity_k_um2 = _on_reconstruction(
            PRIMARY_ENTRANCE_CORRECTION, rc.observed_weight, rc.estimated_missing_weight)
        if rc.estimated_missing_weight_plain is not None:
            rec.conductivity_k_plain_um2 = _on_reconstruction(
                not PRIMARY_ENTRANCE_CORRECTION, rc.observed_weight_plain,
                rc.estimated_missing_weight_plain)
        rec.notes.append(basis_note)
        return rec
    rec.basis = "measured"
    rec.corrected_plate_area_um2 = plate.area_um2 * f
    rec.conductivity_k_um2 = conductivity_ops.sieve_tube_specific_conductivity(
        areas_corr, plate.area_um2 * f, cp.sieve_element_length_um, cp.plate_thickness_um,
        entrance_correction=PRIMARY_ENTRANCE_CORRECTION)
    rec.conductivity_k_plain_um2 = conductivity_ops.sieve_tube_specific_conductivity(
        areas_corr, plate.area_um2 * f, cp.sieve_element_length_um, cp.plate_thickness_um,
        entrance_correction=not PRIMARY_ENTRANCE_CORRECTION)
    return rec


def _inside(mask: np.ndarray, centroid_px) -> bool:
    """Whether a pixel centroid falls on a mask (off-image counts as outside)."""
    h, w = mask.shape[:2]
    x, y = int(round(centroid_px[0])), int(round(centroid_px[1]))
    return 0 <= x < w and 0 <= y < h and bool(mask[y, x])


def analyze_array(
    loaded: LoadedImage,
    calibration: Calibration,
    params: Optional[AnalysisParams] = None,
    progress: Optional[Callable[[int, str], None]] = None,
) -> ImageAnalysisResult:
    """Analyze an already-loaded image. Pure function over its inputs.

    ``progress`` (optional) receives ``(percent_0_to_100, phase_label)`` as the
    analysis proceeds — detection reports its own milestones and measurement fills
    the tail — so a GUI can drive a connected progress bar.
    """
    params = params or AnalysisParams()
    report = progress or (lambda _p, _l: None)
    if calibration is None or calibration.source == CalibrationSource.UNCALIBRATED:
        raise UncalibratedError(
            "No calibration provided. Read it from metadata, draw the scale bar, "
            "or enter µm/px before analyzing.")

    report(2, "Starting")
    gray_roi = loaded.analysis_gray()
    strategy = get_strategy(params)
    det: DetectionOutput = strategy.detect(gray_roi, calibration, params, progress=report)
    report(82, "Measuring")

    tubes: list[TubeMeasurement] = []
    plates: list[PlateMeasurement] = []
    pores: list[PoreMeasurement] = []
    warnings = list(loaded.warnings)

    next_pore_id = 1
    for idx, plate_det in enumerate(det.plates, start=1):
        tube_id = idx
        plate_id = idx

        # --- Tube measurement (parent cross-section) ---
        tm = measure_ops.measure_mask(plate_det.tube_mask, calibration)
        if tm is not None:
            tubes.append(TubeMeasurement(
                id=tube_id, area_um2=tm.area_um2, perimeter_um=tm.perimeter_um,
                equivalent_diameter_um=tm.equivalent_diameter_um,
                centroid_px=tm.centroid_px, edge_touching=tm.edge_touching,
                source=MeasurementSource.AUTO, polygon=tm.polygon))

        # --- Plate measurement ---
        # Containment: the plate lies inside the tube, and (below) every pore
        # inside the plate, whatever the detector produced.
        plate_mask = plate_det.plate_mask & plate_det.tube_mask
        if not plate_mask.any():
            plate_mask = plate_det.plate_mask
        # --- Material lying over the plate ---
        # Looked for only on a learned plate outline: the hull of the pores is
        # convex, so it covers such material by construction. The plate found
        # is the visible plate; a "complete" treatment extends it over the
        # covered parts before anything is measured.
        occlusions: list = []
        visible_polygon: list = []
        visible_area = None
        mode = getattr(params.segmentation, "occlusion", "ask")
        if getattr(plate_det, "plate_learned", False) and mode != "off":
            masks = occlusion_ops.find_occlusions(
                gray_roi, plate_mask, plate_det.tube_mask, plate_det.pore_labels > 0, calibration)
            occlusions = occlusion_ops.records_from_masks(masks, calibration, mode)
            if occlusions:
                vis = measure_ops.measure_mask(plate_mask, calibration)
                visible_polygon = vis.polygon if vis else []
                visible_area = vis.area_um2 if vis else None
                if mode == "complete":
                    plate_mask = occlusion_ops.plate_with(
                        plate_mask, masks, calibration) & plate_det.tube_mask
        pm = measure_ops.measure_mask(plate_mask, calibration)
        plate_polygon = pm.polygon if pm else []
        plate_area = pm.area_um2 if pm else 0.0
        plate_perim = pm.perimeter_um if pm else 0.0
        plate_centroid = pm.centroid_px if pm else (0.0, 0.0)

        # --- Pores within this plate ---
        plate_pore_ids: list[int] = []
        plate_pores: list[PoreMeasurement] = []
        for _lab, rm in measure_ops.measure_labels(plate_det.pore_labels, calibration):
            excluded, reason = _filter_pore(rm, params, plate_det.pore_params)
            # Drop true noise specks entirely; keep edge/other exclusions visible.
            if excluded and reason == "below min area":
                continue
            if not excluded and not _inside(plate_mask, rm.centroid_px):
                # A pore is a hole in a sieve plate; one centred outside the
                # plate is not counted, but stays visible for the reviewer.
                excluded, reason = True, "outside plate"
            pore = PoreMeasurement(
                id=next_pore_id, area_um2=rm.area_um2, area_px=rm.area_px,
                perimeter_um=rm.perimeter_um,
                equivalent_diameter_um=rm.equivalent_diameter_um,
                centroid_px=rm.centroid_px, eccentricity=rm.eccentricity,
                solidity=rm.solidity, edge_touching=rm.edge_touching,
                excluded=excluded, exclude_reason=reason,
                source=MeasurementSource.AUTO, polygon=rm.polygon, plate_id=plate_id)
            plate_pores.append(pore)
            plate_pore_ids.append(next_pore_id)
            next_pore_id += 1

        pores.extend(plate_pores)
        plate = PlateMeasurement(
            id=plate_id, area_um2=plate_area, perimeter_um=plate_perim,
            centroid_px=plate_centroid, source=MeasurementSource.AUTO,
            polygon=plate_polygon, tube_id=tube_id, pore_ids=plate_pore_ids,
            occlusions=occlusions, visible_polygon=visible_polygon,
            visible_area_um2=visible_area)
        # Nothing is seen through a cover: a pore reported under one (possible
        # where the plate was extended over it) is not counted.
        if occlusions:
            occlusion_ops.sync_pores(plate, plate_pores)
        plate.stats = stats_ops.compute_pore_stats(plate_pores)
        if occlusions:
            n_occ = len(occlusions)
            covered = sum(o.area_um2 for o in occlusions)
            warnings.append(
                f"Plate {plate_id}: {n_occ} part(s) of the plate look covered by other "
                f"material ({covered:.1f} µm²). Treatment: {mode}.")
        set_plate_conductivity(plate, plate_pores, params)
        assign_pore_contributions(plate, plate_pores, params)
        tube_poly = next((t.polygon for t in tubes if t.id == tube_id), [])
        plate.cut_edges = find_plate_cut_edges(
            gray_roi, plate, tube_poly, plate_pores, calibration, params)
        plate.reconstruction = compute_plate_reconstruction(
            plate, tube_poly, plate_pores,
            (loaded.height, loaded.width), calibration.um_per_px_x, params)
        plate.cover_estimate = compute_plate_cover_estimate(
            plate, plate_pores, (loaded.height, loaded.width), calibration.um_per_px_x, params)
        plate.tilt = compute_plate_tilt(plate, plate_pores, params)
        plates.append(plate)

    if not det.plates:
        warnings.append("No sieve tube / plate regions were detected. Try adjusting "
                        "preprocessing or draw regions manually.")
    params = with_area_limits_used(params, [p.pore_params for p in det.plates])

    result = ImageAnalysisResult(
        image_path=loaded.path, image_sha1=loaded.sha1,
        image_width=loaded.width, image_height=loaded.height,
        analysis_roi=loaded.analysis_roi,
        calibration=calibration, params=params,
        tubes=tubes, plates=plates, pores=pores,
        image_stats=stats_ops.compute_pore_stats(pores),
        warnings=warnings,
    )
    report(100, "Done")
    return result


def analyze_file(
    path: str | Path,
    calibration: Optional[Calibration] = None,
    params: Optional[AnalysisParams] = None,
    *,
    use_metadata_calibration: bool = True,
) -> ImageAnalysisResult:
    """Load ``path`` and analyze it.

    If ``calibration`` is None and ``use_metadata_calibration`` is True, the
    embedded pixel size (FEI/OME/ImageJ) is used when available. Otherwise raises
    :class:`UncalibratedError`.
    """
    params = params or AnalysisParams()
    loaded = load_image(path, detect_databar=params.segmentation.detect_databar)
    cal = calibration
    if cal is None and use_metadata_calibration:
        cal = loaded.suggested_calibration
    if cal is None:
        raise UncalibratedError(
            f"{Path(path).name}: no calibration supplied and none embedded in the file.")
    return analyze_array(loaded, cal, params)
