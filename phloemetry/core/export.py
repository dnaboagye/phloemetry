"""Result serialization and export: JSON, CSV, Excel, annotated image, HTML report.

Every export is derived from an :class:`ImageAnalysisResult`, which already
carries the calibration and the full parameter set, so exported artifacts are
self-describing and reproducible. Batch mode aggregates one summary row per image
into a single table.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from jinja2 import Template

from .overlay import save_overlay_png
from .schema import ImageAnalysisResult
from .tubes import tube_views, view_tube_id


# --------------------------------------------------------------------------- #
# JSON (round-trippable)
# --------------------------------------------------------------------------- #
def write_result_json(result: ImageAnalysisResult, path: str | Path) -> None:
    Path(path).write_text(result.model_dump_json(indent=2), encoding="utf-8")


def read_result_json(path: str | Path) -> ImageAnalysisResult:
    return ImageAnalysisResult.model_validate_json(Path(path).read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- #
# DataFrames
# --------------------------------------------------------------------------- #
def pores_dataframe(result: ImageAnalysisResult) -> pd.DataFrame:
    rows = []
    for p in result.pores:
        rows.append({
            "pore_id": p.id, "plate_id": p.plate_id,
            "area_um2": p.area_um2, "area_px": p.area_px,
            "perimeter_um": p.perimeter_um,
            "equivalent_diameter_um": p.equivalent_diameter_um,
            "eccentricity": p.eccentricity, "solidity": p.solidity,
            "centroid_x_px": p.centroid_px[0], "centroid_y_px": p.centroid_px[1],
            "edge_touching": p.edge_touching, "excluded": p.excluded,
            "exclude_reason": p.exclude_reason, "source": p.source.value,
            # Share of the plate's conductance. Blank unless k was computed.
            "k_contribution_pct": (None if p.k_contribution_frac is None
                                   else 100.0 * p.k_contribution_frac),
            "k_contribution_band": p.k_contribution_band,
        })
    return pd.DataFrame(rows, columns=[
        "pore_id", "plate_id", "area_um2", "area_px", "perimeter_um",
        "equivalent_diameter_um", "eccentricity", "solidity",
        "centroid_x_px", "centroid_y_px", "edge_touching", "excluded",
        "exclude_reason", "source", "k_contribution_pct", "k_contribution_band"])


def _k_input(result, name: str):
    """A conductivity input, blank unless k was actually computed."""
    cp = getattr(result.params, "conductivity", None)
    if cp is None or not cp.is_usable():
        return None
    return getattr(cp, name, None)


def _k_band_low_pct(result):
    t, m = _k_input(result, "contribution_top_pct"), _k_input(result, "contribution_mid_pct")
    return None if t is None or m is None else max(0.0, 100.0 - t - m)


def _estimates(result) -> dict:
    """Image-level estimates for the summary sheet, summed over plates.

    Blank when the feature was off; ``n/a`` when it ran and was declined, so a
    blank never hides a refusal.
    """
    def _sum(items, attr, digits=4):
        vals = [getattr(x, attr, None) for x in items]
        vals = [v for v in vals if v is not None]
        return round(sum(vals), digits) if vals else "n/a"

    recs = [pl.reconstruction for pl in result.plates
            if getattr(pl, "reconstruction", None) is not None]
    good = [r for r in recs if r.ok and r.conductivity_k_um2 is not None]
    out = {"Estimated Plate Area (µm²)": "", "Estimated Intact k (µm²)": "",
           "Estimated Intact k without entrance term (µm²)": ""}
    if recs:
        out["Estimated Plate Area (µm²)"] = _sum(good, "reconstructed_area_um2")
        out["Estimated Intact k (µm²)"] = _sum(good, "conductivity_k_um2")
        out["Estimated Intact k without entrance term (µm²)"] = _sum(good, "conductivity_k_plain_um2")
    tilts = [pl.tilt for pl in result.plates if getattr(pl, "tilt", None) is not None]
    goodt = [t for t in tilts if t.ok and t.conductivity_k_um2 is not None]
    out.update({"Plate Angle (°)": "", "Tilt Corrected Plate Area (µm²)": "",
                "Tilt Corrected k (µm²)": "", "Tilt Corrected k without entrance term (µm²)": "",
                "Tilt Correction Basis": ""})
    if tilts:
        out["Plate Angle (°)"] = (round(sum(t.theta_deg for t in goodt) / len(goodt), 1)
                                  if goodt else "n/a")
        out["Tilt Corrected Plate Area (µm²)"] = _sum(goodt, "corrected_plate_area_um2")
        out["Tilt Corrected k (µm²)"] = _sum(goodt, "conductivity_k_um2")
        out["Tilt Corrected k without entrance term (µm²)"] = _sum(goodt, "conductivity_k_plain_um2")
        out["Tilt Correction Basis"] = (
            ", ".join(sorted({getattr(t, "basis", "measured") for t in goodt})) if goodt else "")
    return out


def plates_dataframe(result: ImageAnalysisResult) -> pd.DataFrame:
    rows = []
    for pl in result.plates:
        s = pl.stats
        rows.append({
            "plate_id": pl.id, "tube_id": pl.tube_id,
            "plate_area_um2": pl.area_um2, "plate_perimeter_um": pl.perimeter_um,
            "n_pores": s.count, "n_pores_excluded": s.excluded_count,
            "total_pore_area_um2": s.total_pore_area_um2,
            "porosity": pl.porosity,
            "mean_pore_area_um2": s.mean_area_um2,
            "median_pore_area_um2": s.median_area_um2,
            "sd_pore_area_um2": s.sd_area_um2,
            "min_pore_area_um2": s.min_area_um2,
            "max_pore_area_um2": s.max_area_um2,
            "conductivity_k_um2": pl.conductivity_k_um2,
            "conductivity_k_without_entrance_um2": getattr(pl, "conductivity_k_plain_um2", None),
            "sieve_plate_thickness_lp_um": _k_input(result, "plate_thickness_um"),
            "sieve_element_length_l_um": _k_input(result, "sieve_element_length_um"),
            "k_band_top_pct": _k_input(result, "contribution_top_pct"),
            "k_band_mid_pct": _k_input(result, "contribution_mid_pct"),
            "k_band_low_pct": _k_band_low_pct(result),
            "k_share_top_band": (pl.contribution_band_shares[0]
                                 if len(pl.contribution_band_shares) == 3 else None),
            "k_share_mid_band": (pl.contribution_band_shares[1]
                                 if len(pl.contribution_band_shares) == 3 else None),
            "k_share_low_band": (pl.contribution_band_shares[2]
                                 if len(pl.contribution_band_shares) == 3 else None),
        })
        # Partial-plate estimates go in their own clearly named columns, always
        # beside the measured ones. A reader skimming the sheet must never mistake
        # an estimate for a measurement.
        rc = pl.reconstruction
        rows[-1].update({
            "reconstruction_ok": None if rc is None else rc.ok,
            "reconstruction_source": None if rc is None else getattr(rc, "source", "estimated"),
            "plate_marked_partial": bool(getattr(pl, "partial", False)),
            "visible_fraction": None if rc is None else rc.visible_fraction,
            "reconstructed_plate_area_um2": None if rc is None else rc.reconstructed_area_um2,
            "conductivity_k_reconstructed_um2": None if rc is None else rc.conductivity_k_um2,
            "conductivity_k_reconstructed_without_entrance_um2":
                None if rc is None else getattr(rc, "conductivity_k_plain_um2", None),
            "estimated_missing_pores": None if rc is None else rc.estimated_missing_pores,
            "reconstruction_observed_plate_term": None if rc is None else getattr(rc, "observed_weight", None),
            "reconstruction_missing_plate_term": None if rc is None else getattr(rc, "estimated_missing_weight", None),
            "reconstruction_notes": None if rc is None else " | ".join(rc.notes),
        })
        tl = pl.tilt
        rows[-1].update({
            "tilt_detected": None if tl is None else tl.ok,
            "tilt_theta_deg": None if tl is None else tl.theta_deg,
            "tilt_cos_theta": None if tl is None else tl.cos_theta,
            "tilt_corrected_plate_area_um2": None if tl is None else tl.corrected_plate_area_um2,
            "conductivity_k_tilt_corrected_um2": None if tl is None else tl.conductivity_k_um2,
            "conductivity_k_tilt_corrected_without_entrance_um2":
                None if tl is None else getattr(tl, "conductivity_k_plain_um2", None),
            # "reconstructed" when the correction was applied to the intact-plate
            # estimate rather than the measured (possibly cut) plate.
            "tilt_basis": None if tl is None else getattr(tl, "basis", "measured"),
            # True means the corrected k is a lower bound: at this angle the plate
            # thickness hides part of every pore aperture before measurement.
            "tilt_k_is_lower_bound": None if tl is None else tl.severe_bore_occlusion,
            "tilt_notes": None if tl is None else " | ".join(tl.notes),
        })
    return pd.DataFrame(rows)


def tubes_dataframe(result: ImageAnalysisResult) -> pd.DataFrame:
    rows = [{
        "tube_id": t.id, "area_um2": t.area_um2, "perimeter_um": t.perimeter_um,
        "equivalent_diameter_um": t.equivalent_diameter_um,
        "edge_touching": t.edge_touching,
    } for t in result.tubes]
    return pd.DataFrame(rows)


def summary_row(result: ImageAnalysisResult) -> dict:
    """Image-level summary: one row for everything in the image.

    With several sieve tubes the tube columns describe the first one and the
    plate and pore columns pool all of them; :func:`summary_rows` gives one row
    per tube instead, which is what batch aggregation uses.
    """
    s = result.image_stats
    total_plate_area = sum(pl.area_um2 for pl in result.plates)
    porosity = (s.total_pore_area_um2 / total_plate_area) if total_plate_area > 0 else 0.0
    tube = result.tubes[0] if result.tubes else None
    return {
        "image": Path(result.image_path).name,
        "n_tubes": len(result.tubes),
        "n_plates": len(result.plates),
        "tube_area_um2": tube.area_um2 if tube else 0.0,
        "tube_perimeter_um": tube.perimeter_um if tube else 0.0,
        "tube_equivalent_diameter_um": tube.equivalent_diameter_um if tube else 0.0,
        "plate_area_um2": total_plate_area,
        "n_pores": s.count,
        "n_pores_excluded": s.excluded_count,
        "total_plate_area_um2": total_plate_area,
        "total_pore_area_um2": s.total_pore_area_um2,
        "porosity": porosity,
        "mean_pore_area_um2": s.mean_area_um2,
        "median_pore_area_um2": s.median_area_um2,
        "sd_pore_area_um2": s.sd_area_um2,
        "min_pore_area_um2": s.min_area_um2,
        "max_pore_area_um2": s.max_area_um2,
        "um_per_px": result.calibration.um_per_px,
        "calibration_source": result.calibration.source.value,
        "strategy": result.params.strategy.value,
    }


def summary_rows(result: ImageAnalysisResult, *, with_tube_id: bool | None = None) -> list[dict]:
    """One summary row per sieve tube (a single row for a single-tube image).

    Rows carry a ``tube_id`` after ``image`` when the image holds several
    tubes, or always with ``with_tube_id=True`` (a batch that mixes both kinds
    of image); ``n_tubes`` and ``n_plates`` stay the counts for the whole image.
    """
    views = tube_views(result)
    if with_tube_id is None:
        with_tube_id = len(views) > 1
    rows = []
    for v in views:
        row = summary_row(v)
        row["n_tubes"], row["n_plates"] = len(result.tubes), len(result.plates)
        if with_tube_id:
            row = {"image": row.pop("image"), "tube_id": view_tube_id(v), **row}
        rows.append(row)
    return rows


# --------------------------------------------------------------------------- #
# File exports
# --------------------------------------------------------------------------- #
def export_csvs(result: ImageAnalysisResult, out_dir: str | Path, stem: str) -> list[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for name, df in (("pores", pores_dataframe(result)),
                     ("plates", plates_dataframe(result)),
                     ("tubes", tubes_dataframe(result))):
        p = out_dir / f"{stem}_{name}.csv"
        df.to_csv(p, index=False)
        written.append(p)
    return written


def export_excel(result: ImageAnalysisResult, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(path, engine="openpyxl") as xl:
        pd.DataFrame(summary_rows(result)).to_excel(xl, sheet_name="summary", index=False)
        tubes_dataframe(result).to_excel(xl, sheet_name="tubes", index=False)
        plates_dataframe(result).to_excel(xl, sheet_name="plates", index=False)
        pores_dataframe(result).to_excel(xl, sheet_name="pores", index=False)
        _params_dataframe(result).to_excel(xl, sheet_name="parameters", index=False)
    return path


# --------------------------------------------------------------------------- #
# User-facing Excel report (single image = one sheet; project = Summary + per image)
# --------------------------------------------------------------------------- #
_IMG_COLS = ["ImageID", "Tube Area (µm²)", "Plate Area (µm²)", "Number of Pores",
             "Total Pore Area (µm²)", "Porosity", "Mean Pore Area (µm²)",
             "Min Pore Area (µm²)", "Max Pore Area (µm²)", "Median Pore Area (µm²)",
             "Conductivity k (µm²)", "Conductivity k without entrance term (µm²)",
             "Sieve Plate Thickness lp (µm)", "Sieve Element Length l (µm)",
             "Top Band Share of k", "Middle Band Share of k", "Bottom Band Share of k",
             "Estimated Plate Area (µm²)", "Estimated Intact k (µm²)",
             "Estimated Intact k without entrance term (µm²)",
             "Plate Angle (°)", "Tilt Corrected Plate Area (µm²)", "Tilt Corrected k (µm²)",
             "Tilt Corrected k without entrance term (µm²)", "Tilt Correction Basis"]
_PORE_COLS = ["Pore Label", "Pore Area (µm²)"]
#: Added after ImageID only when an exported image holds more than one sieve
#: tube, so the layout of single-tube exports is exactly what it has been.
TUBE_COL = "Sieve Tube"


def _img_cols(several: bool) -> list[str]:
    return [_IMG_COLS[0], TUBE_COL] + _IMG_COLS[1:] if several else list(_IMG_COLS)


def _tube_summaries(result: ImageAnalysisResult) -> list[tuple[ImageAnalysisResult, dict]]:
    """``(view, summary)`` per sieve tube; the summary names its tube."""
    out = []
    for v in tube_views(result):
        row = _image_summary(v)
        tid = view_tube_id(v)
        row[TUBE_COL] = "" if tid is None else tid
        out.append((v, row))
    return out


def image_id(result: ImageAnalysisResult) -> str:
    """The ImageID is the name of the analysed image file."""
    return Path(result.image_path).name


def _image_summary(result: ImageAnalysisResult) -> dict:
    """The summary figures of one sieve tube (a view from :func:`tube_views`).

    k is a property of one tube, so the sums below are only meaningful within
    a view; callers go through :func:`_tube_summaries`.
    """
    s = result.image_stats
    tube_area = result.tubes[0].area_um2 if result.tubes else 0.0
    plate_area = sum(pl.area_um2 for pl in result.plates)
    porosity = (s.total_pore_area_um2 / plate_area) if plate_area > 0 else 0.0
    # k is per plate; sum over plates (single-tube images have one). Blank rather
    # than 0 when the user did not supply sieve element length / plate thickness.
    ks = [pl.conductivity_k_um2 for pl in result.plates
          if getattr(pl, "conductivity_k_um2", None) is not None]
    k_total = round(sum(ks), 4) if ks else ""
    kps = [pl.conductivity_k_plain_um2 for pl in result.plates
           if getattr(pl, "conductivity_k_plain_um2", None) is not None]
    k_plain_total = round(sum(kps), 4) if kps else ""
    return {
        "ImageID": image_id(result),
        "Tube Area (µm²)": round(tube_area, 4),
        "Plate Area (µm²)": round(plate_area, 4),
        "Number of Pores": s.count,
        "Total Pore Area (µm²)": round(s.total_pore_area_um2, 4),
        "Porosity": round(porosity, 4),
        "Mean Pore Area (µm²)": round(s.mean_area_um2, 4),
        "Min Pore Area (µm²)": round(s.min_area_um2, 4),
        "Max Pore Area (µm²)": round(s.max_area_um2, 4),
        "Median Pore Area (µm²)": round(s.median_area_um2, 4),
        "Conductivity k (µm²)": k_total,
        "Conductivity k without entrance term (µm²)": k_plain_total,
        "Sieve Plate Thickness lp (µm)": _blank(_k_input(result, "plate_thickness_um")),
        "Sieve Element Length l (µm)": _blank(_k_input(result, "sieve_element_length_um")),
        "Top Band Share of k": _share(result, 0),
        "Middle Band Share of k": _share(result, 1),
        "Bottom Band Share of k": _share(result, 2),
        **_estimates(result),
    }


def _blank(v):
    return "" if v is None else v


def _share(result, i: int):
    shares = [pl.contribution_band_shares for pl in result.plates
              if len(getattr(pl, "contribution_band_shares", []) or []) == 3]
    return round(sum(x[i] for x in shares) / len(shares), 4) if shares else ""


def project_summary_df(results) -> pd.DataFrame:
    """The 'Summary' sheet: one row per sieve tube, which is one row per image
    unless an image holds several tubes (then a 'Sieve Tube' column says which)."""
    per_image = [_tube_summaries(r) for r in results]
    several = any(len(rows) > 1 for rows in per_image)
    return pd.DataFrame([row for rows in per_image for _v, row in rows],
                        columns=_img_cols(several))


def image_sheet_df(result: ImageAnalysisResult) -> pd.DataFrame:
    """Single-image sheet: the metrics on the first row, then one row per pore
    with its label and area in the last two columns.

    An image with several sieve tubes gets one such block per tube, one under
    the other, with a 'Sieve Tube' column that is filled on every row.
    """
    summaries = _tube_summaries(result)
    several = len(summaries) > 1
    cols = _img_cols(several)
    rows = []
    for view, summary in summaries:
        pores = [p for p in view.pores if not p.excluded]
        for i, p in enumerate(pores):
            row = {c: (summary[c] if i == 0 else "") for c in cols}
            row["Pore Label"] = p.id
            row["Pore Area (µm²)"] = round(p.area_um2, 4)
            rows.append(row)
        if not pores:                      # no pores: still emit the summary row
            row = {c: summary[c] for c in cols}
            row["Pore Label"] = ""
            row["Pore Area (µm²)"] = ""
            rows.append(row)
        if several:
            for row in rows[-max(1, len(pores)):]:
                row[TUBE_COL] = summary[TUBE_COL]
    return pd.DataFrame(rows, columns=cols + _PORE_COLS)


def _sanitize_sheet_name(name: str, used: set) -> str:
    for ch in r"[]:*?/\\":
        name = name.replace(ch, "-")
    name = (name or "Sheet")[:31]
    base, n = name, 1
    while name.lower() in used:
        suffix = f"~{n}"
        name = base[:31 - len(suffix)] + suffix
        n += 1
    used.add(name.lower())
    return name


def export_single_image_excel(result: ImageAnalysisResult, path: str | Path) -> Path:
    """One-sheet workbook for a single image analysis (see :func:`image_sheet_df`)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(path, engine="openpyxl") as xl:
        used: set = set()
        sheet = _sanitize_sheet_name(Path(result.image_path).stem, used)
        image_sheet_df(result).to_excel(xl, sheet_name=sheet, index=False)
    return path


def export_project_excel(results, path: str | Path) -> Path:
    """Multi-sheet workbook: a 'Summary' sheet plus one sheet per image (named by
    ImageID), each holding that image's per-pore breakdown."""
    results = list(results)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(path, engine="openpyxl") as xl:
        project_summary_df(results).to_excel(xl, sheet_name="Summary", index=False)
        used = {"summary"}
        for r in results:
            sheet = _sanitize_sheet_name(Path(r.image_path).stem, used)
            image_sheet_df(r).to_excel(xl, sheet_name=sheet, index=False)
    return path


def export_project_csv(results, path: str | Path) -> Path:
    """Project summary as a single CSV (one row per image)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    project_summary_df(list(results)).to_csv(path, index=False)
    return path


def export_single_image_csv(result: ImageAnalysisResult, path: str | Path) -> Path:
    """Single-image table (summary + per-pore rows) as CSV."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    image_sheet_df(result).to_csv(path, index=False)
    return path


# --------------------------------------------------------------------------- #
# PDF report (lightweight, via fpdf2)
# --------------------------------------------------------------------------- #
def _require_fpdf():
    try:
        from fpdf import FPDF
    except ImportError as e:  # pragma: no cover
        raise RuntimeError(
            "PDF export needs fpdf2. Install it with `pip install fpdf2`.") from e
    return FPDF


_PDF_SUBST = {"—": "-", "–": "-", "…": "...", "→": "->"}


def _pdf_text(s) -> str:
    """Make text safe for the built-in latin-1 PDF font (µm² is fine; dashes aren't)."""
    s = str(s)
    for k, v in _PDF_SUBST.items():
        s = s.replace(k, v)
    return s.encode("latin-1", "replace").decode("latin-1")


def _pdf_row(pdf, cells, widths, h=5, border=1):
    for text, w in zip(cells, widths):
        pdf.cell(w, h, _pdf_text(text), border=border)
    pdf.ln(h)


def export_single_image_pdf(result: ImageAnalysisResult, path: str | Path,
                            overlay_png: str | Path | None = None) -> Path:
    FPDF = _require_fpdf()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pdf = FPDF(orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(True, margin=15)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 14)
    pdf.cell(0, 9, _pdf_text(f"Phloemetry - {image_id(result)}"), ln=1)
    pdf.set_font("Helvetica", "", 9)
    pdf.cell(0, 6, _pdf_text(f"{result.calibration.um_per_px:.5g} um/px "
                             f"({result.calibration.source.value})  |  "
                             f"{result.created_utc[:19]}"), ln=1)
    if overlay_png and Path(overlay_png).exists():
        pdf.ln(1)
        pdf.image(str(overlay_png), w=180)
    pdf.ln(3)
    summaries = _tube_summaries(result)
    for _view, s in summaries:
        pdf.set_font("Helvetica", "B", 11)
        title = "Summary" if len(summaries) == 1 else f"Summary: sieve tube {s[TUBE_COL]}"
        pdf.cell(0, 7, _pdf_text(title), ln=1)
        pdf.set_font("Helvetica", "", 9)
        for k in _IMG_COLS:
            pdf.cell(70, 6, _pdf_text(k), border=1)
            pdf.cell(55, 6, _pdf_text(s[k]), border=1)
            pdf.ln(6)
        pdf.ln(3)
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 7, "Pores", ln=1)
    pdf.set_font("Helvetica", "B", 8)
    _pdf_row(pdf, _PORE_COLS, [30, 45], h=6)
    pdf.set_font("Helvetica", "", 8)
    for p in (x for x in result.pores if not x.excluded):
        _pdf_row(pdf, [p.id, round(p.area_um2, 4)], [30, 45])
    pdf.output(str(path))
    return path


def export_project_pdf(results, path: str | Path) -> Path:
    FPDF = _require_fpdf()
    results = list(results)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pdf = FPDF(orientation="L", unit="mm", format="A4")
    pdf.set_auto_page_break(True, margin=12)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 14)
    pdf.cell(0, 9, "Phloemetry - project results", ln=1)
    pdf.set_font("Helvetica", "", 9)
    pdf.cell(0, 6, f"{len(results)} image(s)", ln=1)
    pdf.ln(2)
    # One width per _IMG_COLS entry (A4 landscape usable width is ~273 mm).
    widths = [55, 22, 22, 17, 25, 15, 24, 22, 22, 25, 24]
    headers = _IMG_COLS

    def header():
        pdf.set_font("Helvetica", "B", 7)
        _pdf_row(pdf, headers, widths, h=6)
        pdf.set_font("Helvetica", "", 7)

    header()
    for r in results:
        summaries = _tube_summaries(r)
        for _view, s in summaries:
            if pdf.get_y() > 185:
                pdf.add_page()
                header()
            row = [s[k] for k in headers]
            name = str(row[0])
            if len(summaries) > 1:          # say which tube, inside the ImageID cell
                tag = f" [tube {s[TUBE_COL]}]"
                name = name[:40 - len(tag)] + tag
            row[0] = name[:40]              # keep the ImageID within its cell
            _pdf_row(pdf, row, widths)
    pdf.output(str(path))
    return path


def _params_dataframe(result: ImageAnalysisResult) -> pd.DataFrame:
    """Flatten the parameter set + calibration for an audit sheet."""
    flat = {
        "app_version": result.app_version,
        "created_utc": result.created_utc,
        "image_sha1": result.image_sha1,
        "strategy": result.params.strategy.value,
        "um_per_px_x": result.calibration.um_per_px_x,
        "um_per_px_y": result.calibration.um_per_px_y,
        "calibration_source": result.calibration.source.value,
        "calibration_rel_uncertainty": result.calibration.rel_uncertainty,
    }
    flat.update({f"pre.{k}": v for k, v in result.params.preprocessing.model_dump().items()})
    flat.update({f"seg.{k}": v for k, v in result.params.segmentation.model_dump().items()})
    flat.update({f"pore.{k}": v for k, v in result.params.pores.model_dump().items()})
    # Conductivity settings belong in the audit trail: the two k figures differ
    # by roughly a third, so each column says which form it is.
    cp = getattr(result.params, "conductivity", None)
    if cp is not None:
        flat.update({f"k.{k}": v for k, v in cp.model_dump().items()
                     if k != "entrance_correction"})
        flat["k.formula"] = ("Mullendore 2010 eq.2 per-pore sum; conductivity_k_um2 "
                             "includes the Sampson entrance term (8 lp + 3 pi rp), "
                             "conductivity_k_without_entrance_um2 omits it; estimates "
                             "(reconstruction, tilt, contribution shares) use the "
                             "form with the term")
    return pd.DataFrame([{"parameter": k, "value": v} for k, v in flat.items()])


_REPORT_TEMPLATE = Template("""<!doctype html>
<html><head><meta charset="utf-8"><title>Phloemetry report — {{ name }}</title>
<style>
 body{font-family:-apple-system,Segoe UI,Roboto,sans-serif;margin:2rem;color:#1a1a1a}
 h1{font-size:1.4rem} h2{font-size:1.05rem;margin-top:1.6rem;border-bottom:1px solid #ddd;padding-bottom:.2rem}
 table{border-collapse:collapse;font-size:.85rem} td,th{border:1px solid #ccc;padding:3px 8px;text-align:right}
 th{background:#f4f4f4} td:first-child,th:first-child{text-align:left}
 .kv td{border:none;padding:2px 12px 2px 0;text-align:left} img{max-width:100%;border:1px solid #ccc}
 .muted{color:#777}
</style></head><body>
<h1>Phloemetry analysis report</h1>
<table class="kv">
 <tr><td><b>Image</b></td><td>{{ name }}</td></tr>
 <tr><td><b>Analyzed</b></td><td>{{ result.created_utc }} · Phloemetry {{ result.app_version }}</td></tr>
 <tr><td><b>Calibration</b></td><td>{{ '%.5g'|format(result.calibration.um_per_px) }} µm/px
   ({{ result.calibration.source.value }}{% if result.calibration.rel_uncertainty %},
   ±{{ '%.1f'|format(result.calibration.rel_uncertainty*100) }}%{% endif %})</td></tr>
 <tr><td><b>Strategy</b></td><td>{{ result.params.strategy.value }}</td></tr>
</table>
{% if overlay_rel %}<h2>Annotated image</h2><img src="{{ overlay_rel }}">{% endif %}
<h2>Image summary</h2>
<table><tr>{% for k in summary.keys() %}<th>{{ k }}</th>{% endfor %}</tr>
<tr>{% for v in summary.values() %}<td>{{ ('%.4g'|format(v)) if v is number else v }}</td>{% endfor %}</tr></table>
<h2>Per-plate</h2>{{ plates_html }}
<h2>Pores {% if result.image_stats.excluded_count %}<span class="muted">({{ result.image_stats.excluded_count }} excluded)</span>{% endif %}</h2>{{ pores_html }}
{% if result.warnings %}<h2>Warnings</h2><ul>{% for w in result.warnings %}<li>{{ w }}</li>{% endfor %}</ul>{% endif %}
</body></html>""")


def export_report_html(result: ImageAnalysisResult, path: str | Path,
                       overlay_rel: str | None = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    html = _REPORT_TEMPLATE.render(
        name=Path(result.image_path).name, result=result,
        summary=summary_row(result), overlay_rel=overlay_rel,
        plates_html=plates_dataframe(result).round(4).to_html(index=False),
        pores_html=pores_dataframe(result).round(4).to_html(index=False),
    )
    path.write_text(html, encoding="utf-8")
    return path


def export_all(result: ImageAnalysisResult, base_image, out_dir: str | Path,
               stem: str | None = None) -> dict[str, Path]:
    """Write the full result bundle (JSON, CSVs, Excel, overlay PNG, HTML report)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = stem or Path(result.image_path).stem
    paths: dict[str, Path] = {}

    paths["json"] = out_dir / f"{stem}_result.json"
    write_result_json(result, paths["json"])
    export_csvs(result, out_dir, stem)
    paths["excel"] = export_single_image_excel(result, out_dir / f"{stem}.xlsx")
    paths["overlay"] = out_dir / f"{stem}_overlay.png"
    save_overlay_png(base_image, result, str(paths["overlay"]))
    paths["report"] = export_report_html(result, out_dir / f"{stem}_report.html",
                                          overlay_rel=paths["overlay"].name)
    return paths


# --------------------------------------------------------------------------- #
# Batch aggregation
# --------------------------------------------------------------------------- #
def aggregate_batch(results: Iterable[ImageAnalysisResult]) -> pd.DataFrame:
    """One row per sieve tube: one per image unless an image holds several, in
    which case a ``tube_id`` column appears after ``image`` for every row."""
    results = list(results)
    several = any(len(tube_views(r)) > 1 for r in results)
    return pd.DataFrame([row for r in results
                         for row in summary_rows(r, with_tube_id=several)])


def export_batch(results: list[ImageAnalysisResult], out_dir: str | Path) -> dict[str, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = aggregate_batch(results)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    csv_path = out_dir / f"batch_summary_{stamp}.csv"
    xlsx_path = out_dir / f"batch_summary_{stamp}.xlsx"
    df.to_csv(csv_path, index=False)
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as xl:
        df.to_excel(xl, sheet_name="batch_summary", index=False)
    return {"csv": csv_path, "excel": xlsx_path}
