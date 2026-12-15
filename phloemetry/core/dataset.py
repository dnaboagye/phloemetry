"""Build a machine-learning training dataset from verified analysis results.

It takes the annotations a user accumulates (each an
:class:`ImageAnalysisResult` whose polygons they reviewed/corrected) and makes a
self-contained dataset a model can train on. It writes, into an output
directory:

    <out>/
      images/                     source micrographs (copied when available)
      masks/pores_instance/<stem>.png   uint16 label image, one id per pore (Cellpose)
      masks/pores_binary/<stem>.png     0/255 pore foreground (U-Net semantic)
      masks/plate/<stem>.png            0/255 sieve-plate region
      masks/tube/<stem>.png             0/255 sieve-tube cross-section
      annotations/instances_train.json  COCO instances (pore/plate/tube)
      annotations/instances_val.json
      splits.json                 {train: [...], val: [...]}
      dataset_stats.json          counts and pore-size distribution
      README.md                   layout description

Instance masks and COCO polygons both describe the same pores, so the dataset
supports either an instance model (Cellpose) or a semantic model (U-Net).
"""

from __future__ import annotations

import json
import random
import shutil
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

from .annotations import results_to_coco
from .schema import ImageAnalysisResult


def load_results_from_dir(path: str | Path) -> list[ImageAnalysisResult]:
    """Load every ``*_result.json`` annotation sidecar in a directory."""
    path = Path(path)
    out = []
    for p in sorted(path.glob("*_result.json")):
        try:
            out.append(ImageAnalysisResult.model_validate_json(p.read_text(encoding="utf-8")))
        except Exception:
            continue
    return out


def _poly_to_int(polygon) -> np.ndarray:
    return np.array([[int(round(x)), int(round(y))] for x, y in polygon], dtype=np.int32)


def rasterize_result(result: ImageAnalysisResult, *, include_excluded: bool = False) -> dict:
    """Rasterize a result's polygons into label/binary masks.

    Returns a dict with ``pores_instance`` (uint16 label image), ``pores_binary``,
    ``plate`` and ``tube`` (all uint8 0/255) at the image's full size.
    """
    h, w = result.image_height, result.image_width
    pores_instance = np.zeros((h, w), dtype=np.uint16)
    plate = np.zeros((h, w), dtype=np.uint8)
    tube = np.zeros((h, w), dtype=np.uint8)

    for t in result.tubes:
        if len(t.polygon) >= 3:
            cv2.fillPoly(tube, [_poly_to_int(t.polygon)], 255)
    # The plate label is the freely observable plate, whatever was decided
    # about measuring a covered part: the plate as found (not extended over a
    # cover treated as "complete"), with every standing cover cut out of it,
    # including one the reviewer drew in the middle of the plate.
    for pl in result.plates:
        outline = getattr(pl, "visible_polygon", None) or pl.polygon
        if len(outline) >= 3:
            cv2.fillPoly(plate, [_poly_to_int(outline)], 255)
    for pl in result.plates:
        for o in getattr(pl, "occlusions", []) or []:
            if o.treatment != "dismissed" and len(o.polygon) >= 3:
                cv2.fillPoly(plate, [_poly_to_int(o.polygon)], 0)
    # The reviewer-traced intact plate, where one was drawn. This is the label a
    # reconstruction model needs and the visible-plate label cannot supply. Left
    # empty (all zero) on images without one, and reported so a trainer can
    # restrict that channel to labelled images.
    plate_intact = np.zeros((h, w), dtype=np.uint8)
    has_intact = False
    for pl in result.plates:
        ip = getattr(pl, "intact_polygon", None) or []
        if len(ip) >= 3:
            cv2.fillPoly(plate_intact, [_poly_to_int(ip)], 255)
            has_intact = True

    label = 1
    for pore in result.pores:
        if pore.excluded and not include_excluded:
            continue
        if len(pore.polygon) >= 3:
            cv2.fillPoly(pores_instance, [_poly_to_int(pore.polygon)], label)
            label += 1

    pores_binary = ((pores_instance > 0).astype(np.uint8)) * 255
    return {"pores_instance": pores_instance, "pores_binary": pores_binary,
            "plate": plate, "tube": tube,
            "plate_intact": plate_intact, "has_intact": has_intact}


def dataset_stats(results: list[ImageAnalysisResult], *, include_excluded: bool = False) -> dict:
    """Aggregate counts and the pore-area distribution across the dataset."""
    areas: list[float] = []
    per_image = []
    n_with_tube = n_with_plate = 0
    cal_sources: dict[str, int] = {}
    for r in results:
        incl = [p for p in r.pores if include_excluded or not p.excluded]
        areas.extend(p.area_um2 for p in incl)
        per_image.append({"image": Path(r.image_path).name, "n_pores": len(incl),
                          "n_excluded": sum(1 for p in r.pores if p.excluded)})
        n_with_tube += 1 if r.tubes else 0
        n_with_plate += 1 if r.plates else 0
        cal_sources[r.calibration.source.value] = cal_sources.get(r.calibration.source.value, 0) + 1
    a = np.array(areas, dtype=float)
    dist = {} if a.size == 0 else {
        "mean_um2": float(a.mean()), "median_um2": float(np.median(a)),
        "sd_um2": float(a.std(ddof=1)) if a.size > 1 else 0.0,
        "min_um2": float(a.min()), "max_um2": float(a.max()),
        "p10_um2": float(np.percentile(a, 10)), "p90_um2": float(np.percentile(a, 90)),
    }
    return {
        "n_images": len(results),
        "n_pores_total": int(a.size),
        "n_images_with_tube": n_with_tube,
        "n_images_with_plate": n_with_plate,
        "calibration_sources": cal_sources,
        "pore_area_distribution_um2": dist,
        "per_image": per_image,
    }


def _write_png(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), arr)


def export_training_dataset(
    results: Iterable[ImageAnalysisResult],
    out_dir: str | Path,
    *,
    val_fraction: float = 0.2,
    seed: int = 0,
    include_excluded: bool = False,
    copy_images: bool = True,
    target_um_per_px: float | None = None,
) -> dict:
    """Write a full training dataset. Returns a summary dict.

    ``results`` must be verified/accepted analyses. Images are copied when their
    ``image_path`` still exists. Split is deterministic given ``seed``.

    ``target_um_per_px`` resamples every image and its masks to one pixel size.
    A convolutional network's receptive field is fixed in pixels, so a training
    set that mixes 0.019 and 0.054 um/px shows it the same pore at 2.8x
    different sizes; normalising the set to the scale the app infers at (see
    ``ModelStrategy.training_scale``) keeps train and inference geometry the
    same. Resampled images are written as ``<stem>.png`` (greyscale, databar
    kept, as at inference) rather than copied. COCO polygons stay in original
    pixel coordinates; the U-Net does not read them.
    """
    results = [r for r in results if (r.tubes or r.pores)]
    out = Path(out_dir)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "annotations").mkdir(parents=True, exist_ok=True)

    # Deterministic train/val split by image.
    order = list(range(len(results)))
    random.Random(seed).shuffle(order)
    n_val = int(round(len(results) * val_fraction))
    val_idx = set(order[:n_val])
    train, val = [], []

    warnings: list[str] = []
    names: dict[int, str] = {}
    n_resampled = 0
    intact_labelled: list[str] = []
    for i, r in enumerate(results):
        stem = Path(r.image_path).stem
        src = Path(r.image_path)
        masks = rasterize_result(r, include_excluded=include_excluded)

        factor = 1.0
        if target_um_per_px:
            cal = r.calibration.um_per_px_x if r.calibration else 0.0
            if cal and cal > 0:
                factor = cal / target_um_per_px
        resample = abs(factor - 1.0) > 0.02
        if resample:
            nw = max(8, int(round(r.image_width * factor)))
            nh = max(8, int(round(r.image_height * factor)))
            for k in ("pores_instance", "pores_binary", "plate", "tube", "plate_intact"):
                masks[k] = cv2.resize(masks[k], (nw, nh), interpolation=cv2.INTER_NEAREST)
            n_resampled += 1

        _write_png(out / "masks" / "pores_instance" / f"{stem}.png", masks["pores_instance"])
        _write_png(out / "masks" / "pores_binary" / f"{stem}.png", masks["pores_binary"])
        _write_png(out / "masks" / "plate" / f"{stem}.png", masks["plate"])
        _write_png(out / "masks" / "tube" / f"{stem}.png", masks["tube"])
        if masks.get("has_intact"):
            _write_png(out / "masks" / "plate_intact" / f"{stem}.png", masks["plate_intact"])
            intact_labelled.append(stem)

        name = src.name
        if copy_images:
            if not src.exists():
                warnings.append(f"source image missing, not copied: {src.name}")
            elif resample:
                from .imageio import load_image
                g = load_image(src, detect_databar=False).gray
                interp = cv2.INTER_AREA if factor < 1.0 else cv2.INTER_LINEAR
                g = cv2.resize(g, (nw, nh), interpolation=interp)
                name = f"{stem}.png"
                _write_png(out / "images" / name, g)
            else:
                shutil.copy2(src, out / "images" / src.name)
        names[i] = name
        (val if i in val_idx else train).append(r)

    coco_kwargs = dict(only_included_pores=not include_excluded)
    (out / "annotations" / "instances_train.json").write_text(
        json.dumps(results_to_coco(train, **coco_kwargs), indent=2), encoding="utf-8")
    (out / "annotations" / "instances_val.json").write_text(
        json.dumps(results_to_coco(val, **coco_kwargs), indent=2), encoding="utf-8")

    idx_of = {id(r): i for i, r in enumerate(results)}
    splits = {"train": [names[idx_of[id(r)]] for r in train],
              "val": [names[idx_of[id(r)]] for r in val]}
    (out / "splits.json").write_text(json.dumps(splits, indent=2), encoding="utf-8")

    stats = dataset_stats(results, include_excluded=include_excluded)
    stats["n_train"], stats["n_val"] = len(train), len(val)
    # Carried into the model card by the trainer, and read back at inference.
    stats["train_um_per_px"] = target_um_per_px
    stats["n_resampled"] = n_resampled
    stats["intact_labelled"] = intact_labelled
    (out / "dataset_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")

    (out / "README.md").write_text(_DATASET_README, encoding="utf-8")

    return {"out_dir": str(out), "n_images": len(results),
            "n_train": len(train), "n_val": len(val),
            "n_pores": stats["n_pores_total"], "warnings": warnings}


_DATASET_README = """# Phloemetry training dataset

Generated from verified analysis results.

Layout:
- `images/` — source micrographs (copied when available).
- `masks/pores_instance/<stem>.png` — uint16 label image, one id per pore (Cellpose targets).
- `masks/pores_binary/<stem>.png` — 0/255 pore foreground (U-Net semantic target).
- `masks/plate/<stem>.png`, `masks/tube/<stem>.png` — 0/255 region masks.
- `annotations/instances_train.json`, `instances_val.json` — COCO instances
  (categories: 1=pore, 2=plate, 3=tube).
- `splits.json` — train/val image lists. `dataset_stats.json` — counts + pore-size stats.

All coordinates are image pixels; pore areas in `dataset_stats.json` are µm².
"""
