#!/usr/bin/env python3
"""Assemble the whole-frame region training set (Desmond_unet_v3.1).

The region model sees the whole micrograph at a coarse pixel size, so every
image and mask is resampled to ``TARGET_UM_PER_PX`` with the databar removed
(the pipeline analyses the databar-free region, and so must the model).

Sources, in order; an image whose stem was already taken is skipped:

* ``--dataset DIR``: an existing dataset from ``phloemetry dataset`` or
  ``build_v21_dataset.py`` (images + masks at its own ``train_um_per_px``).
* ``--annotations SPEC`` (repeatable): a folder of ``*_result.json``. ``SPEC``
  is ``DIR[::manual][::GLOB,GLOB]``: ``manual`` keeps only results whose tube
  was drawn by hand, and the globs filter on the image stem.

The split is stratified by ``group`` (the source label) into train, validation
and a **test** list that training never reads, so that a model can be scored
on images that neither training nor model selection has seen.

Example (the set v3.1 was trained on):

    python scripts/build_v31_dataset.py training_runs/v3_1/dataset \\
        --dataset training_runs/v2_1/dataset \\
        --annotations "Sample Measurements/Training SEM Micrographs/annotations::manual::* 2m_*,* 3m_*" \\
        --annotations "<Pair Test project>/annotations"
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np

from phloemetry.core.dataset import rasterize_result
from phloemetry.core.imageio import load_image
from phloemetry.core.schema import ImageAnalysisResult

TARGET_UM_PER_PX = 0.12
TEST_FRACTION, VAL_FRACTION = 0.20, 0.08


def _group(stem: str, origin: str) -> str:
    """A coarse source label used only to stratify the split."""
    if stem.startswith("CD "):
        return "callose"
    if stem.startswith("F23SP") or "P5S1" in stem:
        return "ptrc"
    if " 2m_" in stem or " 3m_" in stem:
        return "2m3m"
    if " 1m_" in stem:
        return "1m"
    return Path(origin).parent.name or "other"


def _resample(img: np.ndarray, factor: float, mask: bool) -> np.ndarray:
    h, w = img.shape[:2]
    size = (max(16, int(round(w * factor))), max(16, int(round(h * factor))))
    if not mask:
        interp = cv2.INTER_AREA if factor < 1.0 else cv2.INTER_LINEAR
        return cv2.resize(img, size, interpolation=interp)
    soft = cv2.resize((img > 127).astype(np.float32), size, interpolation=cv2.INTER_AREA)
    return ((soft >= 0.5) * 255).astype(np.uint8)


def _from_dataset(ds: Path):
    stats = json.loads((ds / "dataset_stats.json").read_text(encoding="utf-8"))
    base_um = float(stats.get("train_um_per_px") or 0.0)
    for img_path in sorted((ds / "images").iterdir()):
        stem = img_path.stem
        masks = {}
        for key in ("pores_binary", "plate", "tube"):
            m = cv2.imread(str(ds / "masks" / key / f"{stem}.png"), cv2.IMREAD_GRAYSCALE)
            if m is None:
                break
            masks[key] = m
        else:
            loaded = load_image(img_path)
            cal = loaded.suggested_calibration
            um = cal.um_per_px if cal is not None else base_um
            if not um:
                continue
            gray = loaded.analysis_gray()
            h = gray.shape[0]
            yield stem, gray, {k: v[:h] for k, v in masks.items()}, um, str(ds)


def _from_annotations(spec: str):
    parts = spec.split("::")
    folder = Path(parts[0])
    manual = "manual" in parts[1:]
    globs = [g for p in parts[1:] if p != "manual" for g in p.split(",") if g]
    for f in sorted(folder.glob("*_result.json")):
        r = ImageAnalysisResult.model_validate_json(f.read_text(encoding="utf-8"))
        stem = Path(r.image_path).stem
        if globs and not any(fnmatch.fnmatch(stem, g) for g in globs):
            continue
        if not r.tubes or (manual and r.tubes[0].source.value != "manual"):
            continue
        if not Path(r.image_path).exists():
            print(f"skip {stem}: image not found", file=sys.stderr)
            continue
        loaded = load_image(r.image_path)
        gray = loaded.analysis_gray()
        h = gray.shape[0]
        ras = rasterize_result(r)
        masks = {k: ras[k][:h] for k in ("pores_binary", "plate", "tube")}
        yield stem, gray, masks, r.calibration.um_per_px, str(folder)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out")
    ap.add_argument("--dataset", action="append", default=[])
    ap.add_argument("--annotations", action="append", default=[])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    out = Path(args.out)
    for sub in ("images", "masks/pores_binary", "masks/plate", "masks/tube"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    seen: dict[str, dict] = {}
    sources = [(_from_dataset, Path(d)) for d in args.dataset] + \
              [(_from_annotations, a) for a in args.annotations]
    for fn, src in sources:
        for stem, gray, masks, um, origin in fn(src):
            if stem in seen or not masks["tube"].any():
                continue
            factor = um / TARGET_UM_PER_PX
            cv2.imwrite(str(out / "images" / f"{stem}.png"), _resample(gray, factor, False))
            for key, m in masks.items():
                cv2.imwrite(str(out / "masks" / key / f"{stem}.png"), _resample(m, factor, True))
            seen[stem] = {"origin": origin, "group": _group(stem, origin),
                          "source_um_per_px": um}

    by_group: dict[str, list[str]] = {}
    for stem, meta in seen.items():
        by_group.setdefault(meta["group"], []).append(stem)
    splits = {"train": [], "val": [], "test": []}
    rng = random.Random(args.seed)
    for group in sorted(by_group):
        stems = sorted(by_group[group])
        rng.shuffle(stems)
        n_test = max(1, int(round(len(stems) * TEST_FRACTION)))
        n_val = max(1, int(round(len(stems) * VAL_FRACTION)))
        splits["test"] += stems[:n_test]
        splits["val"] += stems[n_test:n_test + n_val]
        splits["train"] += stems[n_test + n_val:]
    splits = {k: [f"{s}.png" for s in sorted(v)] for k, v in splits.items()}
    (out / "splits.json").write_text(json.dumps(splits, indent=2), encoding="utf-8")
    (out / "sources.json").write_text(json.dumps(seen, indent=2), encoding="utf-8")
    stats = {"n_images": len(seen), "n_train": len(splits["train"]),
             "n_val": len(splits["val"]), "n_test": len(splits["test"]),
             "train_um_per_px": TARGET_UM_PER_PX, "databar": "removed",
             "groups": {g: len(v) for g, v in sorted(by_group.items())}}
    (out / "dataset_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
