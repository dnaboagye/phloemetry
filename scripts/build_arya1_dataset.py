#!/usr/bin/env python3
"""Assemble the whole-frame region training set of "Arya 1 tube".

It is a set made by ``scripts/build_region_dataset.py`` with two additions:

* a further project of reviewed results is added (``--add DIR``, a folder of
  ``*_result.json``). Its images are split into train, validation and test on
  their own, so the earlier lists stay as they were and the earlier test images
  stay unseen;
* the plate label is marked as **reviewed** or not, per image
  (``plate_labels.json``). The plate outlines of the added project were drawn
  or checked by hand against one definition: the freely observable porous
  plate, without cut-away parts and without material lying over it. Plates of
  the earlier sets that were drawn by hand (``--plates DIR``, a folder of
  results whose plate ``source`` is ``manual``) replace the stored mask and
  count as reviewed too. Every other plate mask is the hull of the pores; the
  trainer does not learn the plate from those images.

Example:

    python scripts/build_arya1_dataset.py training_runs/arya_1/dataset \\
        --base training_runs/regions/dataset \\
        --add "<project>/annotations" \\
        --plates "<other project>/annotations"
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_region_dataset import TARGET_UM_PER_PX, _from_annotations, _resample  # noqa: E402

from phloemetry.core.schema import ImageAnalysisResult  # noqa: E402

TEST_FRACTION, VAL_FRACTION = 0.20, 0.10
KEYS = ("pores_binary", "plate", "tube")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out")
    ap.add_argument("--base", required=True)
    ap.add_argument("--add", action="append", default=[])
    ap.add_argument("--plates", action="append", default=[])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    out, base = Path(args.out), Path(args.base)
    for sub in ("images", *(f"masks/{k}" for k in KEYS)):
        (out / sub).mkdir(parents=True, exist_ok=True)
        for f in (base / sub).iterdir():
            if f.suffix == ".png":
                shutil.copy2(f, out / sub / f.name)
    splits = json.loads((base / "splits.json").read_text(encoding="utf-8"))
    sources = json.loads((base / "sources.json").read_text(encoding="utf-8"))
    reviewed: dict[str, str] = {}

    # Earlier images whose stored plate mask is a hand-drawn outline: the ones
    # that were taken from a results folder (same geometry as the stored frame)
    # and whose plate source is "manual". Images that came from an older
    # dataset carry another review of the tube, so their plate is left out.
    for folder in args.plates:
        for f in sorted(Path(folder).glob("*_result.json")):
            r = ImageAnalysisResult.model_validate_json(f.read_text(encoding="utf-8"))
            stem = Path(r.image_path).stem
            if (stem in sources and Path(sources[stem]["origin"]) == Path(folder)
                    and r.plates and r.plates[0].source.value == "manual"):
                reviewed[stem] = str(folder)

    # The added project.
    added: list[str] = []
    for spec in args.add:
        for stem, gray, masks, um, origin in _from_annotations(spec):
            if not masks["tube"].any():
                continue
            if stem in sources:
                continue            # already in an earlier list: label and split unchanged
            factor = um / TARGET_UM_PER_PX
            cv2.imwrite(str(out / "images" / f"{stem}.png"), _resample(gray, factor, False))
            for key in KEYS:
                cv2.imwrite(str(out / "masks" / key / f"{stem}.png"),
                            _resample(masks[key], factor, True))
            sources[stem] = {"origin": origin, "group": Path(origin).parent.name,
                             "source_um_per_px": um}
            reviewed[stem] = origin
            added.append(stem)
    rng = random.Random(args.seed)
    stems = sorted(added)
    rng.shuffle(stems)
    n_test = int(round(len(stems) * TEST_FRACTION))
    n_val = int(round(len(stems) * VAL_FRACTION))
    new = {"test": stems[:n_test], "val": stems[n_test:n_test + n_val],
           "train": stems[n_test + n_val:]}
    for k, v in new.items():
        splits[k] = sorted(set(splits[k]) | {f"{s}.png" for s in v})

    (out / "splits.json").write_text(json.dumps(splits, indent=2), encoding="utf-8")
    (out / "sources.json").write_text(json.dumps(sources, indent=2), encoding="utf-8")
    (out / "added_splits.json").write_text(
        json.dumps({k: sorted(v) for k, v in new.items()}, indent=2), encoding="utf-8")
    (out / "plate_labels.json").write_text(
        json.dumps({"reviewed": sorted(f"{s}.png" for s in reviewed)}, indent=2), encoding="utf-8")
    stats = {"n_images": len(sources), "n_train": len(splits["train"]),
             "n_val": len(splits["val"]), "n_test": len(splits["test"]),
             "n_added": len(added), "n_plate_reviewed": len(reviewed),
             "train_um_per_px": TARGET_UM_PER_PX, "databar": "removed"}
    (out / "dataset_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=1))
    print({k: len(v) for k, v in new.items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
