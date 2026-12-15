#!/usr/bin/env python3
"""Assemble the whole-frame region training set of "Builder V2 tube".

It is the set of "Arya 1 tube" (``scripts/build_arya1_dataset.py``) with one
project of reviewed results added (``--add DIR``, a folder of
``*_result.json``) and one change to the scale of a frame.

The earlier frames are all resampled to 0.12 um/px, which makes them 192 to
493 px on the long side (one is 691 px). The added images are of tree phloem,
whose sieve tubes are three to five times wider, taken at fields of view up to
207 um: at 0.12 um/px such a frame is 1,727 px wide and a tube fills the
network's canvas. A frame is therefore resampled to 0.12 um/px **or, when that
would make its long side more than ``--max-frame-px``, to the pixel size at
which the long side is exactly that many pixels**. The app applies the same
rule before it runs the model (``max_frame_px`` in the model card).

The split of the added images is read from ``--split`` (a JSON file with
``train``, ``val`` and ``test`` lists of image stems), so that the pore and
plate models can use the same lists. Stems that are in none of the lists are
left out. ``--repeat N`` writes each added training image N times into the
training list: the added project is small beside the earlier ones.

Example (the set "Builder V2 tube" was trained on):

    python scripts/build_builder_v2_dataset.py training_runs/builder_v2/dataset \\
        --base training_runs/arya_1/dataset \\
        --add "<Trees project>/annotations" \\
        --split training_runs/trees/split.json --repeat 4
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_region_dataset import TARGET_UM_PER_PX, _from_annotations, _resample  # noqa: E402

MAX_FRAME_PX = 512
KEYS = ("pores_binary", "plate", "tube")


def frame_um_per_px(um_per_px: float, shape, max_frame_px: int = MAX_FRAME_PX,
                    target: float = TARGET_UM_PER_PX) -> float:
    """The pixel size a frame is brought to before the whole-frame model sees it."""
    long_um = max(shape[:2]) * um_per_px
    return max(target, long_um / max_frame_px)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out")
    ap.add_argument("--base", required=True)
    ap.add_argument("--add", action="append", default=[])
    ap.add_argument("--split", required=True)
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--max-frame-px", type=int, default=MAX_FRAME_PX)
    args = ap.parse_args(argv)

    out, base = Path(args.out), Path(args.base)
    for sub in ("images", *(f"masks/{k}" for k in KEYS)):
        (out / sub).mkdir(parents=True, exist_ok=True)
        for f in (base / sub).iterdir():
            if f.suffix == ".png":
                shutil.copy2(f, out / sub / f.name)
    splits = json.loads((base / "splits.json").read_text(encoding="utf-8"))
    sources = json.loads((base / "sources.json").read_text(encoding="utf-8"))
    reviewed = set(json.loads((base / "plate_labels.json").read_text(encoding="utf-8"))["reviewed"])
    new = json.loads(Path(args.split).read_text(encoding="utf-8"))
    part_of = {stem: part for part, stems in new.items() for stem in stems}

    added = {"train": [], "val": [], "test": []}
    for spec in args.add:
        for stem, gray, masks, um, origin in _from_annotations(spec):
            if stem not in part_of or stem in sources or not masks["tube"].any():
                continue
            frame_um = frame_um_per_px(um, gray.shape, args.max_frame_px)
            factor = um / frame_um
            cv2.imwrite(str(out / "images" / f"{stem}.png"), _resample(gray, factor, False))
            for key in KEYS:
                cv2.imwrite(str(out / "masks" / key / f"{stem}.png"),
                            _resample(masks[key], factor, True))
            sources[stem] = {"origin": origin, "group": Path(origin).parent.name,
                             "source_um_per_px": um, "frame_um_per_px": frame_um}
            reviewed.add(f"{stem}.png")
            added[part_of[stem]].append(f"{stem}.png")
    for part, names in added.items():
        repeat = args.repeat if part == "train" else 1
        splits[part] = sorted(splits[part]) + sorted(names) * repeat

    (out / "splits.json").write_text(json.dumps(splits, indent=2), encoding="utf-8")
    (out / "sources.json").write_text(json.dumps(sources, indent=2), encoding="utf-8")
    (out / "added_splits.json").write_text(
        json.dumps({k: sorted(v) for k, v in added.items()}, indent=2), encoding="utf-8")
    (out / "plate_labels.json").write_text(
        json.dumps({"reviewed": sorted(reviewed)}, indent=2), encoding="utf-8")
    stats = {"n_images": len(sources), "n_train": len(set(splits["train"])),
             "n_train_with_repeats": len(splits["train"]),
             "n_val": len(splits["val"]), "n_test": len(splits["test"]),
             "n_added": sum(len(v) for v in added.values()), "added_repeat": args.repeat,
             "n_plate_reviewed": len(reviewed),
             "train_um_per_px": TARGET_UM_PER_PX, "max_frame_px": args.max_frame_px,
             "databar": "removed"}
    (out / "dataset_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=1))
    print({k: len(v) for k, v in added.items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
