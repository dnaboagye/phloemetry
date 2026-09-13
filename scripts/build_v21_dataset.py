#!/usr/bin/env python3
"""Assemble the Desmond_unet_v2.1 training set from every reviewed project.

Reviewed annotations only: unreviewed ones are auto-output, and v2's known
weakness was being taught the classical tube on 42% of its set. Images reviewed
in more than one project are taken once, from the project listed first below
(the most recent review). Everything is resampled to 0.0358 um/px, the scale
the app infers at.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from phloemetry.core.dataset import export_training_dataset
from phloemetry.core.project import Project

PRIORITY = ["PTRC", "Test Folder A", "Trial 1", "1m"]
TARGET_UM_PER_PX = 0.0358


def main(out: Path) -> int:
    from phloemetry.core import appconfig
    by_name = {e["name"]: e["path"] for e in appconfig.known_projects()}
    picked, seen, origin = [], set(), {}
    for name in PRIORITY:
        root = by_name.get(name)
        if not root:
            print(f"skip {name}: not registered")
            continue
        for r in Project.open(root).all_results():
            if not getattr(r, "reviewed", False):
                continue
            key = r.image_sha1 or Path(r.image_path).name
            if key in seen:
                continue
            seen.add(key)
            picked.append(r)
            origin[key] = name
    counts = {n: sum(1 for v in origin.values() if v == n) for n in PRIORITY}
    print("reviewed images taken per project:", counts, "total", len(picked))
    summary = export_training_dataset(picked, out, val_fraction=0.2, seed=0,
                                      target_um_per_px=TARGET_UM_PER_PX)
    print(json.dumps({k: v for k, v in summary.items() if k != "warnings"}, indent=1))
    for w in summary["warnings"]:
        print("warning:", w)
    (out / "sources.json").write_text(json.dumps(
        {"priority": PRIORITY, "per_project": counts, "target_um_per_px": TARGET_UM_PER_PX},
        indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("training_runs/v2_1/dataset")))
