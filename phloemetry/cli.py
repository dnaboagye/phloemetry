"""Batch command-line interface.

Runs the identical analysis pipeline used by the GUI, without a display, so a
folder of micrographs can be processed and aggregated into one table on any
machine (including CI). Calibration precedence: ``--um-per-px`` > embedded
metadata. Images without any calibration are skipped with a warning.

Examples
--------
    phloemetry analyze "Sample Measurements" -o out/
    phloemetry analyze img.tif --um-per-px 0.0193 -o out/
    phloemetry info img.tif
    phloemetry annotate "Training SEM Micrographs" --project my_project
    phloemetry dataset my_project -o my_dataset
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .core import (
    AnalysisParams,
    Project,
    UncalibratedError,
    analyze_file,
    calibration_from_um_per_px,
    export_all,
    export_batch,
    export_training_dataset,
    load_image,
    load_results_from_dir,
)
from .core.imageio import SUPPORTED_SUFFIXES
from .core.schema import DetectionStrategyName
from .version import __version__


def _apply_model(params: AnalysisParams, model_path: str | None) -> AnalysisParams:
    if model_path:
        params.strategy = DetectionStrategyName.MODEL
        params.model_name = model_path
    return params


def _iter_images(inputs: list[str]):
    for item in inputs:
        p = Path(item)
        if p.is_dir():
            for f in sorted(p.iterdir()):
                if f.suffix.lower() in SUPPORTED_SUFFIXES:
                    yield f
        elif p.suffix.lower() in SUPPORTED_SUFFIXES:
            yield p


def cmd_info(args) -> int:
    for f in _iter_images(args.inputs):
        img = load_image(f)
        cal = img.suggested_calibration
        cal_s = f"{cal.um_per_px:.5g} µm/px ({cal.source.value})" if cal else "none embedded"
        print(f"{f.name}: {img.width}x{img.height}px, databar={img.databar_height}px, "
              f"calibration={cal_s}")
    return 0


def cmd_analyze(args) -> int:
    params = _apply_model(AnalysisParams(), args.model)
    if args.no_edge_exclude:
        params.pores.exclude_edge = False
    # The area limits are set from each image unless one is given here.
    params.pores.auto_area = args.min_pore_area is None and args.max_pore_area is None
    if args.min_pore_area is not None:
        params.pores.min_area_um2 = args.min_pore_area
    if args.max_pore_area is not None:
        params.pores.max_area_um2 = args.max_pore_area

    cal = calibration_from_um_per_px(args.um_per_px) if args.um_per_px else None
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for f in _iter_images(args.inputs):
        try:
            result = analyze_file(f, calibration=cal, params=params)
        except UncalibratedError as e:
            print(f"SKIP {f.name}: {e}", file=sys.stderr)
            continue
        except Exception as e:  # keep batch going; report the failure
            print(f"FAIL {f.name}: {type(e).__name__}: {e}", file=sys.stderr)
            continue
        img = load_image(f)
        base = img.rgb if img.rgb is not None else img.gray
        export_all(result, base, out_dir / f.stem, stem=f.stem)
        results.append(result)
        s = result.image_stats
        print(f"OK   {f.name}: {len(result.tubes)} tube(s), {len(result.plates)} plate(s), "
              f"{s.count} pore(s) [{s.excluded_count} excluded]")

    if not results:
        print("No images analyzed.", file=sys.stderr)
        return 1
    if len(results) > 1:
        paths = export_batch(results, out_dir)
        print(f"\nBatch summary: {paths['excel']}")
    return 0


def cmd_annotate(args) -> int:
    """Analyze a folder and accumulate each result as a project annotation."""
    root = Path(args.project)
    proj = Project.open(root) if (root / "project.json").exists() else Project.create(root)
    cal = calibration_from_um_per_px(args.um_per_px) if args.um_per_px else None
    params = _apply_model(AnalysisParams(), args.model)
    params.pores.auto_area = True         # area limits set from each image
    n = 0
    for f in _iter_images(args.inputs):
        try:
            result = analyze_file(f, calibration=cal, params=params)
        except UncalibratedError as e:
            print(f"SKIP {f.name}: {e}", file=sys.stderr)
            continue
        except Exception as e:
            print(f"FAIL {f.name}: {type(e).__name__}: {e}", file=sys.stderr)
            continue
        img = load_image(f)
        proj.save_calibration(img.sha1, str(f), img.width, img.height, result.calibration)
        proj.save_result(result)
        n += 1
        print(f"OK   {f.name}: {result.image_stats.count} pore(s)")
    print(f"\nSaved {n} annotation(s) to {proj.root}. "
          f"Review/correct in the GUI, then run 'phloemetry dataset {root}'.")
    return 0 if n else 1


def cmd_dataset(args) -> int:
    """Export accumulated annotations as a training dataset."""
    src = Path(args.source)
    if (src / "project.json").exists():
        results = Project.open(src).all_results()
    elif (src / "annotations").exists():
        results = load_results_from_dir(src / "annotations")
    else:
        results = load_results_from_dir(src)
    if not results:
        print(f"No annotations (*_result.json) found under {src}.", file=sys.stderr)
        return 1
    summary = export_training_dataset(
        results, args.output, val_fraction=args.val,
        include_excluded=args.include_excluded)
    print(f"Dataset: {summary['n_images']} image(s) "
          f"({summary['n_train']} train / {summary['n_val']} val), "
          f"{summary['n_pores']} pore(s) -> {summary['out_dir']}")
    for w in summary["warnings"][:10]:
        print(f"  warn: {w}", file=sys.stderr)
    return 0


def cmd_train(args) -> int:
    """Train the pore-segmentation model from a dataset (requires torch)."""
    from .ml.train import REGION_CHANNELS, train_model, train_region_model
    if args.whole_frame:
        # The plate and tube network: whole frames at a coarse pixel size.
        try:
            card = train_region_model(args.dataset, args.output, epochs=args.epochs,
                                      batch_size=args.batch_size, canvas=args.canvas,
                                      base=args.base if args.base != 32 else 16)
        except (RuntimeError, ValueError, FileNotFoundError) as e:
            print(str(e), file=sys.stderr)
            return 1
        print(f"\nTrained region model: {Path(args.output) / 'model.onnx'}\n"
              f"validation: {card.get('validation')}\ntest: {card.get('test')}\n"
              "Name it in another model's card to use it: "
              '"profile": {"regions": "<this folder>", "plate": "pore_hull", "tube": "learned"}')
        return 0
    channels = REGION_CHANNELS if args.multi_region else ("pores_binary",)
    try:
        card = train_model(args.dataset, args.output, epochs=args.epochs,
                           batch_size=args.batch_size, crop=args.crop,
                           base=args.base, channels=channels)
    except RuntimeError as e:            # torch missing / dataset problem
        print(str(e), file=sys.stderr)
        return 1
    print(f"\nTrained model: {Path(args.output) / 'model.onnx'} "
          f"(best val Dice = {card.get('best_val_dice')})\n"
          f"Use it: phloemetry analyze <images> --model {Path(args.output) / 'model.onnx'} -o out/")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="phloemetry",
                                description="SEM sieve tube / sieve plate morphometry (batch).")
    p.add_argument("--version", action="version", version=f"phloemetry {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    a = sub.add_parser("analyze", help="Analyze image(s) or folder(s) and export results.")
    a.add_argument("inputs", nargs="+", help="Image files and/or folders.")
    a.add_argument("-o", "--output", default="phloemetry_out", help="Output directory.")
    a.add_argument("--um-per-px", type=float, default=None,
                   help="Override calibration (µm/px). Default: read from metadata.")
    a.add_argument("--min-pore-area", type=float, default=None,
                   help="Min pore area (µm²). Default: set from each image.")
    a.add_argument("--max-pore-area", type=float, default=None,
                   help="Max pore area (µm²). Default: set from each image.")
    a.add_argument("--no-edge-exclude", action="store_true",
                   help="Keep edge-touching pores in statistics.")
    a.add_argument("--model", default=None,
                   help="Path to a trained .onnx model (uses model-based detection).")
    a.set_defaults(func=cmd_analyze)

    i = sub.add_parser("info", help="Print size, databar, and embedded calibration.")
    i.add_argument("inputs", nargs="+")
    i.set_defaults(func=cmd_info)

    an = sub.add_parser("annotate",
                        help="Analyze image(s)/folder(s) and save annotations into a project.")
    an.add_argument("inputs", nargs="+", help="Image files and/or folders.")
    an.add_argument("--project", required=True, help="Project directory (created if absent).")
    an.add_argument("--um-per-px", type=float, default=None,
                    help="Override calibration (µm/px). Default: read from metadata.")
    an.add_argument("--model", default=None, help="Path to a trained .onnx model.")
    an.set_defaults(func=cmd_annotate)

    tr = sub.add_parser("train",
                        help="Train the pore model from a dataset (needs phloemetry[train]).")
    tr.add_argument("dataset", help="Dataset dir from 'phloemetry dataset'.")
    tr.add_argument("-o", "--output", default="phloemetry_model", help="Model output dir.")
    tr.add_argument("--epochs", type=int, default=100)
    tr.add_argument("--batch-size", type=int, default=8)
    tr.add_argument("--crop", type=int, default=256)
    tr.add_argument("--base", type=int, default=32,
                    help="U-Net base channel count (capacity). 32 is the shipped default; "
                         "48 or 64 give a larger model that helps the tube/plate channels.")
    tr.add_argument("--multi-region", action="store_true",
                    help="Learn tube + plate + pores (3-channel model). "
                         "Default learns pores only (1-channel).")
    tr.add_argument("--whole-frame", action="store_true",
                    help="Train the plate + tube region network on whole frames (a dataset "
                         "from scripts/build_region_dataset.py). Uses --canvas, not --crop; "
                         "--base defaults to 16.")
    tr.add_argument("--canvas", type=int, default=384,
                    help="Training canvas in pixels for --whole-frame (default 384).")
    tr.set_defaults(func=cmd_train)

    ds = sub.add_parser("dataset",
                        help="Export a training dataset from a project or annotations folder.")
    ds.add_argument("source", help="Project dir, or a folder containing *_result.json.")
    ds.add_argument("-o", "--output", default="phloemetry_dataset", help="Output directory.")
    ds.add_argument("--val", type=float, default=0.2, help="Validation fraction (0–1).")
    ds.add_argument("--include-excluded", action="store_true",
                    help="Also export edge/excluded pores.")
    ds.set_defaults(func=cmd_dataset)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
