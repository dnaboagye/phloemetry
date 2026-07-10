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
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .core import (
    AnalysisParams,
    UncalibratedError,
    analyze_file,
    calibration_from_um_per_px,
    export_all,
    export_batch,
    load_image,
)
from .core.imageio import SUPPORTED_SUFFIXES
from .version import __version__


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
    params = AnalysisParams()
    if args.no_edge_exclude:
        params.pores.exclude_edge = False
    if args.min_pore_area is not None:
        params.pores.min_area_um2 = args.min_pore_area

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
    a.add_argument("--min-pore-area", type=float, default=None, help="Min pore area (µm²).")
    a.add_argument("--no-edge-exclude", action="store_true",
                   help="Keep edge-touching pores in statistics.")
    a.set_defaults(func=cmd_analyze)

    i = sub.add_parser("info", help="Print size, databar, and embedded calibration.")
    i.add_argument("inputs", nargs="+")
    i.set_defaults(func=cmd_info)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
