#!/usr/bin/env python3
"""Error-versus-missing-fraction sweep for partial-plate reconstruction.

Reconstruction cannot be checked against real partial plates: their intact
geometry is the unknown. So this manufactures the ground truth. It takes complete
reviewed plates, cuts a known fraction away at several angles, reconstructs, and
compares the estimated plate area and k against the true values.

The output curve is what sets the visible-fraction floor in
:mod:`phloemetry.core.reconstruct`, and is a publishable figure in its own right.

Usage:
    python scripts/validate_reconstruction.py "Test Folder A" [--l 269] [--lp 1.0]
"""

from __future__ import annotations

import argparse
import glob
import math
import statistics as st
from pathlib import Path

from phloemetry.core.conductivity import (
    conductivity_from_plate_term,
    pore_conductance_weights,
)
from phloemetry.core.export import read_result_json
from phloemetry.core.reconstruct import occlude_polygon, pores_inside, reconstruct_plate


def truth_for(plate, pores, l, lp, ec):
    w = sum(pore_conductance_weights([p.area_um2 for p in pores], lp,
                                     entrance_correction=ec))
    return plate.area_um2, conductivity_from_plate_term(w, plate.area_um2, l)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("project", help="project folder holding annotations/")
    ap.add_argument("--l", type=float, default=269.0, help="sieve element length (um)")
    ap.add_argument("--lp", type=float, default=1.0, help="plate thickness (um)")
    ap.add_argument("--entrance", action="store_true", help="use the Sampson term")
    ap.add_argument("--angles", type=int, default=6, help="cut directions per level")
    args = ap.parse_args()

    files = sorted(glob.glob(str(Path(args.project) / "annotations" / "*_result.json")))
    if not files:
        print("no annotations found")
        return 1

    levels = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60]
    rows: dict[float, list[tuple[float, float, float, float]]] = {f: [] for f in levels}
    refused: dict[float, int] = {f: 0 for f in levels}
    n_plates = 0

    for f in files:
        r = read_result_json(f)
        if not r.tubes:
            continue
        tube = r.tubes[0].polygon
        shape = (r.image_height, r.image_width)
        upp = r.calibration.um_per_px_x
        for plate in r.plates:
            ids = set(plate.pore_ids)
            pores = [p for p in r.pores if p.id in ids and not p.excluded]
            if len(pores) < 20 or len(plate.polygon) < 3 or len(tube) < 3:
                continue
            n_plates += 1
            true_area, true_k = truth_for(plate, pores, args.l, args.lp, args.entrance)
            if not true_k:
                continue
            for frac in levels:
                for a in range(args.angles):
                    ang = 2 * math.pi * a / args.angles
                    cut = occlude_polygon(plate.polygon, frac, ang)
                    kept = pores_inside(pores, cut)
                    if len(kept) < 5:
                        continue
                    res = reconstruct_plate(
                        cut, tube, kept, shape, upp,
                        element_length_um=args.l, plate_thickness_um=args.lp,
                        entrance_correction=args.entrance)
                    if not res.ok or res.k_reconstructed_um2 is None:
                        refused[frac] += 1
                        continue
                    # naive baseline: what you get if you just use the visible part
                    naive_k = conductivity_from_plate_term(
                        res.observed_weight, res.observed_area_um2, args.l)
                    rows[frac].append((
                        100 * (res.reconstructed_area_um2 - true_area) / true_area,
                        100 * (res.k_reconstructed_um2 - true_k) / true_k,
                        100 * (naive_k - true_k) / true_k if naive_k else float("nan"),
                        res.gap_uniformity))

    print(f"\n{n_plates} complete plates, {args.angles} cut directions per level, "
          f"l={args.l} um lp={args.lp} um"
          f"{' (Sampson)' if args.entrance else ''}\n")
    hdr = (f"{'cut':>5} {'n':>4} {'area err %':>22} {'k err %':>22} "
           f"{'naive k err %':>16} {"gapU":>6} {'refused':>8}")
    print(hdr)
    print("-" * len(hdr))
    for frac in levels:
        v = rows[frac]
        if not v:
            print(f"{frac*100:>4.0f}% {0:>4}   (all refused: {refused[frac]})")
            continue
        ae = [x[0] for x in v]; ke = [x[1] for x in v]
        ne = [x[2] for x in v if not math.isnan(x[2])]
        ag = [x[3] for x in v]
        def band(z):
            return (f"{st.median(z):+6.1f} [{sorted(z)[int(.1*len(z))]:+6.1f},"
                    f"{sorted(z)[min(len(z)-1,int(.9*len(z)))]:+6.1f}]")
        print(f"{frac*100:>4.0f}% {len(v):>4} {band(ae):>22} {band(ke):>22} "
              f"{st.median(ne):>+15.1f} {st.mean(ag):>6.2f} {refused[frac]:>8}")
    print("\nBrackets are the 10th to 90th percentile. 'naive' = using the visible "
          "plate as if it were whole, i.e. what the app reports today.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
