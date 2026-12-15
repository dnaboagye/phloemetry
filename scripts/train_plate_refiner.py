#!/usr/bin/env python3
"""Train the per-tube plate model (as "Arya 1 plate" and "Builder V2 plate").

The whole-frame region model marks a plate without knowing where the pores
are, and it runs into the dark lumen behind a plate that was cut away. This
model looks at one sieve tube at a time. Its input is a square crop around the
tube (side 1.25 x the longer side of the tube's bounding box) resampled to
320 x 320 px, with three channels: the image, the pore probability of the pore
network, and the tube mask. Its output is the freely observable porous plate,
as reviewed: without cut-away parts and without material lying over the plate.

Steps (repo root):

    # 1. one .npz per reviewed plate that is not on a test list
    python scripts/train_plate_refiner.py build OUT/items \\
        --results "<project>/annotations" --results "<other project>/annotations" \\
        --splits training_runs/arya_1/dataset/splits.json \\
        --reviewed training_runs/arya_1/dataset/plate_labels.json

    # 2. train (about 30 minutes on an M1) and export
    python scripts/train_plate_refiner.py train OUT/items OUT --steps 3000
    python scripts/train_plate_refiner.py export OUT

``build`` takes the reviewed tube and plate outlines from ``*_result.json``
files and the pore map from the bundled pore network, run as the app runs it.
The crop geometry is :class:`phloemetry.ml.predictor.PlateRefiner`'s, so
training and inference cut the same square.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from phloemetry.ml.predictor import PlateRefiner  # noqa: E402

SIZE = 320


def crop(arrays, cx, cy, side, *, angle=0.0, flip=False, nearest=()):
    """Warp each array so the square (cx, cy, side), turned by ``angle``, fills SIZE x SIZE."""
    m = cv2.getRotationMatrix2D((cx, cy), angle, SIZE / side)
    m[0, 2] += SIZE / 2.0 - cx
    m[1, 2] += SIZE / 2.0 - cy
    out = []
    for i, a in enumerate(arrays):
        w = cv2.warpAffine(a, m, (SIZE, SIZE),
                           flags=cv2.INTER_NEAREST if i in nearest else cv2.INTER_LINEAR)
        out.append(w[:, ::-1] if flip else w)
    return out


def build(args) -> int:
    from phloemetry.core.imageio import load_image
    from phloemetry.core.schema import (AnalysisParams, DetectionStrategyName,
                                        ImageAnalysisResult)
    from phloemetry.core.strategy import get_strategy
    from phloemetry.paths import bundled_model_path

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    splits = json.loads(Path(args.splits).read_text(encoding="utf-8"))
    part = {Path(n).stem: k for k, names in splits.items() for n in names}
    reviewed = {Path(n).stem for n in
                json.loads(Path(args.reviewed).read_text(encoding="utf-8"))["reviewed"]}
    model = args.pore_model or bundled_model_path("Builder V1")
    strat = get_strategy(AnalysisParams(strategy=DetectionStrategyName.MODEL, model_name=model))
    n = {"train": 0, "val": 0, "skipped": 0}
    for folder in args.results:
        for f in sorted(Path(folder).glob("*_result.json")):
            r = ImageAnalysisResult.model_validate_json(f.read_text(encoding="utf-8"))
            stem = Path(r.image_path).stem
            if stem not in reviewed or part.get(stem) not in ("train", "val") or not r.plates \
                    or not r.tubes or (out / f"{stem}.npz").exists():
                n["skipped"] += 1
                continue
            loaded = load_image(r.image_path)
            gray = loaded.analysis_gray()
            shape = gray.shape

            def fill(polys):
                m = np.zeros((r.image_height, r.image_width), np.uint8)
                for p in polys:
                    if len(p) >= 3:
                        cv2.fillPoly(m, [np.round(np.array(p)).astype(np.int32)], 1)
                return m[:shape[0], :shape[1]] > 0

            tube, plate = fill([t.polygon for t in r.tubes]), fill([p.polygon for p in r.plates])
            if not tube.any() or not plate.any():
                n["skipped"] += 1
                continue
            prob = strat.pore_probability(gray, r.calibration)
            np.savez_compressed(out / f"{stem}.npz", part=part[stem], gray=gray, tube=tube,
                                plate=plate, um=float(r.calibration.um_per_px_x),
                                pore=np.clip(np.round(prob * 255), 0, 255).astype(np.uint8))
            n[part[stem]] += 1
            print(part[stem], stem, flush=True)
    print(n)
    return 0


def load(items: Path, part: str) -> list[dict]:
    out = []
    for f in sorted(items.glob("*.npz")):
        z = np.load(f, allow_pickle=True)
        if str(z["part"]) == part:
            out.append(dict(stem=f.stem, gray=z["gray"], pore=z["pore"],
                            tube=z["tube"].astype(np.uint8) * 255,
                            plate=z["plate"].astype(np.uint8) * 255,
                            sq=PlateRefiner.square(z["tube"])))
    return out


def sampler(data: list[dict], seed: int = 0):
    rng = random.Random(seed)
    nrng = np.random.default_rng(seed)

    def sample():
        it = data[rng.randrange(len(data))]
        cx, cy, side = it["sq"]
        side *= math.exp(rng.uniform(math.log(0.85), math.log(1.25)))
        cx += rng.uniform(-0.08, 0.08) * side
        cy += rng.uniform(-0.08, 0.08) * side
        g, p, t, y = crop([it["gray"], it["pore"], it["tube"], it["plate"]], cx, cy, side,
                          angle=rng.uniform(0, 360), flip=rng.random() < 0.5, nearest=(2, 3))
        g = g.astype(np.float32) / 255.0
        p = p.astype(np.float32) / 255.0
        # The tube the app hands over is a found one: a little too large or too small.
        k = rng.randint(-6, 6)
        if k:
            se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * abs(k) + 1,) * 2)
            t = cv2.dilate(t, se) if k > 0 else cv2.erode(t, se)
        g = np.clip((g - 0.5) * rng.uniform(0.7, 1.4) + 0.5 + rng.uniform(-0.1, 0.1), 0, 1)
        g = g ** rng.uniform(0.7, 1.4)
        if rng.random() < 0.2:
            g = cv2.GaussianBlur(np.ascontiguousarray(g), (0, 0), rng.uniform(0.5, 1.2))
        if rng.random() < 0.3:
            g = np.clip(g + nrng.normal(0, rng.uniform(0.01, 0.04), g.shape).astype(np.float32), 0, 1)
        if rng.random() < 0.3:              # the pore map is not exact either
            p = np.clip(p * rng.uniform(0.7, 1.0)
                        + nrng.normal(0, 0.03, p.shape).astype(np.float32), 0, 1)
        x = np.stack([g, p, (t > 127).astype(np.float32)]).astype(np.float32)
        return np.ascontiguousarray(x), np.ascontiguousarray((y > 127).astype(np.float32))[None]

    return sample


def build_model():
    from phloemetry.ml.unet import ContextUNet
    return ContextUNet(base=16, out_channels=1, in_channels=3)


def val_iou(model, val, dev) -> list[float]:
    import torch
    out = []
    for it in val:
        g, p, t, y = crop([it["gray"], it["pore"], it["tube"], it["plate"]], *it["sq"], nearest=(2, 3))
        x = np.stack([g, p, t]).astype(np.float32) / 255.0
        with torch.no_grad():
            pr = torch.sigmoid(model(torch.from_numpy(x)[None].to(dev)))[0, 0].cpu().numpy() >= 0.5
        pr &= t > 127
        y = y > 127
        out.append(float((pr & y).sum() / max(1, (pr | y).sum())))
    return out


def train(args) -> int:
    import torch
    items, out = Path(args.items), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    data, val = load(items, "train"), load(items, "val")
    print(f"train {len(data)} val {len(val)} device {dev} steps {args.steps}", flush=True)
    torch.manual_seed(args.seed)
    sample = sampler(data, args.seed)
    model = build_model().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.steps, pct_start=0.1)
    bce = torch.nn.BCEWithLogitsLoss()
    best, run, t0 = None, [], time.time()
    for step in range(1, args.steps + 1):
        model.train()
        batch = [sample() for _ in range(args.batch_size)]
        x = torch.from_numpy(np.stack([s[0] for s in batch])).to(dev)
        y = torch.from_numpy(np.stack([s[1] for s in batch])).to(dev)
        logit = model(x)
        prob = torch.sigmoid(logit)
        dice = 1 - (2 * (prob * y).sum((1, 2, 3)) + 1) / (prob.sum((1, 2, 3)) + y.sum((1, 2, 3)) + 1)
        loss = bce(logit, y) + dice.mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        run.append(loss.item())
        if step % args.val_every == 0 or step == args.steps:
            model.eval()
            v = val_iou(model, val, dev)
            print(f"step {step}/{args.steps} loss {np.mean(run[-args.val_every:]):.4f} "
                  f"val IoU mean {np.mean(v):.4f} median {np.median(v):.4f} min {np.min(v):.3f} "
                  f"{time.time() - t0:.0f}s", flush=True)
            # The first third of the schedule is too early to keep a checkpoint.
            if step >= args.steps // 3 and (best is None or np.mean(v) > best["plate_iou_mean"]):
                best = dict(plate_iou_mean=float(np.mean(v)), plate_iou_median=float(np.median(v)),
                            step=step, n=len(v))
                torch.save(dict(model=model.state_dict(), val=best, n_train=len(data)), out / "plate_best.pt")
    print("done; best", best, flush=True)
    return 0


def export(args) -> int:
    import torch
    out = Path(args.out)
    ck = torch.load(out / "plate_best.pt", map_location="cpu")
    model = build_model()
    model.load_state_dict(ck["model"])
    model.eval()
    torch.onnx.export(model, torch.zeros(1, 3, SIZE, SIZE), str(out / "model.onnx"), dynamo=False,
                      input_names=["x"], output_names=["y"], opset_version=13,
                      dynamic_axes={"x": {0: "N"}, "y": {0: "N"}})
    print("exported", out / "model.onnx", ck["val"])
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("out")
    b.add_argument("--results", action="append", required=True)
    b.add_argument("--splits", required=True)
    b.add_argument("--reviewed", required=True)
    b.add_argument("--pore-model", default=None)
    t = sub.add_parser("train")
    t.add_argument("items")
    t.add_argument("out")
    t.add_argument("--steps", type=int, default=3000)
    t.add_argument("--batch-size", type=int, default=8)
    t.add_argument("--lr", type=float, default=2e-3)
    t.add_argument("--val-every", type=int, default=200)
    t.add_argument("--seed", type=int, default=0)
    e = sub.add_parser("export")
    e.add_argument("out")
    args = ap.parse_args(argv)
    return {"build": build, "train": train, "export": export}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
