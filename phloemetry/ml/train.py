"""Train the segmentation networks and export them to ONNX.

Two trainers live here: :func:`train_model` (the pore U-Net, and the older
three-channel variant, on native-scale crops) and :func:`train_region_model`
(the whole-frame plate and tube network). The original notes follow.

Train the pore-segmentation U-Net and export it to ONNX.

Developer-only (PyTorch, the ``phloemetry[train]`` extra). Reads a dataset built
by :func:`phloemetry.core.dataset.export_training_dataset` (images + binary pore
masks + split), trains the U-Net, and writes ``<out>/model.onnx`` plus a
``model_card.json`` with metrics and provenance. The ONNX model is what the app
loads for model-based detection.

Usage:
    phloemetry train <dataset_dir> -o <model_out> [--epochs 100]
"""

from __future__ import annotations

import json
import random
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from ..version import __version__

# Channel order for the multi-region model. Each key names the
# mask subdirectory under ``<dataset>/masks/`` that supplies that output channel.
# The order here IS the model's output-channel order and must match the predictor.
REGION_CHANNELS = ("pores_binary", "plate", "tube")
_MASK_SUBDIR = {"pores_binary": "pores_binary", "plate": "plate", "tube": "tube"}


def _require_torch():
    try:
        import torch  # noqa: F401
    except ImportError as e:  # pragma: no cover
        raise RuntimeError(
            "Training requires PyTorch. Install the developer extra:\n"
            "    pip install 'phloemetry[train]'") from e


class PoreDataset:
    """Yields ``(image, target)`` crops, where ``target`` has one channel per
    entry in ``channels`` (each a 0/1 mask). Torch is imported lazily.

    ``channels`` defaults to pores only; the
    multi-region model passes :data:`REGION_CHANNELS` to also learn the plate and
    tube. Every channel is cropped and augmented identically to the image.
    """

    def __init__(self, dataset_dir: Path, names: list[str], crop: int = 256,
                 augment: bool = True, channels: tuple[str, ...] = ("pores_binary",)):
        self.dir = Path(dataset_dir)
        self.names = names
        self.crop = crop
        self.augment = augment
        self.channels = tuple(channels)

    def __len__(self):
        return len(self.names)

    def _load(self, name: str):
        stem = Path(name).stem
        img = cv2.imread(str(self.dir / "images" / name), cv2.IMREAD_GRAYSCALE)
        if img is None:  # fall back to any matching stem
            cands = list((self.dir / "images").glob(stem + ".*"))
            img = cv2.imread(str(cands[0]), cv2.IMREAD_GRAYSCALE) if cands else None
        masks = []
        for ch in self.channels:
            m = cv2.imread(str(self.dir / "masks" / _MASK_SUBDIR[ch] / f"{stem}.png"),
                           cv2.IMREAD_GRAYSCALE)
            masks.append(m)
        return img, masks

    def __getitem__(self, idx):
        import torch
        nch = len(self.channels)
        img, masks = self._load(self.names[idx])
        if img is None or any(m is None for m in masks):
            c = self.crop                                   # empty sample; skip-safe
            return torch.zeros(1, c, c), torch.zeros(nch, c, c)
        h, w = img.shape
        c = min(self.crop, h, w)
        y0 = random.randint(0, h - c) if h > c else 0
        x0 = random.randint(0, w - c) if w > c else 0
        img = img[y0:y0 + c, x0:x0 + c].astype(np.float32) / 255.0
        chans = [(m[y0:y0 + c, x0:x0 + c] > 127).astype(np.float32) for m in masks]
        if self.augment:
            if random.random() < 0.5:
                img = img[:, ::-1].copy()
                chans = [m[:, ::-1].copy() for m in chans]
            if random.random() < 0.5:
                img = img[::-1].copy()
                chans = [m[::-1].copy() for m in chans]
            k = random.randint(0, 3)
            img = np.rot90(img, k).copy()
            chans = [np.rot90(m, k).copy() for m in chans]
        target = np.stack(chans, axis=0)                    # (C, c, c)
        return torch.from_numpy(img)[None], torch.from_numpy(target)


def _dice(pred, target, eps: float = 1e-6):
    """Per-channel Dice, averaged over channels. Both are (N, C, H, W)."""
    p = (pred > 0.5).float()
    dims = (0, 2, 3)                                         # keep the channel axis
    inter = (p * target).sum(dim=dims)
    denom = p.sum(dim=dims) + target.sum(dim=dims)
    dice = (2 * inter + eps) / (denom + eps)
    return dice                                             # (C,) tensor


def train_model(dataset_dir: str | Path, out_dir: str | Path, *,
                epochs: int = 100, batch_size: int = 8, lr: float = 1e-3,
                crop: int = 256, base: int = 32, seed: int = 0,
                channels: tuple[str, ...] = ("pores_binary",)) -> dict:
    """Train the U-Net and export ONNX + model card. Returns the model card dict.

    ``channels`` lists the output masks in channel order. The default trains a
    pore-only model. Pass :data:`REGION_CHANNELS` to train the
    multi-region model that predicts [pore, plate, tube] directly.
    """
    _require_torch()
    import torch
    from torch.utils.data import DataLoader

    from .unet import UNet

    channels = tuple(channels)
    n_ch = len(channels)
    torch.manual_seed(seed)
    random.seed(seed)
    dataset_dir, out_dir = Path(dataset_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    splits = json.loads((dataset_dir / "splits.json").read_text())
    train_names, val_names = splits.get("train", []), splits.get("val", [])
    if not train_names:
        raise ValueError(f"No training images in {dataset_dir}/splits.json")

    if torch.cuda.is_available():
        device = "cuda"
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        device = "mps"                      # Apple Silicon GPU (Metal)
    else:
        device = "cpu"
    print(f"training on: {device}  |  channels: {channels}")
    tr = DataLoader(PoreDataset(dataset_dir, train_names, crop, True, channels),
                    batch_size=batch_size, shuffle=True, drop_last=False)
    va = DataLoader(PoreDataset(dataset_dir, val_names, crop, False, channels),
                    batch_size=1, shuffle=False) if val_names else None

    model = UNet(base=base, out_channels=n_ch).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    bce = torch.nn.BCEWithLogitsLoss()
    best_dice, best_state, best_per_ch = -1.0, None, None

    for ep in range(1, epochs + 1):
        model.train()
        losses = []
        for img, m in tr:
            img, m = img.to(device), m.to(device)
            opt.zero_grad()
            logit = model(img)
            prob = torch.sigmoid(logit)
            dice_loss = 1 - (2 * (prob * m).sum() + 1) / (prob.sum() + m.sum() + 1)
            loss = bce(logit, m) + dice_loss
            loss.backward()
            opt.step()
            losses.append(loss.item())
        per_ch = _validate(model, va, device, n_ch) if va else None
        val_dice = float(np.mean(per_ch)) if per_ch is not None else float("nan")
        detail = "" if per_ch is None else "  [" + ", ".join(
            f"{c}={d:.3f}" for c, d in zip(channels, per_ch)) + "]"
        print(f"epoch {ep:3d}/{epochs}  loss={np.mean(losses):.4f}  "
              f"val_dice={val_dice:.4f}{detail}")
        if va and val_dice > best_dice:
            best_dice = val_dice
            best_per_ch = per_ch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    onnx_path = out_dir / "model.onnx"
    _export_onnx(model.to("cpu"), "cpu", onnx_path)     # export on CPU for portability

    # Channel key -> human label used in the model card.
    _label = {"pores_binary": "pore", "plate": "plate", "tube": "tube"}
    ch_labels = [_label.get(c, c) for c in channels]
    per_ch_dice = (None if best_per_ch is None
                   else {lbl: round(float(d), 4) for lbl, d in zip(ch_labels, best_per_ch)})
    card = {
        "name": out_dir.name,
        "app_version": __version__,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "arch": "unet", "base_channels": base, "input": "1x1xHxW float [0,1]",
        "output_channels": ch_labels,
        "output": " + ".join(ch_labels) + " foreground probability (independent sigmoids)",
        "epochs": epochs, "crop": crop, "lr": lr,
        "n_train": len(train_names), "n_val": len(val_names),
        "best_val_dice": None if best_dice < 0 else round(best_dice, 4),
        "val_dice_per_channel": per_ch_dice,
        "dataset_dir": str(dataset_dir),
    }
    # The pixel size the set was normalised to. Inference resamples finer images
    # to it (ModelStrategy.training_scale), so a card without it degrades
    # silently on fine-scale material.
    try:
        st = json.loads((dataset_dir / "dataset_stats.json").read_text(encoding="utf-8"))
        if st.get("train_um_per_px"):
            card["train_um_per_px"] = float(st["train_um_per_px"])
            card["train_um_per_px_note"] = (
                "Pixel size every training image was resampled to "
                f"({st.get('n_resampled', 0)} of {st.get('n_images', '?')} images "
                "needed resampling). Inference resamples finer images to this scale.")
    except (OSError, ValueError):
        pass
    (out_dir / "model_card.json").write_text(json.dumps(card, indent=2), encoding="utf-8")
    print(f"\nSaved {onnx_path}\nModel card: {out_dir / 'model_card.json'}")
    return card


def _validate(model, loader, device, n_ch: int) -> np.ndarray:
    """Return per-channel mean Dice over the validation set, shape ``(n_ch,)``."""
    import torch
    model.eval()
    acc = np.zeros(n_ch, dtype=np.float64)
    count = 0
    with torch.no_grad():
        for img, m in loader:
            img, m = img.to(device), m.to(device)
            prob = torch.sigmoid(model(img))
            acc += _dice(prob, m).cpu().numpy()
            count += 1
    return acc / count if count else np.full(n_ch, np.nan)


def _export_onnx(model, device, path: Path):
    import torch
    model.eval()
    dummy = torch.zeros(1, 1, 256, 256, device=device)
    kwargs = dict(input_names=["x"], output_names=["y"], opset_version=13,
                  dynamic_axes={"x": {2: "H", 3: "W"}, "y": {2: "H", 3: "W"}})
    try:
        # Legacy (TorchScript) exporter — avoids the onnxscript dependency that the
        # new dynamo exporter pulls in on torch >= 2.x.
        torch.onnx.export(model, dummy, str(path), dynamo=False, **kwargs)
    except TypeError:
        torch.onnx.export(model, dummy, str(path), **kwargs)


# --------------------------------------------------------------------------- #
# Whole-frame region model (plate + tube)
# --------------------------------------------------------------------------- #
#: Output-channel order of the whole-frame region model. Written to the model
#: card as ``output_channels``; ``ModelStrategy`` looks the channels up by name.
REGION_CHANNELS = ("plate", "tube")


class WholeFrameDataset:
    """Whole micrographs at the dataset's coarse pixel size, on a fixed canvas.

    Each sample is the full frame under a random rotation, scale, shift and
    mirror, so the network always sees the tube together with its neighbours.
    A crop only happens when a frame is larger than the canvas.
    """

    def __init__(self, dataset_dir: Path, names: list[str], canvas: int = 384,
                 channels: tuple[str, ...] = REGION_CHANNELS,
                 plate_reviewed: Optional[set] = None):
        self.dir, self.names, self.canvas = Path(dataset_dir), names, canvas
        self.channels = tuple(channels)
        # Names whose plate mask is a reviewed outline. None: all of them. On
        # the others the plate channel carries no loss (see train_region_model).
        self.plate_reviewed = plate_reviewed
        self._cache: dict[str, tuple] = {}

    def has_plate(self, name: str) -> bool:
        return self.plate_reviewed is None or name in self.plate_reviewed

    def __len__(self):
        return len(self.names)

    def load(self, name: str):
        if name not in self._cache:
            stem = Path(name).stem
            img = cv2.imread(str(self.dir / "images" / name), cv2.IMREAD_GRAYSCALE)
            masks = [cv2.imread(str(self.dir / "masks" / ch / f"{stem}.png"),
                                cv2.IMREAD_GRAYSCALE) for ch in self.channels]
            if img is None or any(m is None for m in masks):
                raise FileNotFoundError(f"image or mask missing for {name}")
            self._cache[name] = (img, [(m > 127).astype(np.uint8) for m in masks])
        return self._cache[name]

    def __getitem__(self, idx):
        import torch
        img, masks = self.load(self.names[idx])
        h, w = img.shape
        s = self.canvas
        scale = random.uniform(0.75, 1.3)
        m = cv2.getRotationMatrix2D((w / 2, h / 2), random.uniform(0, 360), scale)
        m[0, 2] += s / 2 - w / 2 + random.uniform(-0.1, 0.1) * s
        m[1, 2] += s / 2 - h / 2 + random.uniform(-0.1, 0.1) * s
        if random.random() < 0.5:                       # mirror
            m = (np.array([[-1.0, 0, s], [0, 1, 0]]) @ np.vstack([m, [0, 0, 1]]))
        m = m[:2]
        x = cv2.warpAffine(img, m, (s, s), flags=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_REFLECT_101).astype(np.float32) / 255.0
        ys = [cv2.warpAffine(k, m, (s, s), flags=cv2.INTER_NEAREST,
                             borderMode=cv2.BORDER_REFLECT_101) for k in masks]
        # Brightness, contrast and gamma differ between sessions and detectors.
        x = np.clip((x - 0.5) * random.uniform(0.75, 1.3) + 0.5
                    + random.uniform(-0.1, 0.1), 0.0, 1.0) ** random.uniform(0.75, 1.35)
        if random.random() < 0.3:
            x = cv2.GaussianBlur(x, (0, 0), random.uniform(0.5, 1.2))
        weight = np.array([0.0 if (ch == "plate" and not self.has_plate(self.names[idx]))
                           else 1.0 for ch in self.channels], np.float32)
        return (torch.from_numpy(x)[None], torch.from_numpy(np.stack(ys).astype(np.float32)),
                torch.from_numpy(weight))


def select_tube_component(tube: np.ndarray, plate: np.ndarray) -> np.ndarray:
    """The connected part of ``tube`` that holds most of ``plate`` (else the
    largest), with holes filled. The same rule the app applies at inference."""
    from scipy import ndimage as ndi
    labels, n = ndi.label(tube)
    if n == 0:
        return tube.astype(bool)
    idx = range(1, n + 1)
    overlap = ndi.sum(plate, labels, idx) if plate.any() else np.zeros(n)
    best = int(np.argmax(overlap)) + 1 if np.max(overlap) > 0 else \
        int(np.argmax(ndi.sum(tube, labels, idx))) + 1
    return ndi.binary_fill_holes(labels == best)


def _whole_image_scores(model, data: "WholeFrameDataset", names: list[str], device) -> dict:
    """Whole-image IoU of the tube (after component selection) and the plate."""
    import torch
    i_plate, i_tube = data.channels.index("plate"), data.channels.index("tube")
    out = {}
    model.eval()
    with torch.no_grad():
        for name in names:
            img, masks = data.load(name)
            h, w = img.shape
            x = np.pad(img.astype(np.float32) / 255.0,
                       ((0, (-h) % 16), (0, (-w) % 16)), mode="reflect")
            prob = torch.sigmoid(model(torch.from_numpy(x)[None, None].to(device)))
            prob = prob[0].cpu().numpy()[:, :h, :w]
            plate = prob[i_plate] >= 0.5
            tube = select_tube_component(prob[i_tube] >= 0.5, plate)

            def iou(a, b):
                union = (a | b).sum()
                return float((a & b).sum() / union) if union else 0.0
            out[name] = {"tube": iou(tube, masks[i_tube] > 0),
                         "plate": iou(plate, masks[i_plate] > 0) if data.has_plate(name)
                         else None}
    model.train()
    return out


def train_region_model(dataset_dir: str | Path, out_dir: str | Path, *,
                       epochs: int = 150, batch_size: int = 8, lr: float = 2e-3,
                       canvas: int = 384, base: int = 16, seed: int = 0) -> dict:
    """Train the whole-frame plate and tube network; export ONNX and a card.

    ``dataset_dir`` holds whole frames resampled to one coarse pixel size with
    the databar removed (``scripts/build_region_dataset.py``). Validation scores
    whole images, not crops, and the checkpoint with the best mean validation
    tube IoU is kept. If ``splits.json`` has a ``test`` list it is scored once,
    after training, and never used to choose anything.

    If the dataset has a ``plate_labels.json`` (``{"reviewed": [names]}``), the
    plate channel is trained and scored only on those images: the other plate
    masks are the hull of the pores, which is the outline a learned plate is
    meant to improve on. The checkpoint is then chosen on the mean of the tube
    and the plate IoU.
    """
    _require_torch()
    import torch
    from torch.utils.data import DataLoader

    from .unet import ContextUNet

    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    dataset_dir, out_dir = Path(dataset_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    splits = json.loads((dataset_dir / "splits.json").read_text(encoding="utf-8"))
    train_names, val_names = splits.get("train", []), splits.get("val", [])
    test_names = splits.get("test", [])
    if not train_names:
        raise ValueError(f"No training images in {dataset_dir}/splits.json")

    if torch.cuda.is_available():
        device = "cuda"
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    print(f"training on: {device}  |  whole frames, channels: {REGION_CHANNELS}")
    plate_reviewed = None
    try:
        listed = json.loads((dataset_dir / "plate_labels.json").read_text(encoding="utf-8"))
        plate_reviewed = set(listed.get("reviewed") or [])
    except (OSError, ValueError):
        pass
    data = WholeFrameDataset(dataset_dir, train_names, canvas, plate_reviewed=plate_reviewed)
    loader = DataLoader(data, batch_size=batch_size, shuffle=True, drop_last=False)
    model = ContextUNet(base=base, out_channels=len(REGION_CHANNELS)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr / 2, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, total_steps=epochs * max(1, len(loader)))
    bce = torch.nn.BCEWithLogitsLoss(reduction="none")

    best, best_state, best_scores = -1.0, None, None
    for ep in range(1, epochs + 1):
        losses = []
        for x, y, wt in loader:
            x, y = x.to(device), y.to(device)
            wt = wt.to(device)[:, :, None, None]         # (B, C, 1, 1): 0 = no label
            opt.zero_grad()
            logit = model(x)
            prob = torch.sigmoid(logit) * wt
            yw = y * wt
            # Dice per channel, then averaged: no channel outweighs another.
            dims = (0, 2, 3)
            dice = 1 - (2 * (prob * yw).sum(dims) + 1) / (prob.sum(dims) + yw.sum(dims) + 1)
            per = (bce(logit, y) * wt).mean(dim=(2, 3))  # (B, C)
            loss = (per.sum(0) / wt[:, :, 0, 0].sum(0).clamp(min=1)).mean() + dice.mean()
            loss.backward()
            opt.step()
            sched.step()
            losses.append(loss.item())
        msg = f"epoch {ep:3d}/{epochs}  loss={np.mean(losses):.4f}"
        if val_names and (ep % 5 == 0 or ep == epochs):
            scores = _whole_image_scores(model, data, val_names, device)
            tube = float(np.mean([s["tube"] for s in scores.values()]))
            msg += f"  val tube IoU={tube:.4f}"
            crit = tube
            if plate_reviewed is not None:
                pl = [s["plate"] for s in scores.values() if s["plate"] is not None]
                if pl:
                    crit = (tube + float(np.mean(pl))) / 2
                    msg += f"  plate IoU={np.mean(pl):.4f}"
            if crit > best and ep >= epochs // 3:
                best, best_scores = crit, scores
                best_state = {k: v.detach().cpu().clone()
                              for k, v in model.state_dict().items()}
        print(msg, flush=True)
    if best_state is not None:
        model.load_state_dict(best_state)

    def _summary(scores):
        if not scores:
            return None
        t = [s["tube"] for s in scores.values()]
        pl = [s["plate"] for s in scores.values() if s["plate"] is not None]
        return {"n": len(t), "tube_iou_mean": round(float(np.mean(t)), 4),
                "tube_iou_median": round(float(np.median(t)), 4),
                "tube_iou_below_0.5": int(sum(v < 0.5 for v in t)),
                "n_plate": len(pl),
                "plate_iou_mean": round(float(np.mean(pl)), 4) if pl else None,
                "plate_iou_median": round(float(np.median(pl)), 4) if pl else None}

    test_scores = _whole_image_scores(model, data, test_names, device) if test_names else {}
    onnx_path = out_dir / "model.onnx"
    _export_onnx(model.to("cpu"), "cpu", onnx_path)
    stats = {}
    try:
        stats = json.loads((dataset_dir / "dataset_stats.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass
    card = {
        "name": out_dir.name, "app_version": __version__,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "arch": "context_unet", "base_channels": base,
        "input": "1x1xHxW float [0,1], whole frame at train_um_per_px, databar removed",
        "output_channels": list(REGION_CHANNELS),
        "output": "plate + tube foreground probability (independent sigmoids)",
        "epochs": epochs, "canvas": canvas, "lr": lr,
        "n_train": len(train_names), "n_val": len(val_names), "n_test": len(test_names),
        "validation": _summary(best_scores), "test": _summary(test_scores),
        "test_note": ("Whole-image IoU of the selected tube component at the training "
                      "pixel size, on images never used for training or model selection."),
        "dataset_dir": str(dataset_dir),
        "train_um_per_px": stats.get("train_um_per_px"),
        "listed": False, "role": "regions",
    }
    (out_dir / "model_card.json").write_text(json.dumps(card, indent=2), encoding="utf-8")
    (out_dir / "test_scores.json").write_text(json.dumps(test_scores, indent=1), encoding="utf-8")
    print(f"\nSaved {onnx_path}\nvalidation: {card['validation']}\ntest: {card['test']}")
    return card
