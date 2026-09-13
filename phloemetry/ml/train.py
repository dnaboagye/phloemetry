"""Train the pore-segmentation U-Net and export it to ONNX.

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

# Channel order for the multi-region model (Desmond_unet_v2). Each key names the
# mask subdirectory under ``<dataset>/masks/`` that supplies that output channel.
# The order here IS the model's output-channel order and must match the predictor.
CHANNELS_V2 = ("pores_binary", "plate", "tube")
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

    ``channels`` defaults to pores-only for backward compatibility; the
    multi-region model passes :data:`CHANNELS_V2` to also learn the plate and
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
    pore-only model (backward compatible). Pass :data:`CHANNELS_V2` to train the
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
