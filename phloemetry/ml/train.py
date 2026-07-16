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


def _require_torch():
    try:
        import torch  # noqa: F401
    except ImportError as e:  # pragma: no cover
        raise RuntimeError(
            "Training requires PyTorch. Install the developer extra:\n"
            "    pip install 'phloemetry[train]'") from e


class PoreDataset:
    """Yields (image, mask) crops. Torch is imported lazily by the caller."""

    def __init__(self, dataset_dir: Path, names: list[str], crop: int = 256, augment: bool = True):
        self.dir = Path(dataset_dir)
        self.names = names
        self.crop = crop
        self.augment = augment

    def __len__(self):
        return len(self.names)

    def _load(self, name: str):
        stem = Path(name).stem
        img = cv2.imread(str(self.dir / "images" / name), cv2.IMREAD_GRAYSCALE)
        if img is None:  # fall back to any matching stem
            cands = list((self.dir / "images").glob(stem + ".*"))
            img = cv2.imread(str(cands[0]), cv2.IMREAD_GRAYSCALE) if cands else None
        mask = cv2.imread(str(self.dir / "masks" / "pores_binary" / f"{stem}.png"),
                          cv2.IMREAD_GRAYSCALE)
        return img, mask

    def __getitem__(self, idx):
        import torch
        img, mask = self._load(self.names[idx])
        if img is None or mask is None:
            # empty sample; skip-safe
            c = self.crop
            return torch.zeros(1, c, c), torch.zeros(1, c, c)
        h, w = img.shape
        c = min(self.crop, h, w)
        y0 = random.randint(0, h - c) if h > c else 0
        x0 = random.randint(0, w - c) if w > c else 0
        img = img[y0:y0 + c, x0:x0 + c].astype(np.float32) / 255.0
        m = (mask[y0:y0 + c, x0:x0 + c] > 127).astype(np.float32)
        if self.augment:
            if random.random() < 0.5:
                img, m = img[:, ::-1].copy(), m[:, ::-1].copy()
            if random.random() < 0.5:
                img, m = img[::-1].copy(), m[::-1].copy()
            k = random.randint(0, 3)
            img, m = np.rot90(img, k).copy(), np.rot90(m, k).copy()
        return torch.from_numpy(img)[None], torch.from_numpy(m)[None]


def _dice(pred, target, eps: float = 1e-6):
    p = (pred > 0.5).float()
    inter = (p * target).sum()
    return ((2 * inter + eps) / (p.sum() + target.sum() + eps)).item()


def train_model(dataset_dir: str | Path, out_dir: str | Path, *,
                epochs: int = 100, batch_size: int = 8, lr: float = 1e-3,
                crop: int = 256, base: int = 32, seed: int = 0) -> dict:
    """Train the U-Net and export ONNX + model card. Returns the model card dict."""
    _require_torch()
    import torch
    from torch.utils.data import DataLoader

    from .unet import UNet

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
    print(f"training on: {device}")
    tr = DataLoader(PoreDataset(dataset_dir, train_names, crop, True),
                    batch_size=batch_size, shuffle=True, drop_last=False)
    va = DataLoader(PoreDataset(dataset_dir, val_names, crop, False),
                    batch_size=1, shuffle=False) if val_names else None

    model = UNet(base=base).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    bce = torch.nn.BCEWithLogitsLoss()
    best_dice, best_state = -1.0, None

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
        val_dice = _validate(model, va, device) if va else float("nan")
        print(f"epoch {ep:3d}/{epochs}  loss={np.mean(losses):.4f}  val_dice={val_dice:.4f}")
        if va and val_dice > best_dice:
            best_dice = val_dice
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    onnx_path = out_dir / "model.onnx"
    _export_onnx(model.to("cpu"), "cpu", onnx_path)     # export on CPU for portability

    card = {
        "name": out_dir.name,
        "app_version": __version__,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "arch": "unet", "base_channels": base, "input": "1x1xHxW float [0,1]",
        "output": "pore foreground probability (sigmoid)",
        "epochs": epochs, "crop": crop, "lr": lr,
        "n_train": len(train_names), "n_val": len(val_names),
        "best_val_dice": None if best_dice < 0 else round(best_dice, 4),
        "dataset_dir": str(dataset_dir),
    }
    (out_dir / "model_card.json").write_text(json.dumps(card, indent=2), encoding="utf-8")
    print(f"\nSaved {onnx_path}\nModel card: {out_dir / 'model_card.json'}")
    return card


def _validate(model, loader, device) -> float:
    import torch
    model.eval()
    scores = []
    with torch.no_grad():
        for img, m in loader:
            img, m = img.to(device), m.to(device)
            prob = torch.sigmoid(model(img))
            scores.append(_dice(prob, m))
    return float(np.mean(scores)) if scores else float("nan")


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
