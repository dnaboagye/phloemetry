"""A small, fully-convolutional U-Net for pore-foreground segmentation.

Training-only (PyTorch, the ``phloemetry[train]`` extra). The trained model is
exported to ONNX and run at inference time via
:class:`phloemetry.ml.predictor.OnnxPredictor`, so the shipped app never imports
torch. Fully convolutional ⇒ accepts arbitrary H×W (padded to a multiple of 16).
"""

from __future__ import annotations

import torch
import torch.nn as nn


class _DoubleConv(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class UNet(nn.Module):
    """1-channel-in, ``out_channels``-out (logits) U-Net with 4 downsampling levels.

    ``out_channels`` selects how many independent per-pixel masks the model
    predicts. The original pore-only model uses 1; the multi-region model
    uses 3 for [pore, plate, tube] in that channel order. Each
    output channel is an independent sigmoid mask (they overlap: a pore pixel is
    also a plate and tube pixel), not a softmax over classes.
    """

    def __init__(self, base: int = 32, out_channels: int = 1):
        super().__init__()
        c = [base, base * 2, base * 4, base * 8]
        self.d0 = _DoubleConv(1, c[0])
        self.d1 = _DoubleConv(c[0], c[1])
        self.d2 = _DoubleConv(c[1], c[2])
        self.bottom = _DoubleConv(c[2], c[3])
        self.pool = nn.MaxPool2d(2)
        self.up2 = nn.ConvTranspose2d(c[3], c[2], 2, stride=2)
        self.u2 = _DoubleConv(c[3], c[2])
        self.up1 = nn.ConvTranspose2d(c[2], c[1], 2, stride=2)
        self.u1 = _DoubleConv(c[2], c[1])
        self.up0 = nn.ConvTranspose2d(c[1], c[0], 2, stride=2)
        self.u0 = _DoubleConv(c[1], c[0])
        self.head = nn.Conv2d(c[0], out_channels, 1)

    def forward(self, x):
        x0 = self.d0(x)
        x1 = self.d1(self.pool(x0))
        x2 = self.d2(self.pool(x1))
        xb = self.bottom(self.pool(x2))
        y2 = self.u2(torch.cat([self.up2(xb), x2], dim=1))
        y1 = self.u1(torch.cat([self.up1(y2), x1], dim=1))
        y0 = self.u0(torch.cat([self.up0(y1), x0], dim=1))
        return self.head(y0)          # logits (H, W); sigmoid applied at inference


class ContextUNet(nn.Module):
    """Whole-frame region network: 4 downsampling levels and a dilated bottleneck.

    The pore U-Net above sees a 92 px window, which is right for a pore and far
    too small to decide which cell a lumen pixel belongs to. This network is run
    on the whole micrograph at a coarse pixel size (see ``train_region_model``),
    where its receptive field spans the frame, so the sieve tube is segmented
    with the surrounding cells in view. Outputs are independent sigmoid masks
    (logits), by default ``[plate, tube]``. Inputs are padded to a multiple of 16.

    ``in_channels`` is 1 for the whole-frame model. The per-tube plate model
    (``scripts/train_plate_refiner.py``) uses 3: image, pore probability and
    tube mask.
    """

    def __init__(self, base: int = 16, out_channels: int = 2, in_channels: int = 1):
        super().__init__()
        c = [base, base * 2, base * 4, base * 8, base * 8]
        self.down = nn.ModuleList([
            _DoubleConv(in_channels, c[0]), _DoubleConv(c[0], c[1]),
            _DoubleConv(c[1], c[2]), _DoubleConv(c[2], c[3])])
        self.pool = nn.MaxPool2d(2)
        self.bottom = nn.Sequential(
            _DoubleConv(c[3], c[4]),
            nn.Conv2d(c[4], c[4], 3, padding=2, dilation=2, bias=False),
            nn.BatchNorm2d(c[4]), nn.ReLU(inplace=True),
            nn.Conv2d(c[4], c[4], 3, padding=4, dilation=4, bias=False),
            nn.BatchNorm2d(c[4]), nn.ReLU(inplace=True))
        self.ups = nn.ModuleList([
            nn.ConvTranspose2d(c[4], c[3], 2, stride=2),
            nn.ConvTranspose2d(c[3], c[2], 2, stride=2),
            nn.ConvTranspose2d(c[2], c[1], 2, stride=2),
            nn.ConvTranspose2d(c[1], c[0], 2, stride=2)])
        self.dec = nn.ModuleList([
            _DoubleConv(c[3] * 2, c[3]), _DoubleConv(c[2] * 2, c[2]),
            _DoubleConv(c[1] * 2, c[1]), _DoubleConv(c[0] * 2, c[0])])
        self.head = nn.Conv2d(c[0], out_channels, 1)

    def forward(self, x):
        skips = []
        for block in self.down:
            x = block(x)
            skips.append(x)
            x = self.pool(x)
        x = self.bottom(x)
        for up, dec, skip in zip(self.ups, self.dec, reversed(skips)):
            x = dec(torch.cat([up(x), skip], dim=1))
        return self.head(x)
