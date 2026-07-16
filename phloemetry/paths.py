"""Locate bundled resources (logo, built-in models) at runtime.

Works both from a normal install and from a PyInstaller-frozen app, where data
files are extracted under ``sys._MEIPASS``. The spec bundles ``phloemetry/models``
and ``phloemetry/resources`` preserving the ``phloemetry/`` prefix, so the lookup
is the same in both cases.
"""

from __future__ import annotations

import sys
from pathlib import Path


def _base() -> Path:
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS")) / "phloemetry"
    return Path(__file__).resolve().parent


def resource(*parts: str) -> Path:
    return _base().joinpath(*parts)


def logo_path() -> Path:
    return resource("resources", "logo.png")


def bundled_models() -> list[dict]:
    """Built-in models shipped with the app: ``[{name, path}]`` (onnx present)."""
    out: list[dict] = []
    mdir = resource("models")
    if mdir.exists():
        for d in sorted(p for p in mdir.iterdir() if p.is_dir()):
            onnx = d / "model.onnx"
            if onnx.exists():
                out.append({"name": d.name, "path": str(onnx)})
    return out
