"""Locate bundled resources (logo, built-in models) at runtime.

Works both from a normal install and from a PyInstaller-frozen app, where data
files are extracted under ``sys._MEIPASS``. The spec bundles ``phloemetry/models``
and ``phloemetry/resources`` preserving the ``phloemetry/`` prefix, so the lookup
is the same in both cases.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional


def _base() -> Path:
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS")) / "phloemetry"
    return Path(__file__).resolve().parent


def resource(*parts: str) -> Path:
    return _base().joinpath(*parts)


def logo_path() -> Path:
    return resource("resources", "logo.png")


def model_card(model_path: str | Path) -> dict:
    """The ``model_card.json`` beside a model file, or ``{}`` if there is none."""
    import json
    card = Path(model_path).with_name("model_card.json")
    try:
        data = json.loads(card.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def bundled_models(include_hidden: bool = False) -> list[dict]:
    """Built-in models shipped with the app: ``[{name, path}]`` (onnx present).

    A card with ``"listed": false`` marks a model that ships only to serve
    another one (Desmond_unet_v2.1 lends its plate and tube channels to v2) and
    is left out of the model menu unless ``include_hidden`` is set.
    """
    out: list[dict] = []
    mdir = resource("models")
    if mdir.exists():
        for d in sorted(p for p in mdir.iterdir() if p.is_dir()):
            onnx = d / "model.onnx"
            if not onnx.exists():
                continue
            if not include_hidden and model_card(onnx).get("listed", True) is False:
                continue
            out.append({"name": d.name, "path": str(onnx)})
    return out


def bundled_model_path(name: str) -> Optional[str]:
    """Path of the bundled model called ``name`` (hidden ones included), or None."""
    for m in bundled_models(include_hidden=True):
        if m["name"] == name:
            return m["path"]
    return None
