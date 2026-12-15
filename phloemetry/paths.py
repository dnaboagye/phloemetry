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


def model_aliases() -> dict:
    """The user's own file about models under other names, or ``{}``.

    A saved result names the model that produced it. If that model is now in a
    folder of another name, or is not on this computer, the optional file
    ``~/.phloemetry/models.json`` says what to do with the name::

        {"names":    {"My pores 2025": "Builder V1"},
         "profiles": {"My old model": {"plate": "pore_hull", "cut_edge": "trace"}}}

    ``names`` leads a model name to a bundled model. ``profiles`` gives the
    detection profile of a model whose file is gone, which an edit of one of
    its results still asks for (``strategy.model_profile``). Entries of the
    wrong type are ignored.
    """
    import json
    from .core import appconfig
    try:
        data = json.loads((appconfig.CONFIG_DIR / "models.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {k: v for k, v in data.items() if isinstance(v, dict)}


def bundled_models(include_hidden: bool = False) -> list[dict]:
    """Built-in models shipped with the app: ``[{name, path}]`` (onnx present).

    The name is the model's folder name, which is what the model menu shows.
    A card with ``"listed": false`` marks a model that ships only to serve
    another one ("Arya 1 tube" and "Arya 1 plate" serve Arya 1) and is left out
    of the model menu unless ``include_hidden`` is set. The menu order is the
    card's ``"menu_order"``, then the name; the first model is the one the
    Analysis tab starts on.
    """
    found: list[tuple] = []
    mdir = resource("models")
    if mdir.exists():
        for d in sorted(p for p in mdir.iterdir() if p.is_dir()):
            onnx = d / "model.onnx"
            if not onnx.exists():
                continue
            card = model_card(onnx)
            if not include_hidden and card.get("listed", True) is False:
                continue
            try:
                order = float(card.get("menu_order", 1e9))
            except (TypeError, ValueError):
                order = 1e9
            found.append((order, d.name, {"name": d.name, "path": str(onnx)}))
    return [m for _, _, m in sorted(found, key=lambda t: t[:2])]


def bundled_model_path(name: str) -> Optional[str]:
    """Path of the bundled model called ``name`` (hidden ones included), or None.

    A name that no bundled model has is looked up in :func:`model_aliases`.
    """
    found = {m["name"]: m["path"] for m in bundled_models(include_hidden=True)}
    if name not in found:
        name = model_aliases().get("names", {}).get(name)
    return found.get(name) if isinstance(name, str) else None


def current_model_path(model_path) -> Optional[str]:
    """The model file a stored path stands for in this copy of the app.

    A result keeps the full path of the model that produced it. That path is
    stale once the app has moved or been replaced. A path that still exists is
    returned as it is; otherwise the bundled model with the same folder name
    (or the one :func:`model_aliases` gives for it) is returned. A
    path that leads nowhere is returned unchanged, so the caller reports the
    file it was asked for.
    """
    if not model_path:
        return None
    p = Path(str(model_path))
    if p.exists():
        return str(model_path)
    return bundled_model_path(p.parent.name) or str(model_path)


def model_label(model_path) -> str:
    """The name to show for a model file: its folder, or the file for a loose one."""
    p = Path(str(model_path))
    if p.name == "model.onnx" and p.parent.name:
        return p.parent.name
    return p.stem
