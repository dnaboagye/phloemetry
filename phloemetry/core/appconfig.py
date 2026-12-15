"""User-level app config: a registry of known projects.

Lets the app list projects in a "Projects" menu and reopen them later, so a user
can bulk-analyze a folder into a project, review some annotations, switch to
another project, and come back without losing work. Stored in the user's home so
it persists across sessions and is independent of any one project folder.
"""

from __future__ import annotations

import datetime as _dt
import json
from pathlib import Path

CONFIG_DIR = Path.home() / ".phloemetry"
PROJECTS_FILE = CONFIG_DIR / "projects.json"


def _load() -> list[dict]:
    try:
        return json.loads(PROJECTS_FILE.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return []


def _save(entries: list[dict]) -> None:
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    PROJECTS_FILE.write_text(json.dumps(entries, indent=2), encoding="utf-8")


def known_projects() -> list[dict]:
    """Registered projects whose folder still exists, most-recently-opened first."""
    entries = [e for e in _load() if (Path(e["path"]) / "project.json").exists()]
    entries.sort(key=lambda e: e.get("last_opened", ""), reverse=True)
    return entries


def register_project(path: str | Path, name: str | None = None) -> None:
    """Add or refresh a project in the registry (keyed by absolute path).

    Preserves any recorded resume point (``last_image``) for that project.
    """
    path = str(Path(path).resolve())
    name = name or Path(path).name
    now = _dt.datetime.now(_dt.timezone.utc).isoformat()
    previous = {str(Path(e["path"]).resolve()): e for e in _load()}
    entries = [e for e in _load() if str(Path(e["path"]).resolve()) != path]
    entry = {"name": name, "path": path, "last_opened": now}
    prior = previous.get(path)
    if prior and prior.get("last_image"):
        entry["last_image"] = prior["last_image"]
    entries.append(entry)
    _save(entries)


def set_last_image(project_path: str | Path, image_path: str | Path) -> None:
    """Remember which image was open, so a project can resume where it left off."""
    project_path = str(Path(project_path).resolve())
    entries = _load()
    for e in entries:
        if str(Path(e["path"]).resolve()) == project_path:
            e["last_image"] = str(image_path)
            _save(entries)
            return


def last_image(project_path: str | Path) -> str | None:
    """The resume point for a project, if one was recorded and still exists."""
    project_path = str(Path(project_path).resolve())
    for e in _load():
        if str(Path(e["path"]).resolve()) == project_path:
            img = e.get("last_image")
            return img if img and Path(img).exists() else None
    return None


def forget_project(path: str | Path) -> None:
    path = str(Path(path).resolve())
    _save([e for e in _load() if str(Path(e["path"]).resolve()) != path])


# --------------------------------------------------------------------------- #
# User preferences
# --------------------------------------------------------------------------- #
# Display choices that belong to the person, not to a project or a result: they
# must not travel in an analysis sidecar, where they would read as parameters
# that affected the measurements.
PREFS_FILE = CONFIG_DIR / "prefs.json"


def _load_prefs() -> dict:
    try:
        data = json.loads(PREFS_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (FileNotFoundError, ValueError):
        return {}


def get_pref(key: str, default=None):
    return _load_prefs().get(key, default)


def set_pref(key: str, value) -> None:
    prefs = _load_prefs()
    prefs[key] = value
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    PREFS_FILE.write_text(json.dumps(prefs, indent=2), encoding="utf-8")
