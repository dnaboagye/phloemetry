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
    """Add or refresh a project in the registry (keyed by absolute path)."""
    path = str(Path(path).resolve())
    name = name or Path(path).name
    now = _dt.datetime.now(_dt.timezone.utc).isoformat()
    entries = [e for e in _load() if str(Path(e["path"]).resolve()) != path]
    entries.append({"name": name, "path": path, "last_opened": now})
    _save(entries)


def forget_project(path: str | Path) -> None:
    path = str(Path(path).resolve())
    _save([e for e in _load() if str(Path(e["path"]).resolve()) != path])
