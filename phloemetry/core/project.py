"""Project store: folder layout, SQLite index, and per-image calibration.

A *project* is a directory that collects the micrographs a user is working on,
their calibrations, analysis results, verified annotations, and (later) trained
models. Calibration is persisted per image (keyed by content hash, so it follows
the image even if renamed/moved). The SQLite index enables fast batch listing and
aggregation without re-reading every JSON sidecar.

The layout is documented in :mod:`phloemetry.core.annotations`.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Optional

from .schema import Calibration, ImageAnalysisResult

SUBDIRS = ("images", "annotations", "ground_truth", "masks", "results", "models")


def resolve_source_images(entries: list[dict]) -> list[Path]:
    """Expand source entries to the image files they name, in a stable order.

    Folders contribute their top-level images only. Recursing would pull in the
    exported overlay PNGs a project writes under ``results/`` and any subfolder a
    user keeps derived files in, so a subfolder has to be added as its own
    source. Duplicates (an image named directly and also inside a chosen folder)
    appear once, at their first mention.
    """
    from .imageio import SUPPORTED_SUFFIXES
    seen: set[str] = set()
    out: list[Path] = []

    def _add(p: Path) -> None:
        key = str(p.resolve())
        if key in seen:
            return
        seen.add(key)
        out.append(p)

    for e in entries:
        p = Path(e.get("path", ""))
        kind = e.get("kind")
        if kind == "file":
            if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES:
                _add(p)
        elif kind == "folder" and p.is_dir():
            for f in sorted(p.iterdir()):
                if f.is_file() and f.suffix.lower() in SUPPORTED_SUFFIXES:
                    _add(f)
    return out


class Project:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.db_path = self.root / "index.sqlite"

    # ---- lifecycle ---- #
    @classmethod
    def create(cls, root: str | Path, name: str | None = None) -> "Project":
        proj = cls(root)
        proj.root.mkdir(parents=True, exist_ok=True)
        for d in SUBDIRS:
            (proj.root / d).mkdir(exist_ok=True)
        meta = {"name": name or proj.root.name, "schema_version": 1}
        (proj.root / "project.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        proj._init_db()
        return proj

    # ---- image sources ---- #
    # What the user pointed the project at: individual images and folders. Kept
    # in project.json rather than the index, because it describes intent (where
    # to look) rather than state (what has been analyzed), and a folder source
    # can gain images after the project was created.
    def _meta(self) -> dict:
        try:
            return json.loads((self.root / "project.json").read_text(encoding="utf-8"))
        except (FileNotFoundError, ValueError):
            return {}

    def _write_meta(self, meta: dict) -> None:
        (self.root / "project.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    def sources(self) -> list[dict]:
        """Recorded image sources as ``{"kind": "file"|"folder", "path": str}``."""
        return [dict(e) for e in self._meta().get("sources", []) if isinstance(e, dict)]

    def add_sources(self, entries: list[dict]) -> int:
        """Record new sources, ignoring any already present. Returns how many were new."""
        meta = self._meta()
        have = {(e.get("kind"), str(Path(e.get("path", "")).resolve()))
                for e in meta.get("sources", []) if isinstance(e, dict)}
        added = 0
        out = list(meta.get("sources", []))
        for e in entries:
            key = (e.get("kind"), str(Path(e.get("path", "")).resolve()))
            if key in have:
                continue
            have.add(key)
            out.append({"kind": e["kind"], "path": str(Path(e["path"]).resolve())})
            added += 1
        meta["sources"] = out
        self._write_meta(meta)
        return added

    def has_result(self, image_path: str | Path) -> bool:
        return self.annotation_path(Path(image_path).stem).exists()

    @classmethod
    def open(cls, root: str | Path) -> "Project":
        proj = cls(root)
        if not (proj.root / "project.json").exists():
            raise FileNotFoundError(f"Not a Phloemetry project: {root}")
        proj._init_db()
        return proj

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as c:
            c.executescript(
                """
                CREATE TABLE IF NOT EXISTS images (
                    sha1 TEXT PRIMARY KEY,
                    path TEXT, width INTEGER, height INTEGER,
                    calibration_json TEXT, updated_utc TEXT
                );
                CREATE TABLE IF NOT EXISTS results (
                    sha1 TEXT PRIMARY KEY,
                    result_path TEXT, n_tubes INTEGER, n_plates INTEGER,
                    n_pores INTEGER, porosity REAL, created_utc TEXT
                );
                """
            )
            # Migration: `reviewed` lets the Projects tiles show review progress
            # without parsing every (large) result JSON.
            cols = {r["name"] for r in c.execute("PRAGMA table_info(results)")}
            if "reviewed" not in cols:
                c.execute("ALTER TABLE results ADD COLUMN reviewed INTEGER DEFAULT 0")

    def summary(self) -> dict:
        """Cheap counts for the Projects view (index only, no JSON parsing)."""
        info = {"name": self.root.name, "path": str(self.root),
                "n_images": 0, "n_analyzed": 0, "n_reviewed": 0, "n_pores": 0}
        try:
            meta = json.loads((self.root / "project.json").read_text(encoding="utf-8"))
            info["name"] = meta.get("name") or self.root.name
        except Exception:
            pass
        try:
            with self._connect() as c:
                info["n_images"] = c.execute("SELECT COUNT(*) FROM images").fetchone()[0]
                row = c.execute(
                    "SELECT COUNT(*), COALESCE(SUM(n_pores),0), "
                    "COALESCE(SUM(CASE WHEN reviewed THEN 1 ELSE 0 END),0) FROM results"
                ).fetchone()
                info["n_analyzed"], info["n_pores"], info["n_reviewed"] = row[0], row[1], row[2]
        except Exception:
            pass
        if not info["n_analyzed"]:
            # Annotations written before the index tracked them (or copied in by
            # hand) would otherwise show as "0 analyzed". Counting the sidecars is
            # a directory listing, so tiles stay fast even with many projects.
            try:
                info["n_analyzed"] = sum(
                    1 for _ in (self.root / "annotations").glob("*_result.json"))
            except Exception:
                pass
        return info

    # ---- paths ---- #
    def annotation_path(self, stem: str) -> Path:
        return self.root / "annotations" / f"{stem}_result.json"

    def results_dir(self, stem: str) -> Path:
        return self.root / "results" / stem

    # ---- calibration persistence ---- #
    def save_calibration(self, sha1: str, image_path: str, width: int, height: int,
                         calibration: Calibration) -> None:
        import datetime as dt
        with self._connect() as c:
            c.execute(
                "INSERT INTO images(sha1,path,width,height,calibration_json,updated_utc) "
                "VALUES(?,?,?,?,?,?) ON CONFLICT(sha1) DO UPDATE SET "
                "path=excluded.path,width=excluded.width,height=excluded.height,"
                "calibration_json=excluded.calibration_json,updated_utc=excluded.updated_utc",
                (sha1, image_path, width, height, calibration.model_dump_json(),
                 dt.datetime.now(dt.timezone.utc).isoformat()),
            )

    def get_calibration(self, sha1: str) -> Optional[Calibration]:
        with self._connect() as c:
            row = c.execute("SELECT calibration_json FROM images WHERE sha1=?", (sha1,)).fetchone()
        if row and row["calibration_json"]:
            return Calibration.model_validate_json(row["calibration_json"])
        return None

    # ---- result persistence ---- #
    def save_result(self, result: ImageAnalysisResult) -> Path:
        import datetime as dt
        stem = Path(result.image_path).stem
        ann_path = self.annotation_path(stem)
        ann_path.parent.mkdir(parents=True, exist_ok=True)
        ann_path.write_text(result.model_dump_json(indent=2), encoding="utf-8")
        total_plate = sum(pl.area_um2 for pl in result.plates)
        porosity = (result.image_stats.total_pore_area_um2 / total_plate) if total_plate else 0.0
        with self._connect() as c:
            c.execute(
                "INSERT INTO results(sha1,result_path,n_tubes,n_plates,n_pores,porosity,"
                "created_utc,reviewed) "
                "VALUES(?,?,?,?,?,?,?,?) ON CONFLICT(sha1) DO UPDATE SET "
                "result_path=excluded.result_path,n_tubes=excluded.n_tubes,"
                "n_plates=excluded.n_plates,n_pores=excluded.n_pores,"
                "porosity=excluded.porosity,created_utc=excluded.created_utc,"
                "reviewed=excluded.reviewed",
                (result.image_sha1 or stem, str(ann_path), len(result.tubes),
                 len(result.plates), result.image_stats.count, porosity,
                 dt.datetime.now(dt.timezone.utc).isoformat(),
                 1 if getattr(result, "reviewed", False) else 0),
            )
        return ann_path

    def load_result(self, stem: str) -> Optional[ImageAnalysisResult]:
        p = self.annotation_path(stem)
        if p.exists():
            return ImageAnalysisResult.model_validate_json(p.read_text(encoding="utf-8"))
        return None

    def all_results(self) -> list[ImageAnalysisResult]:
        """Every annotation in the project.

        Unreadable sidecars are skipped rather than raising: one stale or corrupt
        file must not stop the whole project from opening. Use :meth:`qc_items`
        for listing — it avoids parsing these (often very large) files entirely.
        """
        out = []
        for p in sorted((self.root / "annotations").glob("*_result.json")):
            try:
                out.append(ImageAnalysisResult.model_validate_json(
                    p.read_text(encoding="utf-8")))
            except Exception:
                continue
        return out

    def backfill_reviewed(self) -> int:
        """Derive ``reviewed`` for rows indexed before that column existed.

        Runs once per project (recorded in ``project.json``). Uses a raw-text scan
        rather than a full parse: annotation files carry every pore polygon, so
        `json.loads` on all of them is needlessly slow just to read one flag. The
        markers mirror the app's definition of reviewed — an explicit flag, or any
        measurement the user touched.
        """
        meta_path = self.root / "project.json"
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            meta = {}
        if meta.get("reviewed_backfilled"):
            return 0
        changed = 0
        try:
            with self._connect() as c:
                rows = c.execute(
                    "SELECT sha1, result_path FROM results WHERE COALESCE(reviewed,0)=0"
                ).fetchall()
                for row in rows:
                    p = Path(row["result_path"] or "")
                    if not p.exists():
                        continue
                    txt = p.read_text(encoding="utf-8", errors="ignore")
                    if ('"reviewed": true' in txt or '"source": "manual"' in txt
                            or '"source": "corrected"' in txt):
                        c.execute("UPDATE results SET reviewed=1 WHERE sha1=?", (row["sha1"],))
                        changed += 1
        except Exception:
            return 0
        meta["reviewed_backfilled"] = True
        try:
            meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        except Exception:
            pass
        return changed

    def qc_items(self) -> list[dict]:
        """Rows for the Annotations (QC) list, read from the index.

        Each annotation JSON holds every pore polygon, so parsing them all is slow
        and happens on every refresh (i.e. after every save while reviewing). The
        index already carries the counts, so listing stays fast no matter how many
        images a project holds. Falls back to reading the sidecars when the index
        has no rows (projects created before the index tracked this).
        """
        rows: list[dict] = []
        try:
            with self._connect() as c:
                cur = c.execute(
                    "SELECT r.n_pores, r.n_tubes, r.reviewed, r.result_path, i.path "
                    "FROM results r LEFT JOIN images i ON i.sha1 = r.sha1"
                )
                for row in cur:
                    img = row["path"]
                    if not img:
                        # Recover the image name from the sidecar path if needed.
                        stem = Path(row["result_path"] or "").name.replace("_result.json", "")
                        img = stem
                    rows.append({
                        "path": img,
                        "name": Path(img).name,
                        "n_pores": row["n_pores"] or 0,
                        "n_tubes": row["n_tubes"] or 0,
                        "reviewed": bool(row["reviewed"]),
                        "missing": not Path(img).exists(),
                    })
        except Exception:
            rows = []
        if rows:
            rows.sort(key=lambda r: r["name"])
            return rows
        # Fallback: older project without indexed results.
        return [{
            "path": r.image_path, "name": Path(r.image_path).name,
            "n_pores": r.image_stats.count, "n_tubes": len(r.tubes),
            "reviewed": bool(getattr(r, "reviewed", False)),
            "missing": not Path(r.image_path).exists(),
        } for r in self.all_results()]

    def export_training_dataset(self, out_dir=None, **kwargs) -> dict:
        """Export all accumulated annotations as a training dataset.

        Defaults to ``<project>/ground_truth/dataset`` when ``out_dir`` is None.
        """
        from .dataset import export_training_dataset
        out_dir = out_dir or (self.root / "ground_truth" / "dataset")
        return export_training_dataset(self.all_results(), out_dir, **kwargs)
