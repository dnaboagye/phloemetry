# Changelog

## 0.2.0

### Added
- **Start screen.** The app opens on a welcome page — *Start a new project*, *Open
  an existing project*, *Analyze a single image*, *Analyze a folder into a
  project* — with recent projects underneath, instead of an empty canvas.
- **Tiled Projects view** (**Projects**, Ctrl+P). Every known project as a tile
  with analyzed / reviewed / pore counts and a review-progress bar; the active
  project is badged. Backed by a new `Project.summary()` that reads the SQLite
  index, so tiles stay fast without parsing large result JSONs.
- **One side panel with three tabs** — *Analyze*, *Results*, *Annotations* —
  replacing three separate docks that collided. It has no title bar, cannot be
  dragged out of place, and spans the full height of the window. *Analyze* holds
  calibration first and the analysis parameters beneath it, and is always first.
  *Annotations* is enabled only when a project with annotations is open.
  After a single-image analysis the panel switches to *Results*; after a
  folder/project run it switches to *Annotations*, pointing at what to do next.
- **Sieve tube–specific conductivity (k)**, optional. Enter sieve element length
  (l) and sieve plate thickness (lp) in the Analysis tab and Phloemetry reports k
  in µm² per plate, using the per-pore equation of Mullendore et al. (2010) summed
  over every measured pore. Added to the Excel/CSV/PDF exports as
  *Conductivity k (µm²)*, blank when l/lp are not supplied. See
  `docs/ALGORITHMS.md` §7.
- **Live progress bar.** Analysis runs on a worker thread with a bottom-centre
  ribbon showing the engine ("Classic Analysis" / "Model … is analyzing") and a
  connected 0–100% bar: per-phase for a single image, per-file for a folder.
- `phloemetry train --multi-region` (learn tube + plate + pores) and `--base`
  (U-Net capacity).

### Fixed
- **Projects containing older annotations failed to open.** A sidecar written by
  an earlier build could hold `null` where a parameter later became a required
  number (e.g. `pores.max_area_um2`), which failed validation and rejected the
  whole project. Such nulls now fall back to the current default. A single
  unreadable sidecar no longer aborts loading either.
- **Reviewing a large project was slow.** The Annotations list re-parsed every
  annotation JSON — each holding every pore polygon — on every refresh, i.e.
  after each save. It now reads the project index (`Project.qc_items()`), with a
  one-time backfill so projects indexed before the `reviewed` column report
  their progress correctly.

### Changed
- The single Analyze button lives in the Analyze tab; the redundant one in the
  top action bar is gone. The action bar moved into the central column so the
  side panel can reach the top of the window.
- Analysis no longer blocks the UI; the window stays responsive while it runs.
- `results.reviewed` is now stored in the project index (auto-migrating existing
  projects) so review progress is queryable.
- The PyInstaller spec reads `phloemetry/version.py`, so bundle version metadata
  cannot drift from the package.
- Docs: `ALGORITHMS.md` §7 (conductivity), `ML.md` (both models, how to improve
  v2), `PACKAGING.md`, `README.md`.

### Notes
- **Bundled model is `Desmond_unet_v1` only.** The multi-region
  `Desmond_unet_v2` (learns the tube and plate directly) is kept in
  `models_experimental/` and loads via *Browse for .onnx file…*; its pore Dice
  (0.909) is below v1's (0.929) and its tube gain is modest, for the
  training-label reason documented in `docs/ML.md`.

## 0.1.0

First packaged release: classical CV pipeline, calibration, measurement,
interactive correction UI, projects, CSV/Excel/image/report export, batch mode,
trained model (`Desmond_unet_v1`), Windows `.exe` and macOS `.dmg`.
