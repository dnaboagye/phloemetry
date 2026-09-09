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

### Changed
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
