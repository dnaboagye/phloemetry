# Phloemetry

Desktop app (Windows + macOS) to measure **sieve tube** and **sieve plate**
morphology from SEM micrographs of plant phloem: scale-bar calibration, plate/
tube segmentation, tube cross-sectional area & perimeter, per-pore areas, and
porosity — with an interactive review-and-correct workflow that doubles as
ground-truth collection for an optional trainable model.

Everything runs **fully offline**. Suitable for unpublished research data.

> **Status: v0.2.0** — project-centric UI (start screen + tiled Projects view),
> threaded analysis with a live progress bar, optional sieve tube–specific
> conductivity (k), and a bundled trained model (`Desmond_unet_v1`), on top of the
> Phase 1–4 pipeline. Packaged for Windows and macOS. See [`PLAN.md`](PLAN.md) for
> the roadmap and current state.

---

## What it does

- **Calibrate.** Reads the pixel size automatically from FEI/Thermo, OME-TIFF, or
  ImageJ metadata when present; otherwise draw a line over the scale bar and type
  its length, or enter µm/px directly. Calibration is persisted per image.
- **Segment** the sieve plate and the sieve-tube cross-section (multiple per image
  supported).
- **Measure** tube area (µm²) and perimeter (µm) in calibrated units.
- **Sieve tube–specific conductivity (k)**, optional: enter sieve element length
  and plate thickness (from longitudinal sections) and Phloemetry computes k in
  µm² per plate using the per-pore formula of Mullendore et al. (2010), summed
  over every measured pore. See [`docs/ALGORITHMS.md`](docs/ALGORITHMS.md) §7.
- **Detect pores** and report count, each pore's area, and summary statistics
  (mean, median, SD, min, max, total area, **porosity**). Edge-touching (partial)
  pores are flagged and excluded by default.
- **Review & correct.** Overlays with numbered labels; add / delete / re-draw /
  exclude pores and redraw tube/plate outlines. Corrections are saved as
  ground-truth training data.
- **Export.** CSV + Excel (multi-sheet), an annotated PNG, a per-image HTML
  report, and a round-trippable JSON result. **Batch mode** aggregates a folder
  into one table.
- **Reproducible.** Every result stores its calibration and full parameter set.

Two detection paths are **swappable per run**: `classical` (works immediately,
zero training data) and `model` (Phase 3, trained on your accumulated
annotations).

The exact measurement methodology (calibration math, area = pixel-count × factor,
Crofton perimeter, uncertainty) is in [`docs/ALGORITHMS.md`](docs/ALGORITHMS.md).

---

## Install (development)

Requires Python 3.10–3.12.

```bash
# from the project folder
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -e ".[gui,dev]"
```

> **Folder-name caveat (macOS):** Python `venv` and PyInstaller reject a path that
> contains a colon `:`. Keep the project in a colon-free folder (e.g.
> `Sieve Tube and Plate Analysis App`).

## Run

**Easiest (macOS):** double-click **`Phloemetry.command`** in the project folder.
It sets up the environment on first run and launches the app.

**GUI (Terminal):**

```bash
phloemetry-gui                        # or: python -m phloemetry.ui.app
```

### Getting around

Phloemetry opens on a **start screen**: *Start a new project*, *Open an existing
project*, *Analyze a single image*, or *Analyze images into a project*, with
your recent projects underneath. Most work is project-shaped — a set of
micrographs analyzed, reviewed and exported together — so that is the front door.
Starting a project asks for its name, where it lives, and then the images: any
mix of individual files and folders, chosen in one place. The working window then
opens on the **Analyze** tab so the strategy, pore filters and conductivity
inputs can be set first; the button reads *Analyze N image(s) into <project>*
and the run starts when it is pressed. Two models are built in: **Desmond_unet_v1** (as in 0.2.0: learned pores; tube and plate from the classical pass) and **Desmond_unet_v2** (the same pores, with the sieve tube anchored by a bundled multi-region companion, the plate as the convex hull of the pores, plate-inside-tube and pores-inside-plate enforced, and the tilt correction and cut-away reconstruction; the one to use). More images can be added at any time from
*Projects → Add images or folders to project…*; images already analyzed are left
as they are.

Open projects and single images each get a **document tab** above the canvas,
left to right in the order opened. Tabs can be dragged into a different order and
closed from their ×. Closing or switching away from an image with unsaved
corrections asks whether to save them first.

Micrographs that carry no pixel-size metadata are noticed before a batch starts.
The app asks once how to calibrate them — enter the pixel size, or draw the
scale bar on each — with the option to apply one answer to every affected image,
or to skip them. Any running analysis can be cancelled from its progress panel;
results saved before the stop are kept.

Inside the working window, **Projects** (Ctrl+P) opens a tiled view of every known
project showing analyzed / reviewed counts and review progress; click a tile to
switch. **Home** returns to the start screen. The **Annotations (QC)** panel stays
docked as the per-image navigator.

### Recommended workflow (tube-driven)

1. **Open** an image and **calibrate** (metadata is read automatically for FEI/
   OME/ImageJ files; otherwise use the **Scale bar** tool or type µm/px).
2. **Draw the sieve tube** with your preferred tool — **Magnetic lasso** (snaps to
   the cell wall), **Freehand**, **Polygon**, or **Ellipse**. On finishing, a
   popup asks what it is → **"Set as sieve tube (detect pores inside)"**. The app
   fills in the pores within your outline and estimates the plate.
3. **Correct**: **Delete pore** / **Toggle exclude** by clicking; draw more shapes
   to **Add as pore**, **Set as sieve plate**, or **Exclude pores inside a region**.
   Every edit is saved as ground truth.
4. **Save to project** and/or **Export results**.

There is also a zero-click **Analyze** button (auto first pass) — useful as a
starting point, but the tube-driven path above is more reliable on cluttered
fields. One central tube is assumed per image.

**CLI / batch**

```bash
phloemetry info  path/to/image.tif                 # size, databar, embedded calibration
phloemetry analyze path/to/folder -o out/          # batch → per-image bundles + summary
phloemetry analyze img.tif --um-per-px 0.0193 -o out/
```

## Test

```bash
pytest                                # 38 tests: units, calibration, measurement,
                                      # stats, pipeline, export, project, ground truth
```

---

## Tech stack & why

| Concern | Choice | Rationale |
|--------|--------|-----------|
| Language | Python 3.10–3.12 | Keeps OpenCV/scikit-image and future PyTorch/ONNX in-language, on-device. |
| GUI | PySide6 (Qt) | `QGraphicsView` gives real zoom/pan + editable vector overlays for correction. LGPL, packages cleanly on Win/macOS. |
| CV | OpenCV + scikit-image | `regionprops` provides defensible area/perimeter (Crofton). |
| Data | pydantic + SQLite + JSON | Reproducible, ML-ready, round-trippable. |
| Export | pandas + openpyxl + Jinja2 | CSV/Excel/HTML. |
| Packaging | PyInstaller (+ Inno Setup / create-dmg) | One codebase → `.exe` and `.app`/`.dmg`. |
| ML (Phase 3) | PyTorch (train) → ONNX Runtime (ship) | Train offline; ship a lean inference path. |

## Repository layout

```
phloemetry/
  core/         headless analysis (see docs/ARCHITECTURE.md)
  ui/           PySide6 desktop app
  cli.py        batch CLI
tests/          pytest suite + synthetic fixtures
docs/           ALGORITHMS · ARCHITECTURE · DATA_SCHEMA · PACKAGING
packaging/      PyInstaller spec · macOS dmg script · Windows Inno Setup
PLAN.md         phased roadmap + running status
```

## Roadmap (summary)

1. **Phase 1 ✅** classical CV + calibration + measurement + correction UI + export + batch.
2. **Phase 2** annotation pipeline hardening + ground-truth curation.
3. **Phase 3** trainable U-Net/Cellpose model (ONNX), swappable with classical.
4. **Phase 4** packaged Windows `.exe` and macOS `.app`/`.dmg` (signing/notarization).

Full detail and status live in [`PLAN.md`](PLAN.md).

## License

MIT (see [`LICENSE`](LICENSE)). PySide6/Qt is used under the LGPLv3.
