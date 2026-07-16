# Running plan & roadmap

Living document. Checkboxes reflect current state; update as work lands.

## Decisions locked (from kickoff)
- **Stack:** Python + PySide6 (Qt), OpenCV + scikit-image, pydantic/SQLite/JSON,
  PyTorch→ONNX for Phase 3, PyInstaller for packaging.
- **Scale bar (Phase 1):** manual draw + type value; **plus** automatic
  metadata calibration (FEI/OME/ImageJ) since the sample data carries it.
- **Multiple tubes/plates per image:** supported.
- **Labeled data:** some exists → ground-truth schema designed now; model in Phase 3.

## Environment notes
- Sample data are FEI Helios TIFFs: pixel size in `FEI_HELIOS` tag (~0.0193 µm/px),
  with a ~140 px instrument databar auto-detected and excluded.
- Keep the project in a **colon-free folder** (venv/PyInstaller reject `:`).

---

## Phase 1 — Classical pipeline + UI + export ✅ (complete)
- [x] Repo scaffold, packaging metadata, MIT license, `.gitignore`.
- [x] Unit handling + calibration (scale bar / metadata / manual) with uncertainty.
- [x] Image I/O: TIFF/PNG/JPG/BMP, FEI/OME/ImageJ calibration, databar detection.
- [x] Preprocessing: background flatten, NL-means denoise, CLAHE.
- [x] Segmentation: tissue/filled/holes; multi-tube components.
- [x] Pore extraction: closing, speck removal, watershed split.
- [x] Measurement: regionprops area (pixel-count) + Crofton perimeter, eq. diameter.
- [x] Stats + porosity; edge-touching exclusion.
- [x] Swappable strategy interface (classical now, model stub).
- [x] Overlay rendering; CSV/Excel/JSON/annotated-PNG/HTML-report export.
- [x] Batch CLI + aggregated summary.
- [x] Project store (SQLite index + per-image calibration + result sidecars).
- [x] PySide6 GUI: canvas (zoom/pan), calibration/params/results panels,
      analysis, overlays, correction tools (add/delete/exclude pore, redraw
      tube/plate), save-to-project, single + batch export.
- [x] Tests: 38 passing (units, calibration, measurement, stats, pipeline,
      export, databar, project, COCO). Validated on real FEI TIFFs.

### Phase 1 follow-ups
- [x] Single central tube per image (assumption locked in).
- [x] Dark-blob (black-tophat) pore detector robust to plate/lumen tone.
- [x] Tube-driven workflow: draw tube → detect pores inside → correct.
- [x] Drawing tools: polygon, freehand, ellipse, **magnetic lasso** (livewire).
- [x] Post-draw popup: Set tube / Set plate / Add pore / Exclude inside.
- [x] Thicker sieve-tube outline; double-click `.command` launcher.
- [x] Literature-based size presets (pore eq-diam ~0.1–15 µm; tube ~6–80 µm) driving
      detection and filtering.
- [x] CLAHE local-contrast pore detection (recovers low-contrast pores in dark plates).
- [x] Robust auto tube: pore-cluster with thick-wall barriers + leak-severing, complete
      convex-oval outline clamped to tube size. Validated on 2010/2015/011.
- [x] Tube & plate cross-sectional area in the Results panel + Excel summary.
- [x] Photoshop-style left tool rail (14 tools) + dark theme; line/polyline/angle
      measurement tools; text/arrow annotations.
- [ ] Auto detection still under-covers slanted/partial plates (2015 right side) and
      admits some false positives on textured neighbours — main driver for Phase 3 model.
- [ ] Run analysis/detection on a `QThread` so large images don't block the UI.
- [ ] Improve very-dark / dense-pore recall (currently under-detected in the
      darkest plate areas) — main driver for the Phase 3 model.
- [ ] Undo/redo stack for manual edits.
- [ ] Editable existing outlines (drag vertices) and snap-to-edge refine
      (active contour) for any drawn region.
- [ ] Scale-bar auto-detect (locate bar + OCR label) as an assist over manual.

## Phase 2 — Annotation & training-data pipeline
- [x] Training-dataset export (`core/dataset.py`): COCO instances + rasterized
      masks (uint16 pore instances, binary pore/plate/tube) + deterministic
      train/val split + `dataset_stats.json`, from accumulated annotations.
- [x] GUI: "Analyze folder into project…" (accumulate annotations) and
      "Export training dataset…". CLI: `phloemetry annotate` and `phloemetry dataset`.
- [x] `Project.export_training_dataset` + `load_results_from_dir` (consume a
      plain annotations folder). Existing `*_result.json` annotations reused
      directly (no separate import needed — they are already the project schema).
- [x] Dataset stats (pore size distribution, per-image counts, calibration mix). +4 tests.
- [x] Annotation QC view in the GUI: dockable panel listing every annotation with a
      reviewed/not-reviewed marker + counts; open on double-click. Opening an image
      restores its saved annotation; "Review annotations…" picker.
- [x] Containment invariants enforced in edits: pore ⊂ plate ⊂ tube (reject out-of-
      plate pore adds; clip plate to tube; drop pores outside a redrawn plate).

## Phase 3 — Trainable model (swappable with classical)
- [x] Pore model: fully-convolutional **U-Net** (`ml/unet.py`) + seed/watershed
      instance extraction (`pores.pores_from_probability`).
- [x] Training script (PyTorch) reading the exported dataset (`ml/train.py`);
      BCE+Dice, val Dice, best-checkpoint, ONNX export.
- [x] Export to ONNX; `ModelStrategy` runs via ONNX Runtime, offline, with tiling
      (`ml/predictor.OnnxPredictor`). Tube/plate still from robust pore-clustering.
- [x] `model_card.json` (arch, epochs, best val Dice, train/val counts, provenance).
- [x] CLI `phloemetry train` + `--model`; GUI Analysis tab model picker. See docs/ML.md.
      6 tests (ONNX predictor, ModelStrategy, full pipeline, tiling) — no torch needed.
- [ ] Train a real model once enough annotations are reviewed; benchmark vs classical.
- [ ] (Future) boundary channel + dedicated plate/tube models (masks already exported).

## Phase 4 — Packaging
- [ ] PyInstaller build green on Windows and macOS (spec already in `packaging/`).
- [ ] macOS: per-arch `.dmg` (Apple Silicon + Intel), codesign + notarize.
- [ ] Windows: Inno Setup `PhloemetrySetup.exe` (+ optional code signing).
- [ ] CI matrix producing signed artifacts; smoke-test on clean VMs.

---

## Milestone commits
- `Phase 1 core: …` — headless analysis core + CLI + tests.
- `Phase 1 GUI: …` — PySide6 app + correction tools.
- `Docs + packaging: …` — algorithms/architecture/schema/packaging + build specs.
