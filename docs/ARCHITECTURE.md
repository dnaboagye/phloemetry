# Architecture

## Principle: headless core, thin clients

All science lives in a pure, unit-tested **core** (`phloemetry/core`). Two thin
clients sit on top and share the *exact same* core code path:

- **GUI** (`phloemetry/ui`) — PySide6 desktop app for interactive analysis and
  correction.
- **CLI** (`phloemetry/cli.py`) — headless batch processing (also used by CI).

Because both go through `core.pipeline`, interactive and batch results are
identical and reproducible. The core never imports Qt, so it runs anywhere.

```
                ┌─────────────────────────────┐
   GUI (Qt) ───►│                             │
                │   phloemetry.core           │◄─── CLI (batch)
   tests   ───►│   (headless analysis)        │
                └─────────────────────────────┘
```

## Core modules

| Module | Responsibility |
|--------|----------------|
| `schema.py` | Pydantic data contracts (results, params, on-disk JSON). |
| `units.py` | Length-unit parsing and conversion to µm. |
| `imageio.py` | Load TIFF/PNG/JPG/BMP; read FEI/OME/ImageJ calibration; detect databar. |
| `calibration.py` | Build calibration from scale bar / metadata / manual entry; error propagation. |
| `preprocessing.py` | Background flattening, denoise, CLAHE. |
| `segmentation.py` | Tissue / filled-region / hole extraction; multi-tube components. |
| `pores.py` | Pore instance extraction (closing, speck removal, watershed split). |
| `measure.py` | regionprops-based area/perimeter/diameter in calibrated units. |
| `stats.py` | Summary statistics over included pores. |
| `strategy.py` | `DetectionStrategy` interface + `Classical` (now) / `Model` (Phase 3). |
| `pipeline.py` | Orchestration: image + calibration + params → `ImageAnalysisResult`. |
| `overlay.py` | Draw tube/plate/pore overlays (shared by GUI review and PNG export). |
| `export.py` | JSON / CSV / Excel / annotated PNG / HTML report / batch aggregation. |
| `annotations.py` | COCO-style ground-truth export for model training. |
| `project.py` | Project folder layout + SQLite index + per-image calibration/result store. |

## Swappable detection

`AnalysisParams.strategy` selects `"classical"` or `"model"`. Both implement
`DetectionStrategy.detect(gray_roi, calibration, params) -> DetectionOutput`,
emitting the same intermediate representation (plate mask, parent tube mask, pore
label image). The pipeline turns that into calibrated measurements, so swapping
strategies changes nothing downstream. `ModelStrategy` is present from day one
(raising a clear "Phase 3" error) so the toggle and data schema are designed for
it up front.

## Data flow (single image)

```
load_image ─► (gray, rgb, sha1, suggested_calibration, databar) 
   │
   ├─ calibration: metadata ▸ or scale bar ▸ or manual
   ▼
analyze_array(loaded, calibration, params)
   │  strategy.detect ─► preprocess ─► segment ─► pores
   │  measure tubes/plates/pores ─► filter ─► stats
   ▼
ImageAnalysisResult  ─►  overlay / export / project store / ground truth
```

## GUI structure

- `app.py` — QApplication bootstrap (imports Qt lazily; core/CLI never need Qt).
- `main_window.py` — owns the current image/calibration/result; wires user intent
  to core calls; applies manual corrections and recomputes stats.
- `canvas.py` — `QGraphicsView` with scene coords = image pixels; modal tools
  (view/scalebar/add-pore/delete-pore/toggle-exclude/draw-tube/draw-plate).
- `widgets.py` — calibration, analysis-params, and results panels (forms that
  emit signals; no science).

## Threading (current limitation)

Analysis runs on the UI thread with a busy cursor. For very large images this
briefly blocks the UI. Moving `analyze_array` to a `QThread`/worker is a planned
enhancement (see roadmap) and does not affect the core API.
