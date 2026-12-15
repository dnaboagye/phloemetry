# Architecture

The analysis lives in `phloemetry/core`, which never imports Qt. Two thin clients
call it: the desktop app (`phloemetry/ui`, PySide6) and the command line
(`phloemetry/cli.py`). Both go through `core/pipeline.py`, so an image analyzed in
the app and in a batch gives the same result. [HOW_IT_WORKS.md](HOW_IT_WORKS.md)
is the detailed guide.

## Data flow for one image

```
load_image ─► grey image, SHA-1, embedded calibration, databar
   │
   ├─ calibration: metadata, scale bar or typed pixel size
   ▼
analyze_array(image, calibration, params)
   │  strategy.detect ─► tube, plate and pore masks
   │  measure ─► filter ─► statistics ─► k, plate corrections
   ▼
ImageAnalysisResult ─► overlay, export, project folder, training labels
```

`ImageAnalysisResult` is the analysis output, the object the reviewer edits, the
file a project stores and the label a model is trained on.

## Detection is swappable

`AnalysisParams.strategy` selects `"classical"` or `"model"`. Both implement
`DetectionStrategy.detect` and return the same intermediate form (tube mask, plate
mask, pore labels), so everything after detection is shared. What a model does
with its output is declared in its `model_card.json`
([ML.md](ML.md), "Model profiles").

## Core modules

| Module | Responsibility |
|--------|----------------|
| `schema.py` | Pydantic data contracts: parameters, calibration, results |
| `units.py`, `calibration.py`, `imageio.py` | units, calibration and its uncertainty, image loading, databar |
| `preprocessing.py`, `segmentation.py`, `pores.py` | background, contrast, cell geometry, pore extraction |
| `strategy.py` | classical and model detection |
| `measure.py`, `stats.py` | areas, perimeters and statistics in calibrated units |
| `pipeline.py` | orchestration and derived quantities |
| `conductivity.py` | k and each pore's contribution to it |
| `reconstruct.py`, `cut_edge.py`, `tilt.py`, `occlusion.py` | cut-through estimate, cut ends, plate angle, covered parts |
| `corrected.py` | the figures as reported, with corrections applied |
| `regions.py`, `edits.py`, `tubes.py` | redraws, edits that outlive them, several tubes |
| `overlay.py`, `export.py` | annotated images and result files |
| `project.py`, `appconfig.py`, `updates.py` | project folders, preferences, the update check |
| `dataset.py`, `annotations.py` | training sets and COCO export |

`phloemetry/ml` holds inference with ONNX Runtime and the training code, which
needs PyTorch and is not part of the packaged app.

## The app

`ui/main_window.py` owns the open images and turns user actions into calls to the
core. `ui/canvas.py` is the image view with its drawing tools, `ui/widgets.py` the
side panels, `ui/sources.py` the file and calibration dialogs, and `ui/worker.py`
the thread an analysis runs on.
