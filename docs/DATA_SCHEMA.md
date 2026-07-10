# Data schema & project layout

Designed up front (including the parts the Phase 3 model needs) so corrections
accumulate in an ML-ready form from day one.

## Project folder layout

A **project** is a directory created via the GUI ("Open/attach project") or
`Project.create(path)`:

```
<project>/
  project.json          # {name, schema_version}
  index.sqlite          # fast index: images (calibration) + results
  images/               # source micrographs (or references)
  annotations/          # <stem>_result.json  — the editable, verified truth
  ground_truth/         # coco_pores.json etc. — exported for training
  masks/                # optional rasterized label PNGs (U-Net targets)
  results/              # analysis exports (csv/xlsx/overlay/report)
  models/               # trained model artifacts (.onnx) + model_card.json
```

The **annotation sidecar** is an `ImageAnalysisResult` whose polygons the user has
verified/corrected. There is a single editable representation of "result" and
"label" — no drift between analysis output and training data.

## Result JSON (`ImageAnalysisResult`)

Key fields (see `phloemetry/core/schema.py` for the authoritative definition):

```jsonc
{
  "schema_version": 1,
  "app_version": "0.1.0",
  "created_utc": "2026-...Z",
  "image_path": "...", "image_sha1": "...",
  "image_width": 3072, "image_height": 2188,
  "analysis_roi": [0, 0, 3072, 2048],        // databar excluded
  "calibration": {
    "um_per_px_x": 0.0192708, "um_per_px_y": 0.0192708,
    "source": "fei_metadata", "rel_uncertainty": 0.0, "scalebar": null
  },
  "params": { "strategy": "classical", "preprocessing": {...},
              "segmentation": {...}, "pores": {...} },
  "tubes":  [ { "id", "area_um2", "perimeter_um", "equivalent_diameter_um",
                "centroid_px", "edge_touching", "source", "polygon" } ],
  "plates": [ { "id", "area_um2", "perimeter_um", "centroid_px", "tube_id",
                "pore_ids", "stats", "polygon", "source" } ],
  "pores":  [ { "id", "plate_id", "area_um2", "area_px", "perimeter_um",
                "equivalent_diameter_um", "eccentricity", "solidity",
                "edge_touching", "excluded", "exclude_reason",
                "centroid_px", "polygon", "source" } ],
  "image_stats": { "count", "mean_area_um2", "median_area_um2",
                   "sd_area_um2", "min_area_um2", "max_area_um2",
                   "total_pore_area_um2", "excluded_count" },
  "warnings": [ "..." ]
}
```

- All coordinates are **pixels** in `(x, y)`, origin top-left of the full image.
- All physical values are µm / µm² (unit is in the field name).
- `source ∈ {auto, manual, corrected}` records provenance of every geometry.

## Ground truth (COCO)

`annotations.results_to_coco(results)` projects verified polygons into COCO
instance format:

- `categories`: `1=pore`, `2=plate`, `3=tube`.
- Each annotation: `segmentation` (polygon), `bbox`, `area` (px²), and
  `attributes` (`source`, `excluded`, `area_um2`).
- `images` carry `width`, `height`, `sha1`, and `um_per_px`.

By default only *included* pores are exported (the clean positive set); excluded
pores can be emitted separately for hard-negative review.

## Rasterized masks (optional, for semantic models)

For U-Net-style training, `masks/` can hold per-image label PNGs. A pore label
image is available at analysis time (`DetectionOutput`), and any verified result
can be rasterized from its polygons via `measure.polygon_to_mask`. The exact
mask-export helper is a Phase 3 task; the schema and folder are reserved now.

## SQLite index (`index.sqlite`)

- `images(sha1 PK, path, width, height, calibration_json, updated_utc)` —
  per-image calibration keyed by content hash (survives renames/moves).
- `results(sha1 PK, result_path, n_tubes, n_plates, n_pores, porosity,
  created_utc)` — for fast batch listing without reading every JSON.
