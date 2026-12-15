# Data schema & project layout

A result, a reviewed annotation and a training label are the same file, so every
correction made in the app can be used to train a model.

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
  "app_version": "1.0.0",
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
                "pore_ids", "stats", "polygon", "source",
                "occlusions": [ { "id", "polygon", "area_um2", "inside_area_um2",
                                  "treatment", "source" } ],
                "visible_polygon", "visible_area_um2", "cover_estimate" } ],
  "pores":  [ { "id", "plate_id", "area_um2", "area_px", "perimeter_um",
                "equivalent_diameter_um", "eccentricity", "solidity",
                "edge_touching", "excluded", "exclude_reason",
                "centroid_px", "polygon", "source" } ],
  "removed_pores": [ [ [x, y], ... ] ],
  "image_stats": { "count", "mean_area_um2", "median_area_um2",
                   "sd_area_um2", "min_area_um2", "max_area_um2",
                   "total_pore_area_um2", "excluded_count" },
  "warnings": [ "..." ]
}
```

- `occlusions` are plate parts covered by other material, with the reviewer's
  `treatment` (`ask`, `exclude`, `estimate`, `complete`, `dismissed`; see
  `docs/ALGORITHMS.md` §7.8). An occlusion with `source` `manual` was drawn by
  the reviewer and may lie in the middle of the plate. `visible_polygon` is the
  plate outline as found and `visible_area_um2` its area; `polygon` differs from
  the outline as found only where an occlusion treated as `complete` reaches
  beyond it. `area_um2` is the area of `polygon` minus the parts of it under
  occlusions that are left out (`ask`, `exclude`, `estimate`), so it can be
  smaller than the area the polygon encloses. `visible_polygon` and
  `visible_area_um2` are set only while the plate has an occlusion, and all
  three fields are empty otherwise.
- An occlusion's `inside_area_um2` is the part of its area that lies inside the
  plate outline as found. That part is plate area already; the rest is area the
  outline goes around. `null` when it was not computed.
- `cover_estimate` is the whole plate when covered parts are included with
  estimated pores (treatment `estimate`): a record of the same form as
  `reconstruction`, with `source` `"covered"`. `null` when no cover has that
  treatment.
- A pore under a standing occlusion has `excluded` true and `exclude_reason`
  `"under covered part"`.
- `params.segmentation.follow_cut_edge` (default true) says whether the cut end
  of a hull plate was moved out to its real edge, and the tube of that plate
  completed from the lumen behind the cut (`docs/ALGORITHMS.md` §7.9).
  A plate outline traced that way is stored like any other `polygon`.
- A plate's `cut_edges` holds its cut end as the app found it: the stretches
  of `polygon` that border open lumen, each an open line of points in image
  pixels (`core/cut_edge.py`, `cut_edges`). Empty when none was found, when the
  option above is off, and with Builder V1 or classical detection. It is never a measurement. It tells
  the cut-through estimate that the plate is cut and where
  (`docs/ALGORITHMS.md` §7.3 and §7.9), and it is found again when the plate
  or its tube is redrawn.
- `removed_pores` holds the outlines (image pixels) of detected pores the
  reviewer deleted, so that a tube or plate redraw does not detect them again
  (`docs/ALGORITHMS.md` §7.6). Empty when there are none.
- A plate may also carry `reconstruction` (the cut-through estimate) and `tilt`
  (the angle correction), each `null` when that correction was off. The fields
  the reported figures are built from are `reconstruction.ok`,
  `reconstructed_area_um2`, `estimated_missing_pores`,
  `estimated_missing_pore_area_um2`, and `tilt.ok`, `cos_theta`, `area_factor`.
  The k fields of both records are `null` unless sieve element length and plate
  thickness were given. `area_um2`, `stats` and the pores always hold the plate
  as measured; `core/corrected.py` gives the figures as reported
  (`docs/ALGORITHMS.md` §7.4a).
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
can be rasterized from its polygons via `measure.polygon_to_mask`.
`phloemetry dataset` writes the images, the masks and the split of a training
set (`core/dataset.py`, [`ML.md`](ML.md)).

## SQLite index (`index.sqlite`)

- `images(sha1 PK, path, width, height, calibration_json, updated_utc)` —
  per-image calibration keyed by content hash (survives renames/moves).
- `results(sha1 PK, result_path, n_tubes, n_plates, n_pores, porosity,
  created_utc)` — for fast batch listing without reading every JSON.
