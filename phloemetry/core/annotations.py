"""Ground-truth / training-data schema for the trainable models.

Designed up front (per the brief) so corrections accumulate in an ML-ready form
from day one, even though the model itself lands later.

On-disk layout of a Phloemetry *project* (see :mod:`phloemetry.core.project`)::

    <project>/
      project.json          # project metadata + settings
      index.sqlite          # fast index of images, calibrations, results
      images/               # source micrographs (or references)
      annotations/          # <stem>_result.json  (our schema; the editable truth)
      ground_truth/         # coco_pores.json etc. (exported for training)
      masks/                # optional rasterized label PNGs (for U-Net training)
      results/              # analysis exports (csv/xlsx/overlay/report)
      models/               # trained model artifacts (.onnx) + model_card.json

The **annotation sidecar** is just an :class:`ImageAnalysisResult` whose polygons
the user has verified/corrected (``source`` = ``manual``/``corrected``). Ground
truth is produced by projecting those verified polygons into COCO instance
format. Keeping a single editable representation avoids drift between "results"
and "labels".
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np

from .schema import ImageAnalysisResult

CATEGORIES = [
    {"id": 1, "name": "pore", "supercategory": "sieve_plate"},
    {"id": 2, "name": "plate", "supercategory": "sieve_plate"},
    {"id": 3, "name": "tube", "supercategory": "sieve_tube"},
]


def _bbox_and_area(polygon) -> tuple[list[float], float]:
    if len(polygon) < 3:
        return [0, 0, 0, 0], 0.0
    pts = np.asarray(polygon, dtype=np.float64)
    x0, y0 = pts.min(axis=0)
    x1, y1 = pts.max(axis=0)
    # Shoelace area (px^2), for the COCO 'area' field only.
    x, y = pts[:, 0], pts[:, 1]
    area = 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))
    return [float(x0), float(y0), float(x1 - x0), float(y1 - y0)], float(area)


def _flatten(polygon) -> list[float]:
    out: list[float] = []
    for x, y in polygon:
        out.extend([float(x), float(y)])
    return out


def results_to_coco(results: Iterable[ImageAnalysisResult], *,
                    include_pores: bool = True,
                    include_plates: bool = True,
                    include_tubes: bool = True,
                    only_included_pores: bool = True) -> dict:
    """Project verified polygons from analysis results into a COCO dict.

    ``only_included_pores`` keeps just the pores that passed filtering (the clean
    positive set); set False to also emit edge/excluded pores (e.g. as a separate
    hard-negative review).
    """
    images, annotations = [], []
    ann_id = 1
    for img_id, r in enumerate(results, start=1):
        images.append({
            "id": img_id,
            "file_name": Path(r.image_path).name,
            "width": r.image_width,
            "height": r.image_height,
            "sha1": r.image_sha1,
            "um_per_px": r.calibration.um_per_px,
        })

        def add(polygon, cat_id, attrs):
            nonlocal ann_id
            if len(polygon) < 3:
                return
            bbox, area = _bbox_and_area(polygon)
            annotations.append({
                "id": ann_id, "image_id": img_id, "category_id": cat_id,
                "segmentation": [_flatten(polygon)], "bbox": bbox, "area": area,
                "iscrowd": 0, "attributes": attrs,
            })
            ann_id += 1

        if include_tubes:
            for t in r.tubes:
                add(t.polygon, 3, {"source": t.source.value})
        if include_plates:
            for p in r.plates:
                add(p.polygon, 2, {"source": p.source.value})
        if include_pores:
            for p in r.pores:
                if only_included_pores and p.excluded:
                    continue
                add(p.polygon, 1, {"source": p.source.value, "excluded": p.excluded,
                                   "area_um2": p.area_um2})

    return {
        "info": {"description": "Phloemetry ground truth", "version": "1.0"},
        "categories": CATEGORIES,
        "images": images,
        "annotations": annotations,
    }


def save_ground_truth(results: list[ImageAnalysisResult], path: str | Path, **kwargs) -> Path:
    import json
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results_to_coco(results, **kwargs), indent=2), encoding="utf-8")
    return path
