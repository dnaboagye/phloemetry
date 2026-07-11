"""Tests for the Phase 2 training-data pipeline."""

import json

import cv2
import numpy as np

from phloemetry.core import (
    Project,
    analyze_array,
    dataset_stats,
    export_training_dataset,
    load_results_from_dir,
    rasterize_result,
)
from phloemetry.core.calibration import calibration_from_um_per_px
from phloemetry.core.imageio import LoadedImage
from tests.fixtures.synthetic import make_synthetic_plate


def _result():
    syn = make_synthetic_plate()
    loaded = LoadedImage(path="synthetic.tif", gray=syn.gray, sha1="s" * 40,
                         databar_height=syn.databar_height)
    return analyze_array(loaded, calibration_from_um_per_px(syn.um_per_px))


def test_rasterize_shapes_and_labels():
    r = _result()
    masks = rasterize_result(r)
    n_incl = sum(1 for p in r.pores if not p.excluded)
    assert masks["pores_instance"].dtype == np.uint16
    assert masks["pores_instance"].shape == (r.image_height, r.image_width)
    assert int(masks["pores_instance"].max()) == n_incl        # one id per pore
    assert masks["tube"].max() == 255 and masks["plate"].max() == 255
    # binary pore mask agrees with the instance labels
    assert np.array_equal(masks["pores_binary"] > 0, masks["pores_instance"] > 0)


def test_dataset_stats():
    r = _result()
    s = dataset_stats([r, r])
    assert s["n_images"] == 2
    assert s["n_pores_total"] == 2 * r.image_stats.count
    assert "median_um2" in s["pore_area_distribution_um2"]


def test_export_training_dataset(tmp_path):
    r = _result()
    summary = export_training_dataset([r, r, r, r], tmp_path / "ds",
                                      val_fraction=0.25, seed=1, copy_images=False)
    assert summary["n_images"] == 4
    assert summary["n_train"] + summary["n_val"] == 4
    assert summary["n_val"] == 1
    ds = tmp_path / "ds"
    for rel in ("annotations/instances_train.json", "annotations/instances_val.json",
                "splits.json", "dataset_stats.json", "README.md"):
        assert (ds / rel).exists(), rel
    # instance mask exists and is a valid label image
    inst_masks = list((ds / "masks" / "pores_instance").glob("*.png"))
    assert inst_masks
    lab = cv2.imread(str(inst_masks[0]), cv2.IMREAD_UNCHANGED)
    assert lab.dtype == np.uint16 and lab.max() >= 1
    # COCO has pore annotations
    coco = json.loads((ds / "annotations" / "instances_train.json").read_text())
    assert any(a["category_id"] == 1 for a in coco["annotations"])


def test_project_export_and_load_roundtrip(tmp_path):
    proj = Project.create(tmp_path / "proj")
    proj.save_result(_result())
    loaded = load_results_from_dir(proj.root / "annotations")
    assert len(loaded) == 1
    summary = proj.export_training_dataset(tmp_path / "out", copy_images=False)
    assert summary["n_images"] == 1
