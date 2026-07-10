"""Tests for databar detection, project persistence, and ground-truth export."""

import numpy as np

from phloemetry.core import Project
from phloemetry.core.annotations import results_to_coco
from phloemetry.core.calibration import calibration_from_um_per_px
from phloemetry.core.imageio import LoadedImage, detect_databar_height
from phloemetry.core.pipeline import analyze_array
from tests.fixtures.synthetic import make_synthetic_plate


def test_databar_detection(synthetic):
    detected = detect_databar_height(synthetic.gray)
    # Within a few px of the true strip height.
    assert abs(detected - synthetic.databar_height) <= 4


def test_no_databar_when_absent():
    syn = make_synthetic_plate(databar_um=0.0)
    assert detect_databar_height(syn.gray) == 0


def test_project_calibration_roundtrip(tmp_path):
    proj = Project.create(tmp_path / "proj")
    cal = calibration_from_um_per_px(0.0193)
    proj.save_calibration("abc123", "/img/x.tif", 100, 100, cal)
    got = proj.get_calibration("abc123")
    assert got is not None
    assert got.um_per_px == cal.um_per_px


def test_project_result_roundtrip(tmp_path):
    proj = Project.create(tmp_path / "proj")
    syn = make_synthetic_plate()
    loaded = LoadedImage(path="synthetic.tif", gray=syn.gray, sha1="s" * 40,
                         databar_height=syn.databar_height)
    result = analyze_array(loaded, calibration_from_um_per_px(syn.um_per_px))
    proj.save_result(result)
    back = proj.load_result("synthetic")
    assert back is not None
    assert back.image_stats.count == result.image_stats.count


def test_ground_truth_coco_shape(tmp_path):
    syn = make_synthetic_plate()
    loaded = LoadedImage(path="synthetic.tif", gray=syn.gray, sha1="s" * 40,
                         databar_height=syn.databar_height)
    result = analyze_array(loaded, calibration_from_um_per_px(syn.um_per_px))
    coco = results_to_coco([result])
    assert {"images", "annotations", "categories"} <= coco.keys()
    assert len(coco["images"]) == 1
    # At least the pores should be present as instance annotations.
    pore_anns = [a for a in coco["annotations"] if a["category_id"] == 1]
    assert len(pore_anns) >= 1
    assert all(len(a["segmentation"][0]) >= 6 for a in pore_anns)  # >=3 points
