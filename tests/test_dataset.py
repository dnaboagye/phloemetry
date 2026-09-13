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


def test_export_resamples_to_a_target_pixel_size(tmp_path):
    """A 0.0179 um/px image exported at 0.0358 halves in size, masks with it."""
    import json
    import cv2
    import numpy as np
    from phloemetry.core.dataset import export_training_dataset
    from phloemetry.core.schema import (AnalysisParams, Calibration, CalibrationSource,
                                        ImageAnalysisResult, PlateMeasurement,
                                        PoreMeasurement, TubeMeasurement)
    src = tmp_path / "fine.png"
    cv2.imwrite(str(src), np.full((200, 300), 90, np.uint8))
    cal = Calibration(um_per_px_x=0.0179, um_per_px_y=0.0179, source=CalibrationSource.MANUAL_ENTRY)
    sq = [(20, 20), (120, 20), (120, 120), (20, 120)]
    r = ImageAnalysisResult(
        image_path=str(src), image_sha1="a" * 40, image_width=300, image_height=200,
        calibration=cal, params=AnalysisParams(), reviewed=True,
        tubes=[TubeMeasurement(id=1, area_um2=1, perimeter_um=1, equivalent_diameter_um=1,
                               centroid_px=(70, 70), polygon=[(10, 10), (290, 10), (290, 190), (10, 190)])],
        plates=[PlateMeasurement(id=1, area_um2=1, perimeter_um=1, centroid_px=(70, 70), polygon=sq)],
        pores=[PoreMeasurement(id=1, area_um2=1, area_px=1, perimeter_um=1, equivalent_diameter_um=1,
                               centroid_px=(60, 60), polygon=[(50, 50), (70, 50), (70, 70), (50, 70)],
                               plate_id=1)])
    out = tmp_path / "ds"
    export_training_dataset([r], out, val_fraction=0.0, target_um_per_px=0.0358)
    img = cv2.imread(str(out / "images" / "fine.png"), cv2.IMREAD_GRAYSCALE)
    plate = cv2.imread(str(out / "masks" / "plate" / "fine.png"), cv2.IMREAD_GRAYSCALE)
    assert img.shape == (100, 150) and plate.shape == (100, 150)
    assert (plate[10:60, 10:60] > 0).mean() > 0.95        # the square moved with the image
    splits = json.loads((out / "splits.json").read_text())
    assert splits["train"] == ["fine.png"]                # resampled image is what the loader reads
    stats = json.loads((out / "dataset_stats.json").read_text())
    assert stats["train_um_per_px"] == 0.0358 and stats["n_resampled"] == 1


def test_export_without_a_target_keeps_originals(tmp_path):
    import json
    import cv2
    import numpy as np
    from phloemetry.core.dataset import export_training_dataset
    from phloemetry.core.schema import (AnalysisParams, Calibration, CalibrationSource,
                                        ImageAnalysisResult, TubeMeasurement)
    src = tmp_path / "native.png"
    cv2.imwrite(str(src), np.zeros((40, 60), np.uint8))
    cal = Calibration(um_per_px_x=0.0358, um_per_px_y=0.0358, source=CalibrationSource.MANUAL_ENTRY)
    r = ImageAnalysisResult(image_path=str(src), image_sha1="b" * 40, image_width=60, image_height=40,
                            calibration=cal, params=AnalysisParams(),
                            tubes=[TubeMeasurement(id=1, area_um2=1, perimeter_um=1, equivalent_diameter_um=1,
                                                   centroid_px=(30, 20), polygon=[(0, 0), (59, 0), (59, 39), (0, 39)])])
    out = tmp_path / "ds"
    export_training_dataset([r], out, val_fraction=0.0)
    assert (out / "images" / "native.png").exists()
    stats = json.loads((out / "dataset_stats.json").read_text())
    assert stats["train_um_per_px"] is None and stats["n_resampled"] == 0
