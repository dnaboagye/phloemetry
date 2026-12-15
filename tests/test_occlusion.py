"""Material lying over a sieve plate: detection, treatments, and the panel around them."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
import pytest

from phloemetry.core import occlusion as occ
from phloemetry.core import measure as measure_ops
from phloemetry.core.schema import (
    AnalysisParams, Calibration, CalibrationSource, ImageAnalysisResult, PlateMeasurement,
    PlateOcclusion, PoreStats)

CAL = Calibration(um_per_px_x=0.04, um_per_px_y=0.04, source=CalibrationSource.MANUAL_ENTRY)


def _scene(notch_grey: int):
    """A round plate with pores and a wedge left out of its outline.

    Tube: disc r=180. Plate: disc r=150 minus a band 44 px wide running from
    the centre to the right edge. The band is painted ``notch_grey``.
    """
    h = w = 420
    yy, xx = np.mgrid[:h, :w]
    r = np.hypot(xx - 210, yy - 210)
    tube = r <= 180
    band = (np.abs(yy - 210) <= 22) & (xx >= 215)
    plate = (r <= 150) & ~band
    gray = np.full((h, w), 200, np.uint8)       # wall
    gray[tube] = 60                             # lumen floor
    gray[r <= 150] = 120                        # plate web
    pores = np.zeros((h, w), bool)
    for cy in range(80, 350, 30):
        for cx in range(80, 350, 30):
            if plate[cy - 8:cy + 9, cx - 8:cx + 9].all():
                cv2.circle(gray, (cx, cy), 7, 25, -1)
                cv2.circle(pores.view(np.uint8), (cx, cy), 7, 1, -1)
    gray[band & (r <= 150)] = notch_grey
    return gray, plate, tube, pores


def test_bright_notch_is_an_occlusion():
    gray, plate, tube, pores = _scene(notch_grey=190)
    found = occ.find_occlusions(gray, plate, tube, pores, CAL)
    assert len(found) == 1
    m = found[0]
    assert not (m & plate).any()                # beside the visible plate, never on it
    assert m[210, 300]                          # in the band
    assert 6.0 < m.sum() * 0.04 ** 2 < 11.0     # 44 px x ~135 px band = ~9.5 um2


def test_dark_notch_is_a_gap_not_an_occlusion():
    # A cut-away shows the lumen behind the plate: as dark as the pores.
    gray, plate, tube, pores = _scene(notch_grey=30)
    assert occ.find_occlusions(gray, plate, tube, pores, CAL) == []


def test_convex_plate_has_no_occlusion():
    gray, plate, tube, pores = _scene(notch_grey=190)
    whole = np.hypot(*(np.mgrid[:420, :420] - 210)) <= 150
    assert occ.find_occlusions(gray, whole, tube, pores, CAL) == []


def _plate_with_record(treatment="ask"):
    gray, plate, tube, pores = _scene(notch_grey=190)
    masks = occ.find_occlusions(gray, plate, tube, pores, CAL)
    mm = measure_ops.measure_mask(plate, CAL)
    pl = PlateMeasurement(id=1, area_um2=mm.area_um2, perimeter_um=mm.perimeter_um,
                          centroid_px=mm.centroid_px, polygon=mm.polygon,
                          stats=PoreStats(count=40, total_pore_area_um2=10.0),
                          occlusions=occ.records_from_masks(masks, CAL, treatment),
                          visible_polygon=mm.polygon)
    return pl, plate.shape


def test_complete_extends_the_plate_and_exclude_puts_it_back():
    pl, shape = _plate_with_record()
    visible_area, visible_poly = pl.area_um2, list(pl.polygon)
    covered = pl.covered_area_um2()
    assert covered > 0

    occ.set_treatment(pl, "complete")
    assert occ.apply_treatments(pl, shape, CAL) is True
    # The plate grew by about the covered area (the seam between them is closed too).
    assert pl.area_um2 == pytest.approx(visible_area + covered, rel=0.04)
    assert pl.visible_polygon == visible_poly

    occ.set_treatment(pl, "exclude")
    assert occ.apply_treatments(pl, shape, CAL) is True
    assert pl.polygon == visible_poly           # exactly the outline that was found
    assert pl.area_um2 == pytest.approx(visible_area, rel=1e-6)


@pytest.mark.parametrize("treatment", ["ask", "exclude", "estimate", "dismissed"])
def test_other_treatments_leave_the_measured_plate_alone(treatment):
    pl, shape = _plate_with_record()
    area, poly = pl.area_um2, list(pl.polygon)
    occ.set_treatment(pl, treatment)
    assert occ.apply_treatments(pl, shape, CAL) is False
    assert pl.area_um2 == area and pl.polygon == poly


def test_whole_plate_estimate_keeps_porosity():
    pl, _shape = _plate_with_record("estimate")
    whole = occ.whole_plate(pl)
    f = 1.0 + pl.covered_area_um2("estimate") / pl.area_um2
    assert whole["plate_area_um2"] == pytest.approx(pl.area_um2 * f)
    assert whole["pore_count"] == pytest.approx(40 * f)
    assert whole["pore_area_um2"] / whole["plate_area_um2"] == pytest.approx(10.0 / pl.area_um2)
    # Only the "estimate" treatment reports whole-plate totals.
    occ.set_treatment(pl, "exclude")
    assert occ.whole_plate(pl) is None


def test_pending_and_dismissed():
    pl, _ = _plate_with_record()
    result = ImageAnalysisResult.model_construct(plates=[pl])
    assert occ.pending(result) == [pl]
    occ.set_treatment(pl, "dismissed")
    assert occ.pending(result) == []
    assert pl.covered_area_um2() == 0.0         # a dismissed one is not an occlusion
    with pytest.raises(ValueError):
        occ.set_treatment(pl, "ignore")


def test_results_saved_before_occlusions_still_load():
    old = {"id": 1, "area_um2": 10.0, "perimeter_um": 12.0, "centroid_px": [5, 5]}
    pl = PlateMeasurement.model_validate(old)
    assert pl.occlusions == [] and pl.visible_polygon == []
    assert AnalysisParams.model_validate({}).segmentation.occlusion == "ask"
    back = PlateMeasurement.model_validate_json(PlateMeasurement(
        id=1, area_um2=1.0, perimeter_um=1.0, centroid_px=(0, 0),
        occlusions=[PlateOcclusion(id=1, area_um2=2.5, treatment="estimate")]).model_dump_json())
    assert back.occlusions[0].treatment == "estimate"


# --------------------------------------------------------------------------- #
# The Analyze tab and the results panel
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def app():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def test_calibration_is_one_section_with_the_value_in_its_header(app):
    from phloemetry.ui.widgets import CalibrationPanel
    panel = CalibrationPanel()
    assert panel.section.header.text() == "Calibration"
    assert panel.section.value.text() == "Not calibrated"
    assert panel.section.header.isChecked()             # nothing calibrated: open
    panel.show_calibration(Calibration(um_per_px_x=0.035972, um_per_px_y=0.035972,
                                       source=CalibrationSource.FEI_METADATA))
    assert panel.section.value.text() == "0.03597 µm/px"
    assert not panel.section.header.isChecked()         # calibrated: folded away
    assert panel.method.currentIndex() == panel.META
    panel.show_calibration(Calibration(um_per_px_x=0.02, um_per_px_y=0.02,
                                       source=CalibrationSource.MANUAL_ENTRY))
    assert panel.method.currentIndex() == panel.MANUAL
    # One method's controls at a time.
    panel.method.setCurrentIndex(panel.BAR)
    assert [not p.isHidden() for p in panel.pages] == [False, True, False]


def test_image_processing_holds_the_plate_corrections_and_the_occlusion_choice(app):
    from phloemetry.ui.widgets import ParamsPanel
    panel = ParamsPanel()
    assert panel.sec_pre.header.text() == "Image Processing"
    for w in (panel.k_reconstruct, panel.k_tilt, panel.k_show_tilt, panel.occlusion):
        assert panel.sec_pre.content.isAncestorOf(w)
        assert not panel.sec_k.content.isAncestorOf(w)
    assert panel.params().segmentation.occlusion == "ask"
    panel.occlusion.setCurrentIndex(panel.occlusion.findData("complete"))
    assert panel.params().segmentation.occlusion == "complete"


def test_results_show_a_radius_for_tube_plate_and_pores(app):
    import math
    from phloemetry.ui.widgets import ResultsPanel
    assert ResultsPanel._radius(math.pi * 4.0) == pytest.approx(2.0)

    class P:                                            # two pores: radii 1 and 2
        def __init__(self, a, excluded=False):
            self.area_um2, self.excluded = a, excluded
    rows = "".join(ResultsPanel._pore_rows(
        PoreStats(count=2), [P(math.pi), P(math.pi * 4), P(100.0, excluded=True)]))
    assert "Mean pore radius" in rows and "1.500 µm" in rows


def test_occlusion_dialog_choices(app):
    from PySide6.QtWidgets import QDialog
    from phloemetry.ui.widgets import OcclusionDialog
    dlg = OcclusionDialog("x")
    assert dlg._values == ["exclude", "estimate", "complete", "dismissed"]
    assert dlg.choice() is None                         # not accepted yet
    dlg._group.button(2).setChecked(True)
    dlg.setResult(QDialog.Accepted)
    assert dlg.choice() == "complete"
    assert OcclusionDialog("x", batch=True)._values == [
        "exclude", "estimate", "complete", "ask", "off"]
