"""Tests for the user-facing Excel format and the project registry."""

import openpyxl

from phloemetry.core import (
    export_project_csv,
    export_project_excel,
    export_single_image_excel,
)
from phloemetry.core import appconfig
from phloemetry.core.export import _IMG_COLS, _PORE_COLS, image_id
from phloemetry.core.calibration import calibration_from_um_per_px
from phloemetry.core.imageio import LoadedImage
from phloemetry.core.pipeline import analyze_array
from phloemetry.core.project import Project
from tests.fixtures.synthetic import make_synthetic_plate


def _result(path="synthetic.tif"):
    syn = make_synthetic_plate()
    loaded = LoadedImage(path=path, gray=syn.gray, sha1="s" * 40,
                         databar_height=syn.databar_height)
    return analyze_array(loaded, calibration_from_um_per_px(syn.um_per_px))


def test_single_image_excel_one_sheet(tmp_path):
    r = _result()
    out = export_single_image_excel(r, tmp_path / "one.xlsx")
    wb = openpyxl.load_workbook(out)
    assert len(wb.sheetnames) == 1
    ws = wb.active
    header = [c.value for c in ws[1]]
    assert header == _IMG_COLS + _PORE_COLS
    # first data row carries the image summary + first pore
    row2 = [c.value for c in ws[2]]
    assert row2[0] == image_id(r)                 # ImageID = filename
    assert row2[header.index("Number of Pores")] == r.image_stats.count
    assert row2[header.index("Pore Label")] is not None
    assert row2[header.index("Pore Radius (µm)")] is not None
    # subsequent rows: only the pore columns filled
    if ws.max_row >= 3:
        row3 = [ws.cell(3, i + 1).value for i in range(len(header))]
        assert row3[0] in (None, "")              # summary blank after first row
        assert row3[header.index("Pore Area (µm²)")] is not None
        assert row3[-1] is not None               # Pore Radius filled


def test_project_excel_summary_plus_per_image(tmp_path):
    r1, r2 = _result("a.tif"), _result("b.tif")
    out = export_project_excel([r1, r2], tmp_path / "proj.xlsx")
    wb = openpyxl.load_workbook(out)
    assert wb.sheetnames[0] == "Summary"
    assert wb.sheetnames[1:] == ["a", "b"]
    sm = wb["Summary"]
    assert [c.value for c in sm[1]] == _IMG_COLS
    assert sm.cell(2, 1).value == "a.tif" and sm.cell(3, 1).value == "b.tif"


def test_project_csv(tmp_path):
    out = export_project_csv([_result("a.tif")], tmp_path / "s.csv")
    text = out.read_text()
    assert "ImageID" in text and "a.tif" in text


def test_sheet_name_sanitized_and_deduped(tmp_path):
    # Two images whose stems collide after truncation still get distinct sheets.
    long = "x" * 40
    r1, r2 = _result(f"{long}.tif"), _result(f"{long}.tif")
    out = export_project_excel([r1, r2], tmp_path / "p.xlsx")
    names = openpyxl.load_workbook(out).sheetnames
    assert len(set(names)) == len(names)          # unique
    assert all(len(n) <= 31 for n in names)


def test_pdf_exports(tmp_path):
    import pytest
    pytest.importorskip("fpdf")
    from phloemetry.core import export_project_pdf, export_single_image_pdf
    r = _result("sample one.tif")   # non-latin filename would still be fine
    p1 = export_single_image_pdf(r, tmp_path / "one.pdf")
    p2 = export_project_pdf([r, _result("b.tif")], tmp_path / "proj.pdf")
    assert p1.read_bytes()[:4] == b"%PDF" and p1.stat().st_size > 800
    assert p2.read_bytes()[:4] == b"%PDF" and p2.stat().st_size > 800


def test_project_registry_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(appconfig, "CONFIG_DIR", tmp_path / ".phloemetry")
    monkeypatch.setattr(appconfig, "PROJECTS_FILE", tmp_path / ".phloemetry" / "projects.json")
    proj = Project.create(tmp_path / "proj")
    appconfig.register_project(proj.root, "MyProj")
    known = appconfig.known_projects()
    assert len(known) == 1 and known[0]["name"] == "MyProj"
    appconfig.forget_project(proj.root)
    assert appconfig.known_projects() == []
