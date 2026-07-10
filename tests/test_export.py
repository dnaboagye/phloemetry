"""Export round-trip and batch aggregation tests."""

import numpy as np

from phloemetry.core import export
from phloemetry.core.pipeline import analyze_array


def test_json_roundtrip(tmp_path, loaded_from_synthetic, synthetic_calibration):
    result = analyze_array(loaded_from_synthetic, synthetic_calibration)
    p = tmp_path / "r.json"
    export.write_result_json(result, p)
    back = export.read_result_json(p)
    assert back.image_stats.count == result.image_stats.count
    assert back.plates[0].area_um2 == result.plates[0].area_um2
    assert len(back.pores) == len(result.pores)


def test_dataframes_shapes(loaded_from_synthetic, synthetic_calibration):
    result = analyze_array(loaded_from_synthetic, synthetic_calibration)
    assert len(export.pores_dataframe(result)) == len(result.pores)
    assert len(export.plates_dataframe(result)) == len(result.plates)
    assert len(export.tubes_dataframe(result)) == len(result.tubes)


def test_export_all_writes_bundle(tmp_path, loaded_from_synthetic, synthetic_calibration, synthetic):
    result = analyze_array(loaded_from_synthetic, synthetic_calibration)
    paths = export.export_all(result, synthetic.gray, tmp_path, stem="synth")
    for key in ("json", "excel", "overlay", "report"):
        assert paths[key].exists(), f"{key} not written"
    assert (tmp_path / "synth_pores.csv").exists()


def test_batch_aggregate(loaded_from_synthetic, synthetic_calibration):
    r = analyze_array(loaded_from_synthetic, synthetic_calibration)
    df = export.aggregate_batch([r, r])
    assert len(df) == 2
    assert "porosity" in df.columns
    assert "n_pores" in df.columns


def test_summary_row_keys(loaded_from_synthetic, synthetic_calibration):
    r = analyze_array(loaded_from_synthetic, synthetic_calibration)
    row = export.summary_row(r)
    for k in ("image", "n_pores", "porosity", "um_per_px", "calibration_source"):
        assert k in row
