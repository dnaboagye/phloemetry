"""Headless analysis core — the science layer shared by GUI, CLI, and tests.

Public API (import from :mod:`phloemetry.core`):

* :func:`analyze_file`, :func:`analyze_array` — run the full pipeline.
* :func:`calibration_from_scalebar`, :func:`calibration_from_um_per_px`.
* :func:`load_image` — load a micrograph + read embedded calibration/databar.
* schema models (:class:`ImageAnalysisResult`, :class:`AnalysisParams`, ...).
* :class:`Project` — on-disk project/calibration/result store.
* export helpers (:func:`export_all`, :func:`export_batch`, ...).
"""

from .calibration import (
    calibration_from_scalebar,
    calibration_from_um_per_px,
    area_uncertainty_fraction,
    length_uncertainty_fraction,
)
from .export import (
    aggregate_batch,
    export_all,
    export_batch,
    export_excel,
    export_project_csv,
    export_project_excel,
    export_project_pdf,
    export_report_html,
    export_single_image_csv,
    export_single_image_excel,
    export_single_image_pdf,
    read_result_json,
    write_result_json,
)
from .dataset import (
    dataset_stats,
    export_training_dataset,
    load_results_from_dir,
    rasterize_result,
)
from .imageio import LoadedImage, load_image
from .overlay import render_overlay, save_overlay_png
from .pipeline import UncalibratedError, analyze_array, analyze_file
from .project import Project
from .regions import detect_pores_in_region, rebuild_plate_stats
from .schema import (
    AnalysisParams,
    Calibration,
    CalibrationSource,
    DetectionStrategyName,
    ImageAnalysisResult,
    PlateMeasurement,
    PoreMeasurement,
    PoreParams,
    PreprocessingParams,
    SegmentationParams,
    TubeMeasurement,
)

__all__ = [
    "analyze_file", "analyze_array", "UncalibratedError",
    "calibration_from_scalebar", "calibration_from_um_per_px",
    "area_uncertainty_fraction", "length_uncertainty_fraction",
    "load_image", "LoadedImage",
    "render_overlay", "save_overlay_png",
    "export_all", "export_batch", "export_excel", "export_report_html",
    "export_single_image_excel", "export_single_image_csv", "export_single_image_pdf",
    "export_project_excel", "export_project_csv", "export_project_pdf",
    "aggregate_batch", "read_result_json", "write_result_json",
    "detect_pores_in_region", "rebuild_plate_stats",
    "export_training_dataset", "dataset_stats", "rasterize_result", "load_results_from_dir",
    "Project",
    "AnalysisParams", "Calibration", "CalibrationSource", "DetectionStrategyName",
    "ImageAnalysisResult", "PlateMeasurement", "PoreMeasurement",
    "PoreParams", "PreprocessingParams", "SegmentationParams", "TubeMeasurement",
]
