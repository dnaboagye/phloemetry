"""Image loading, hashing, embedded-calibration reading, and databar detection.

Supported inputs: TIFF/TIF, PNG, JPG/JPEG, BMP. Images are loaded to an 8-bit
grayscale working array (analysis is intensity-based) plus, when available, the
original RGB for display/overlay.

Two SEM-specific concerns are handled here:

1. **Embedded calibration.** FEI/Thermo TIFFs store the physical pixel size in a
   ``FEI_HELIOS`` tag; OME-TIFF stores ``PhysicalSizeX/Y``; ImageJ TIFFs store a
   unit + spacing. When present, we return a ready-made :class:`Calibration` so
   the user does not have to draw the scale bar. The user can always override.
   We deliberately do *not* trust the plain TIFF ``XResolution``/``ResolutionUnit``
   tag as a scale, because on SEM exports it is usually a meaningless DPI value.

2. **Instrument databar.** Many SEM images append an info strip at the bottom
   (scale bar, magnification, timestamp). It must be excluded from analysis so it
   is not mistaken for tissue. We detect it from metadata (image height minus the
   scanned line count) or, failing that, from a dark near-uniform bottom band.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import tifffile

from . import units
from .schema import Calibration, CalibrationSource

SUPPORTED_SUFFIXES = {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp"}


@dataclass
class LoadedImage:
    """An image ready for analysis plus everything we learned while loading it."""

    path: str
    gray: np.ndarray                       # uint8, 2-D (H, W)
    rgb: Optional[np.ndarray] = None       # uint8, 3-D (H, W, 3) for display, if color
    sha1: str = ""
    metadata: dict = field(default_factory=dict)
    suggested_calibration: Optional[Calibration] = None
    databar_height: int = 0                # px of bottom strip to exclude (0 = none)
    warnings: list[str] = field(default_factory=list)

    @property
    def width(self) -> int:
        return int(self.gray.shape[1])

    @property
    def height(self) -> int:
        return int(self.gray.shape[0])

    @property
    def analysis_roi(self) -> tuple[int, int, int, int]:
        """(x, y, w, h) of the region to analyze (full image minus databar)."""
        h = self.height - self.databar_height
        return (0, 0, self.width, max(0, h))

    def analysis_gray(self) -> np.ndarray:
        """Grayscale cropped to the analysis ROI (databar removed)."""
        _, _, _, h = self.analysis_roi
        return self.gray[:h, :]


def sha1_of_file(path: str | Path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _to_uint8_gray(arr: np.ndarray) -> np.ndarray:
    """Collapse any array to a contiguous 8-bit single-channel image."""
    a = np.asarray(arr)
    if a.ndim == 3:
        # Drop alpha, convert to gray. cv2 expects BGR but luminance is order-robust enough;
        # use the standard Rec.601 weights on the first three channels.
        a = a[..., :3]
        a = cv2.cvtColor(a.astype(a.dtype), cv2.COLOR_RGB2GRAY) if a.dtype == np.uint8 else a[..., 0]
    if a.dtype != np.uint8:
        # Scale higher bit depths (uint16 etc.) to 8-bit by full-range normalization.
        a = a.astype(np.float64)
        lo, hi = float(np.min(a)), float(np.max(a))
        a = np.zeros_like(a, dtype=np.uint8) if hi <= lo else \
            ((a - lo) / (hi - lo) * 255.0).astype(np.uint8)
    return np.ascontiguousarray(a)


# --------------------------------------------------------------------------- #
# Embedded calibration readers
# --------------------------------------------------------------------------- #
def _calib_from_fei(tf: tifffile.TiffFile) -> Optional[Calibration]:
    try:
        md = tf.fei_metadata
    except Exception:
        md = None
    if not md:
        return None
    scan = md.get("Scan") or md.get("EScan") or {}
    pw = scan.get("PixelWidth")
    ph = scan.get("PixelHeight")
    if not pw:
        return None
    ux = units.meters_to_micron(float(pw))
    uy = units.meters_to_micron(float(ph)) if ph else ux
    return Calibration(um_per_px_x=ux, um_per_px_y=uy,
                       source=CalibrationSource.FEI_METADATA,
                       notes="Pixel size read from FEI_HELIOS Scan tag.")


def _calib_from_ome(tf: tifffile.TiffFile) -> Optional[Calibration]:
    try:
        xml = tf.ome_metadata
    except Exception:
        xml = None
    if not xml:
        return None
    mx = re.search(r'PhysicalSizeX="([0-9.eE+-]+)"', xml)
    my = re.search(r'PhysicalSizeY="([0-9.eE+-]+)"', xml)
    ux_unit = re.search(r'PhysicalSizeXUnit="([^"]+)"', xml)
    if not mx:
        return None
    unit = ux_unit.group(1) if ux_unit else "µm"
    try:
        ux = units.to_micron(float(mx.group(1)), unit)
        uy = units.to_micron(float(my.group(1)), unit) if my else ux
    except ValueError:
        return None
    return Calibration(um_per_px_x=ux, um_per_px_y=uy,
                       source=CalibrationSource.OME_METADATA,
                       notes="Pixel size read from OME-TIFF PhysicalSize tags.")


def _calib_from_imagej(tf: tifffile.TiffFile) -> Optional[Calibration]:
    try:
        ij = tf.imagej_metadata
    except Exception:
        ij = None
    if not ij:
        return None
    unit = ij.get("unit")
    if not unit:
        return None
    # ImageJ stores pixels-per-unit in XResolution; spacing = 1/res is unit/pixel.
    try:
        page = tf.pages[0]
        xr = page.tags.get("XResolution")
        yr = page.tags.get("YResolution")
        if not xr:
            return None
        num, den = xr.value
        res_x = num / den  # pixels per `unit`
        ux = units.to_micron(1.0 / res_x, unit)
        if yr:
            n2, d2 = yr.value
            uy = units.to_micron(1.0 / (n2 / d2), unit)
        else:
            uy = ux
    except (ValueError, ZeroDivisionError, TypeError):
        return None
    return Calibration(um_per_px_x=ux, um_per_px_y=uy,
                       source=CalibrationSource.IMAGEJ_METADATA,
                       notes="Pixel size read from ImageJ metadata.")


def probe_calibration(path: str | Path) -> Optional[Calibration]:
    """Read the embedded pixel size from a file's header without loading pixels.

    A batch has to know *before* it starts which images carry no calibration, so
    the user can be asked once, up front, rather than have those images silently
    fail on the worker thread. Loading every image in full just to find out would
    double the batch's I/O; TIFF metadata lives in the header, so this is cheap.
    Non-TIFF formats carry no pixel-size metadata this app reads, so they return
    None straight away.
    """
    path = Path(path)
    if path.suffix.lower() not in {".tif", ".tiff"}:
        return None
    try:
        with tifffile.TiffFile(str(path)) as tf:
            return (_calib_from_fei(tf) or _calib_from_ome(tf)
                    or _calib_from_imagej(tf))
    except Exception:                       # noqa: BLE001 - unreadable header
        return None


def _databar_height_from_fei(tf: tifffile.TiffFile, full_h: int) -> int:
    """FEI images record the scanned line count; the extra rows are the databar."""
    try:
        md = tf.fei_metadata or {}
    except Exception:
        return 0
    img = md.get("Image") or {}
    res_y = img.get("ResolutionY")
    if res_y and 0 < int(res_y) < full_h:
        return int(full_h - int(res_y))
    return 0


def detect_databar_height(gray: np.ndarray) -> int:
    """Heuristic databar detector for images without metadata.

    Returns the height (px) of a dark, near-uniform strip anchored at the bottom
    of the image, or 0 if none is confidently found. Scans upward from the bottom
    over at most the lower 30% of the image, treating a row as "databar-like" when
    most of its pixels are near-black (the typical black info strip with sparse
    white text).
    """
    h, w = gray.shape
    max_band = int(h * 0.30)
    near_black_frac = (gray < 25).mean(axis=1)  # per-row fraction of dark pixels
    band = 0
    for row in range(h - 1, h - 1 - max_band, -1):
        if near_black_frac[row] > 0.6:
            band += 1
        else:
            break
    # Require the band to be a plausible strip (>=2% of height) to avoid false hits.
    return band if band >= max(4, int(h * 0.02)) else 0


# --------------------------------------------------------------------------- #
# Public loader
# --------------------------------------------------------------------------- #
def load_image(path: str | Path, *, detect_databar: bool = True) -> LoadedImage:
    """Load a micrograph and extract calibration/databar hints.

    Raises ``FileNotFoundError`` / ``ValueError`` for missing or unsupported files.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    if path.suffix.lower() not in SUPPORTED_SUFFIXES:
        raise ValueError(f"Unsupported image type {path.suffix!r}. "
                         f"Supported: {sorted(SUPPORTED_SUFFIXES)}")

    warnings: list[str] = []
    metadata: dict = {}
    suggested: Optional[Calibration] = None
    databar = 0
    rgb: Optional[np.ndarray] = None

    if path.suffix.lower() in {".tif", ".tiff"}:
        with tifffile.TiffFile(path) as tf:
            arr = tf.asarray()
            full_h = arr.shape[0]
            for reader in (_calib_from_fei, _calib_from_ome, _calib_from_imagej):
                suggested = reader(tf)
                if suggested is not None:
                    break
            if detect_databar:
                databar = _databar_height_from_fei(tf, full_h)
            try:
                metadata = {"fei": tf.fei_metadata, "ome": bool(tf.ome_metadata)}
            except Exception:
                metadata = {}
        gray = _to_uint8_gray(arr)
        if arr.ndim == 3 and arr.shape[2] >= 3:
            rgb = np.ascontiguousarray(arr[..., :3].astype(np.uint8)) if arr.dtype == np.uint8 else None
    else:
        # PNG/JPG/BMP via OpenCV (handles most bit depths); keep color for display.
        bgr = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if bgr is None:
            raise ValueError(f"Failed to read image: {path}")
        if bgr.ndim == 3:
            rgb = cv2.cvtColor(bgr[..., :3], cv2.COLOR_BGR2RGB)
        gray = _to_uint8_gray(bgr if bgr.ndim == 2 else cv2.cvtColor(bgr[..., :3], cv2.COLOR_BGR2RGB))

    if detect_databar and databar == 0:
        databar = detect_databar_height(gray)
    if databar:
        warnings.append(f"Detected a {databar}px instrument databar; excluded from analysis.")
    if suggested is None:
        warnings.append("No embedded pixel size found; calibrate with the scale-bar tool "
                        "or enter µm/px manually before measuring.")

    return LoadedImage(
        path=str(path), gray=gray, rgb=rgb, sha1=sha1_of_file(path),
        metadata=metadata, suggested_calibration=suggested,
        databar_height=databar, warnings=warnings,
    )
