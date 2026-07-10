# Algorithms & measurement methodology

This document specifies exactly how Phloemetry turns pixels into numbers, so the
measurements are scientifically defensible and reproducible. Every reported value
traces back to the operations below plus the recorded parameter set.

## 1. Calibration (pixels → micrometres)

### 1.1 From a drawn scale bar
The user draws a line over the printed scale bar between endpoints
`p1 = (x₁,y₁)` and `p2 = (x₂,y₂)` (pixels) and states its length `L` in a unit
`u` (e.g. `10 µm`).

```
scalebar_length_px = ‖p2 − p1‖₂ = sqrt((x₂−x₁)² + (y₂−y₁)²)
L_um               = to_micron(L, u)
um_per_px          = L_um / scalebar_length_px
```

Unit conversion (`phloemetry/core/units.py`) supports nm, µm (both the U+00B5
micro sign and U+03BC Greek mu), mm, cm, m. Unknown units raise rather than
guess.

### 1.2 From embedded metadata (preferred when present)
- **FEI/Thermo TIFF** (`FEI_HELIOS` tag): `Scan.PixelWidth` / `Scan.PixelHeight`
  in **metres** → µm. This is exact and needs no scale bar.
- **OME-TIFF**: `PhysicalSizeX/Y` (+ unit) from the OME-XML.
- **ImageJ TIFF**: `unit` + `XResolution` (pixels per unit) → µm/px.

The plain TIFF `XResolution`/`ResolutionUnit` tag is **deliberately ignored** as a
scale, because on SEM exports it is typically a meaningless DPI value.

### 1.3 Manual entry
The user may type `µm/px` directly (e.g. from an instrument logbook).

### 1.4 Anisotropic pixels
Calibration stores `um_per_px_x` and `um_per_px_y` separately.
- **Lengths/perimeters** use the isotropic pixel size `um_per_px = √(x·y)`.
- **Areas** use `area_um2_per_px2 = um_per_px_x · um_per_px_y`, which is exact
  even when pixels are non-square.

### 1.5 Calibration uncertainty
Endpoint placement dominates scale-bar error. With per-endpoint 1σ placement
`σ_e` (≈1 px for a crisp bar), the bar length has absolute uncertainty
`√2·σ_e`, so:

```
relative uncertainty on um_per_px  =  √2·σ_e / scalebar_length_px
relative uncertainty on any length =  same
relative uncertainty on any area   =  2 × (length rel. uncertainty)   # area ∝ length²
```

This is recorded in `Calibration.rel_uncertainty` and reported in exports. It is
a *calibration* error bound; it does not include segmentation error, which is why
manual review/correction exists.

## 2. Preprocessing (real SEM artifacts)

Applied in order, each toggleable and recorded:
1. **Background flattening** — subtract a morphological opening with an elliptical
   structuring element of physical radius `background_ball_um` (converted to px
   via calibration, so it is magnification-independent). Removes shading/uneven
   illumination; result is re-stretched to full 8-bit range.
2. **Denoising** — OpenCV non-local-means (`fastNlMeansDenoising`), edge-
   preserving so pore rims survive.
3. **Local contrast** — CLAHE with clip limit and tile grid, to normalize
   contrast across regions of differing brightness (charging, gradients).

## 3. Detection

Domain model (confirmed from reference imagery): each micrograph frames **one
central sieve tube** — a cell whose bright wall ring encloses a darker lumen —
identified by its **sieve plate**, the region bearing the dark sieve **pores**.
Pores are **dark holes**, but their surround varies (mid-gray plate on some
images, already-dark lumen on others), so a single global threshold is unreliable.

### 3.1 Pores — dark-blob detector
Two conditions must both hold (this rejects the mid-gray wall/lumen shoulders a
black-tophat alone would flag):

- **Local darkness**: strong **black-tophat** response with a structuring element
  sized to `max_diameter_um` (dark relative to a pore-sized neighbourhood).
- **Absolute darkness**: the pixel is in the dark class of a global Otsu split.

Candidates are then instance-split (§4) and **shape-filtered**: dropped if too
small (`min_area_um2`), implausibly large, or not compact (`solidity < 0.6`).

### 3.2 Two ways to get the tube region
- **Tube-driven (recommended, most reliable):** the user draws the sieve-tube
  outline (freehand / magnetic lasso / polygon / ellipse) and the app detects
  pores *inside* it. Detecting within a known plate region is far more robust than
  guessing which cell is the tube. The plate defaults to the convex hull of the
  detected pores; both are editable.
- **Auto (zero-click first pass):** pores are detected everywhere, grouped into
  fields by dilation, and the field scored highest by pore area **biased toward
  the image centre** (the *central* tube) is selected. Its enclosing bright-wall
  cell becomes the tube if it is a clean, non-border cell; otherwise a dilated
  convex hull of the pore field is used. The auto pass is a starting point — on
  cluttered fields it may mis-pick, which is why the tube-driven path exists.

> Honest limitation: very dark, densely packed pores in the darkest part of a
> plate can be under-detected (low local contrast), and neighbouring non-pore dark
> features can be over-detected. This semantic gap is precisely what the Phase 3
> trained model addresses; until then, manual correction closes it.

## 4. Pore instance extraction

From the dark-blob mask for a region:
1. **Close broken rims** with an elliptical element of radius `close_um`.
2. **Drop specks** below `min_area_um2` (noise floor) before splitting.
3. **Split touching pores** (if `watershed`): Euclidean distance transform →
   local-maxima seeds (min separation ≈ radius of the smallest allowed pore) →
   watershed on the inverted distance, constrained to the mask.

The output is an integer **label image**; re-filtering does not require
re-segmentation.

## 5. Measurement (calibrated, defensible)

Per region (`phloemetry/core/measure.py`, via `skimage.measure.regionprops`):

- **Area** = pixel count of the filled region (`regionprops.area`) ×
  `area_um2_per_px2`. Counting pixels is exact and robust for jagged biological
  boundaries; it is preferred over the shoelace polygon area, which is sensitive
  to contour simplification.
- **Perimeter** = `regionprops.perimeter_crofton` × `um_per_px`. The Crofton
  estimator is far less biased than the naive 4-/8-connected boundary length,
  which overestimates perimeter on diagonal/curved edges (the "staircase"
  effect).
- **Equivalent diameter** = `2·√(area/π)` (µm) — the diameter of a circle of
  equal area.
- **Shape**: eccentricity and solidity from `regionprops` (used for filtering and
  QC).
- **Edge-touching**: the region's bounding box reaches the analysis-ROI border,
  i.e. the object is partial. Such pores are flagged and, by default, excluded
  from statistics (`exclude_edge`). Partial plates at image edges are handled the
  same way.

The **analysis ROI** is the full image minus the detected instrument databar, so
the scale bar and text are never measured as tissue.

## 6. Statistics & porosity

Over the **included** pores of each plate (edge/filtered pores excluded, and
counted separately):

```
count, mean, median, min, max, total_pore_area      (areas in µm²)
SD = sample standard deviation (ddof = 1); 0 for n < 2
porosity = total_included_pore_area / plate_area     (0..1, guarded for area 0)
```

An image-level aggregate is computed across all plates. The batch summary uses
image totals: `porosity = Σ pore area / Σ plate area`.

## 7. Reproducibility

Each result stores the full `AnalysisParams`, the `Calibration` (incl. source and
uncertainty), the app version, the image SHA-1, and UTC timestamp. Re-running with
the same image + params reproduces the numbers (verified by
`tests/test_pipeline.py::test_reproducible`). Manual edits are recorded with a
`source` of `manual`/`corrected` so provenance is never lost and corrections can
be exported as model training data.
```
