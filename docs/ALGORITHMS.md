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

## 7. Sieve tube–specific conductivity (k)

Optional, and **off unless the user supplies two inputs** that a face-on
micrograph cannot provide. Since 0.3.0 every k is reported **twice**: with the
Sampson pore-entrance term (§7.1; the primary figure, which every estimate in
§7.2–7.4 is built on) and without it (equation 2 exactly as printed). Nothing
selects between them; the Results panel and the export carry both. Implemented in `core/conductivity.py` after
Mullendore, Windt, Van As & Knoblauch (2010), *Plant Cell* 22:579–593
([10.1105/tpc.109.070094](https://doi.org/10.1105/tpc.109.070094)).

That paper gives two forms. We implement their **equation 2**, which sums over
every individual pore rather than assuming `Np` pores of average size — the form
they used, and the one Phloemetry can evaluate exactly because it measures each
pore separately:

```
k = [ ( Σ_p  rp⁴ / (8·lp) )⁻¹  +  ( r⁴ / (8·l) )⁻¹ ]⁻¹ · ( l / r² )      (µm²)
```

The first term is the sieve plate (its pores acting together), the second the
sieve element lumen; the reciprocal-of-reciprocals combines them.

**Radii come from areas.** Pores and plates are not circular, so the paper
converts area to an equivalent radius, `r = √(a/π)` — "a kind of mathematical
rounding to receive an accurate average radius" — taking the pore radius from
**pore area** and the sieve element radius r from **sieve plate area**. We follow
that convention exactly and evaluate `r⁴ = (a/π)²`, so no square roots are needed.
Only *included* pores contribute (the same set behind porosity), and k is
recomputed after every manual pore/plate correction.

**User inputs** (Mullendore et al. took both from longitudinal sections):

| Symbol | Meaning | Where it comes from | App default |
|--------|---------|---------------------|-------------|
| `l`  | sieve element length (µm) | longitudinal sections, per species/sample | none, must be entered |
| `lp` | sieve plate thickness (µm) | longitudinal sections, per species/sample | 0.19 |

`lp` defaults to 0.19 µm because sub-micron is what has actually been measured:
Mullendore et al. report **0.39 µm for *Phyllostachys***, taken from longitudinal
sections. The 1.0 µm used throughout Knoblauch et al. (2016) for *Ipomoea* is a
constant assumed in that paper's source data, not a measurement.

`lp` is load-bearing in three separate places, which is why it is worth measuring
rather than accepting a default:

1. **k itself.** Dropping `lp` from 1.0 to 0.2 µm raised k by a median 2.94x
   without the entrance term, but only 1.73x with it.
2. **How much the entrance term matters.** Below about `lp` = 0.5 µm the entrance
   resistance, not the channel, is what limits flow.
3. **Whether an angled-plate correction can be trusted** (§7.4), since the bore
   offset is `lp · tan θ`.

> A structural point worth knowing: **k has a ceiling of `r²/8`**. As `l` grows the
> lumen term becomes the bottleneck, so k saturates at a value set by plate area
> alone. (The Knoblauch 2016 source data carries exactly this as a column, "Lumen
> conductivity r²/8".) No choice of `l` or `lp` can push k past it, which is worth
> checking before concluding that a measurement disagrees with a published value.

**Reported values.** `None` (blank in exports) when l/lp are not supplied, which
is deliberately distinct from `0.0` — the latter is a real result meaning a plate
with no open pores.

### 7.1 Pore entrance resistance (Sampson term)

The paper's *averaged* form (equation 1) carries a pore entrance/exit term
`(8·lp + 3π·rp)` that equation 2, as printed, does not: it uses plain Poiseuille
flow `rp⁴/(8·lp)` per pore. That omission is part of why the authors found k
"significantly higher when calculated in the latter way."

The **With Sampson Entrance** figure puts the term back, so each pore
contributes `rp⁴/(8·lp + 3π·rp)`. This matches the resistance used by Knoblauch,
Knoblauch, Mullendore, Savage, Babst, Beecher, Dodgen, Jensen & Holbrook (2016),
*eLife* 5:e15341 ([10.7554/eLife.15341](https://doi.org/10.7554/eLife.15341)),
appendix equation A3:

```
R_p,i = 8·η·lp / (π·rp⁴)  +  3·η / rp³
```

**On by default in the app**, because at a sub-micron `lp` the entrance term is
the larger part of the per-pore denominator (71% at `lp` = 0.2 µm for a typical
pore), so leaving it out overstates the plate term roughly 3.5-fold. The *schema*
default stays off, so a result recorded before this setting existed still reads
back with the convention it was computed under. Which form to use is a reporting
decision, not a correctness one, which is why it is a setting rather than a fixed
choice.

**Checked against published geometry.** Running both forms over the *Ipomoea nil*
sieve tube parameters in that paper's own figure source data, against the
conductivity it reports:

| Form | Ratio to the published k |
|------|--------------------------|
| Equation 2 as printed (default) | ~1.31× (range 1.10 to 1.48) |
| With the Sampson entrance term  | ~0.84× (range 0.64 to 0.93) |

Numbers computed one way are **not comparable** with numbers computed the other,
so the setting is written into the analysis parameters, shown beside k in the
results panel, and carried into the audit sheet of every export.

### 7.2 Per-pore contribution to k

Pores are hydraulic conductances **in parallel**, so pore *p*'s share of the plate
term is its weight over the sum of all weights. Without the entrance correction
`lp` is the same for every pore on a plate and cancels, and `rp⁴ = (a/π)²`, so the
share reduces to

```
share_p = a_p² / Σ_q a_q²
```

which needs only pore areas: not `l`, not `lp`, not `k` itself. **With** the
entrance correction `lp` no longer cancels, because it is added to `3π·rp` rather
than multiplying it, so the real `lp` is used.

Because contribution goes as the square of area, a small number of pores usually
carries most of the conductance, and a segmentation error in one large pore moves
k far more than it moves porosity. Merging two pores into one is the common case:
holding total open area constant, splitting one pore into three lowers k by about
a quarter.

**Banding is by pore count, not by conductance.** Pores are ranked by share, then
the top 15% *of pores* form band 1, the next 60% band 2, and the remaining 25%
band 3 (all three cut points are settings). The conductance each band carries
therefore varies from plate to plate, and that variation is the reported result:
on eight reviewed *Cucurbita* plates the top band carried 30% to 40% of k while
the bottom quarter of pores carried under 5%.

Contributions are **relative**, so they are recomputed after every pore add,
delete or exclude, alongside porosity and k. Excluded pores are reset to blank
rather than keeping a stale figure. Exports carry `k_contribution_pct` and
`k_contribution_band` per pore, and the three band shares per plate.

The display is a view: toggling it recomputes nothing and changes no measurement.

### 7.3 Partial plate reconstruction

Optional, off by default, and available only when k is being computed. Implemented
in `core/reconstruct.py`.

Plates are routinely cut through during sectioning, or have their margin hidden
by an overhanging sidewall. Mullendore et al. hit the same problem and solved it
by hand: their Figure 3A caption records that marginal portions were "sometimes
covered by overhanging sidewalls", so the plate area `a_s` "had to be estimated to
some extent" to correct the conductivity of the visible area `a_v`. This automates
that acknowledged manual estimate.

**Boundary.** In intact architecture the plate spans the tube, inset from the wall
by roughly a constant. Rather than detect which arc is missing — fragile, and
different for a straight cut than a curved occlusion — we take a quantile of the
radial plate-to-tube gap as the inset and rebuild the plate as the tube eroded by
it. Cut arcs sit at larger gaps and simply do not influence a low quantile, so no
arc detection is needed.

**Pores.** Not synthesised. Pore size varies with radius (Figure 3C: large pores
centrally, small at the margin) and the missing region is marginal by definition,
so sampling the whole-plate distribution would place large pores where small ones
belong. And because conductance goes as the fourth power of radius, one stray
synthetic pore swings k by tens of percent. Instead we estimate the one aggregate
k needs, the summed pore conductance weight:

```
W_missing = Σ over radial bands  A_missing(band) × density(band) × mean_weight(band)
```

with density and mean weight measured per normalised-radius band in the observed
region. The weights come from the same function k uses, so the Sampson setting
flows through automatically.

**Gates.** Reconstruction is refused unless the plate really spans the tube:

| Gate | Limit | Catches |
|------|-------|---------|
| Plate area as a fraction of tube area | 0.55 refuse, 0.70 warn | A plate too small relative to its tube to be spanning it |
| Visible fraction | 0.75 | Too little left to model |

Coverage is the gate because it is the only thing that worked. Gap-based
statistics were tried first and abandoned: the gap ratio explodes when a plate
hugs its tube wall, and gap spread, perimeter contact and reconstruction
overshoot all overlap between the good and bad cases. Across 27 reviewed plates
cut 20% away at six angles, coverage separates them completely:

| | Coverage | Median area error |
|---|---|---|
| Reconstructs accurately (19 plates) | 0.73 to 0.94 | within 12% |
| Reconstructs badly (8 plates) | 0.22 to 0.68 | +16% to +75% |

Because the visible-fraction floor caps how much can be missing, the *observed*
coverage inherits the separation: at the worst occlusion allowed, an accurate case
still reads 0.54 or more and a bad one at most 0.51.

> A limitation worth stating: from a partial plate alone, "a spanning plate with a
> bite out" and "a small plate in an oblique tube" are geometrically the same
> picture. Coverage works because the visible-fraction floor bounds the ambiguity,
> not because the two can be told apart directly. Between 0.55 and 0.70 the result
> is estimated but flagged, and the overlay shows exactly what was extrapolated so
> it can be judged by eye.

**Calibration.** The thresholds were measured, not chosen. Complete reviewed
plates were cut by known fractions at six angles and the reconstruction compared
against the intact truth (`scripts/validate_reconstruction.py`, 288 cuts over 8
plates). Varying the visible-fraction floor post hoc:

| Floor | Accepted | Median abs k error | p90 | Cases >15% | Cases >25% |
|-------|---------:|-------------------:|----:|-----------:|-----------:|
| 0.60 | 102 | 3.3% | 13.1% | 6 | 4 |
| 0.65 | 88 | 2.7% | 10.4% | 4 | 2 |
| 0.70 | 68 | 2.6% | 9.2% | 2 | 1 |
| **0.75** | **55** | **2.5%** | **6.7%** | **0** | **0** |

0.75 is the first floor at which nothing in the sweep exceeded 15% error. It also
refuses plates with 25% to 30% missing that reconstructed accurately; the trade is
deliberate, because a refusal is visible and leaves the measured k intact while a
silent 30% error is not recoverable.

The inset quantile was calibrated the same way: 0.40 gave the flattest bias across
cut fractions (+3.2% to -0.4%), where 0.10 sat at +7% throughout and 0.65
collapsed to -18% as the cut contaminated it.

**Reporting.** Nothing is substituted. `conductivity_k_um2` stays the measured
value; the estimate appears as `conductivity_k_reconstructed_um2` alongside
`visible_fraction`, `reconstructed_plate_area_um2` and any refusal reason. A
quantity that could not be measured is written as null, never as a plausible
number. The results panel labels the estimate "this is an estimate, not a
measurement".

> The thresholds come from eight plates of one species, with only three
> non-spanning examples. Re-run the sweep on a new species rather than assuming
> they carry over.

**Reviewer overrides.** Geometry alone cannot tell a large cutaway from a small
plate sitting in an obliquely sectioned tube: from a partial plate the two are the
same picture, and the coverage gate refuses both. That judgement is the
reviewer's, and two tools supply it:

- **Plate is cut away or occluded** (ribbon toggle) sets `partial` on the plate.
  The spanning and coverage gates are skipped and the visible-fraction floor
  drops to 0.25. The estimate is flagged low-confidence in its notes, because
  the geometric estimator past the validated range was never checked.
- **Trace intact plate** (ribbon tool) records `intact_polygon`: the plate as
  the reviewer judges it would be without the cut or overhang, traced through
  the missing region. The geometry is then theirs, not estimated: the intact
  plate is that outline (clipped to the tube, never smaller than the visible
  plate), the visible fraction is visible ÷ intact, and only the conductance
  of the pores that could not be imaged is estimated, with the same radial
  model. Exports carry `reconstruction_source = drawn`.

The measured plate polygon is never touched by either. The intact outline is
also written to training exports as `masks/plate_intact/`, which is the label a
reconstruction model needs and that the visible-plate label cannot supply:
every plate outline reviewed so far traces the visible sieve area, so a model
trained on them learns the visible plate, not the intact one.

### 7.4 Angled plate correction

Optional, off by default, available only when k is being computed. Implemented in
`core/tilt.py`.

Larger tubes set their plates at an angle to increase surface area. Seen face-on,
an angled plate and every pore in it are foreshortened: lengths along one
direction are compressed by `cos θ`. Areas are therefore too small by `cos θ`, and
since conductance goes as the square of pore area, k is biased down. The
correction is `a_true = a_projected / cos θ` applied to the plate and each pore.
Estimating θ from one face-on image is the whole problem.

**Zeroing on a flat plate (0.3.1).** The affine fit below removes *any* uniform
compression, including one the pores were born with. Five morning-glory plates
the reviewer judged face-on (SP24 P1S1 4m 1024, 1027, 2005, 2006, 2002) fitted
0.89, 0.79, 0.79, 0.73 and 0.80 with strong common directions, i.e. 28–43° of
"tilt" on flat plates, and a survey of 6,241 micrographs then called 84 % of
plates tilted. The fitted compression is therefore divided by the flat-plate
value (`intrinsic_pore_ratio`, default 0.79 = the median of those five; a
conductivity setting because it is a property of the material) before the angle
is read: `cos θ = c_fit / c_flat`, clipped to 1. On the five references this
gives 0–5° on four (treated as square) and 23° on 2006; on six plates that are
visibly oblique it gives 22–46° instead of 43–57°. Set the ratio to 1.0 to recover the uncalibrated
estimate.

**Why the textbook estimator fails.** The standard approach says pores are circles
in the plate plane, so their projected axis ratio *is* `cos θ`. Measured on eight
reviewed plates, the median pore axis ratio was **0.49 to 0.69 on every plate**,
including ones square to the viewer. Sieve pores are intrinsically elongated.
Reading `cos θ` off the axis ratio would claim every plate is tilted 47 to 61
degrees.

**What works.** Tilt is a uniform affine compression. It does not need pores to be
round, only **randomly oriented**. Compression makes their major axes cluster
perpendicular to it, so we search for the `(c, φ)` whose removal makes the
orientation distribution most uniform. Validated by applying a known compression
to a real plate whose pores show no intrinsic alignment:

| True `c` | True axis | Fitted `c` | Fitted axis |
|---|---|---|---|
| 1.00 | n/a | 0.97 | n/a (no signal, correct) |
| 0.87 | 30° | 0.90 | 30° |
| 0.71 | 110° | 0.68 | 111° |
| 0.50 | 70° | 0.50 | 72° |
| 0.34 | 150° | 0.33 | 150° |

**Gates.** Only one is a refusal:

| Check | Limit | Behaviour |
|-------|-------|-----------|
| Orientation signal, `R` over its uniform expectation | 2.0 | **Refuse**: a plate square to the viewer has nothing to measure |
| Pore vs outline *direction* | 25°, widened as the outline approaches round | **Warn**: the pores may be intrinsically aligned |

The plate outline is the only independent check available and it is weak. Its
*magnitude* is unusable: a plate is not a circle in its own plane, so its
projected axis ratio mixes tilt with intrinsic shape, and a reviewed plate with no
pore signal at all still measured 0.64. Its *direction* is usable only when the
outline is elliptical enough to have one, so the tolerance widens as the outline
approaches circular and disappears past 0.90.

Requiring the outline to corroborate was rejecting plates that are visibly angled:
on one project it turned down every plate the microscopist identified as tilted.
So a mismatch is now reported as a warning on the result, and the drawn axes let
it be checked against the image.

**Bore occlusion makes the result a lower bound.** A pore is a channel through a
plate of thickness `lp`, not a hole in a film, and the channel runs normal to the
plate face. Viewed at an angle the near and far rims separate by `lp · tan θ`, and
what is visible is their overlap, which is *smaller* than the true aperture
projected. So the measured pore areas are already under-measured and dividing by
`cos θ` does not fully recover them. Past an offset of 0.25 pore diameters the
result is flagged `tilt_k_is_lower_bound` and the correction is still applied,
because a partly corrected value beats none.

Severity scales linearly with `lp`, which is entered per project and varies by
species:

| `lp` | Offset at θ=50° | As a fraction of a 1.1 µm pore |
|---|---|---|
| 1.0 µm | 1.19 µm | 1.08 |
| 0.5 µm | 0.60 µm | 0.54 |
| 0.15 µm | 0.18 µm | 0.16 |

`lp` therefore sets both k itself and how far the tilt result can be trusted, which
makes it worth measuring from longitudinal sections rather than assuming.

**Compound plates** are treated as one surface with one angle. A plate divided by
wall bars still sits in one tube and gets one conductivity. The bars carry no flow
but are part of the plate, so they stay in the plate area; excluding them would
inflate porosity and k. The segmented outline already encloses them (measured: the
plate polygon is 7% to 28% larger than the convex hull of the pore field).

**Reporting.** Measured areas are never mutated. `conductivity_k_um2` stays the
measured value; `conductivity_k_tilt_corrected_um2`, `tilt_theta_deg` and
`tilt_k_is_lower_bound` sit alongside it.

### 7.5 Seeing the estimates

Every estimate has an optional overlay, each toggled separately and each purely a
view: turning one on recomputes nothing and changes no measurement.

| Layer | Shows | Available when |
|-------|-------|----------------|
| Pore contribution to k | Each pore filled by its band (§7.2) | k is computed |
| Estimated intact plate | The reconstructed outline dashed, the missing region shaded, and the percentage actually measured (§7.3) | Reconstruction is on |
| Plate inclination | The hinge the plate is tipped about (solid), the direction it is foreshortened along (dashed, shorter by `cos θ`), the angle, and the face-on outline (§7.4) | Tilt correction is on |

Every layer can be switched on and off per image *after* an analysis, not only
before one. Toggling recomputes the derived quantities on the open image without
re-running detection, so a project can be reviewed image by image with the
features applied where they are wanted. Opening a saved result loads the settings
it was computed with, so the panel always describes what is on screen.

The contribution band colours are choosable and act as the legend: the swatch in
the panel is the colour drawn on the image, captioned with the band it marks. They
live in the user preferences file, never in an analysis record, so a colour choice
cannot be mistaken for a parameter that affected a measurement.

**Estimated geometry is drawn in magenta everywhere**, deliberately distinct from
the three measured-outline colours (amber tube, blue plate, green pore) and from
the contribution ramp, so an estimate can never be mistaken for a measurement at a
glance. Estimated outlines are dashed; measured ones are solid.

The face-on outline is skipped when it would run outside the image, which is
common past about 45 degrees. A clipped outline crossing every edge is noise, and
the axes and the angle already carry the information.

All layers render in exported annotated images as well as on screen, so a figure
matches what was reviewed.

### 7.6 Adjusting a region re-runs what it contains

The containment hierarchy is pore ⊂ plate ⊂ tube, so redrawing an outer boundary
invalidates the measurements nested inside it:

| Adjusted | Re-run |
|----------|--------|
| Sieve tube | plate, then pores |
| Sieve plate | pores |

Re-detection uses the same strategy as the analysis, so adjusting a region while
the model strategy is selected keeps using the model. Filtering the existing pores
by containment is not enough: it leaves the pores inside unchanged and can never
find pores in a region the previous boundary excluded.

## 7.6a Rejoining over-split pores

Every detector separates touching pores with a watershed, and a watershed will
also cut one pore in two when its seed picker places two maxima in it. On a
reviewed PTRC plate the pairs a reviewer flagged as one pore (45/52, 53/58,
79/84, 99/105, 111/115) share a signature: the union of the two fragments is
still convex (solidity 0.97 to 0.99) and there is no waist between them (the
narrowest width along the line joining their centroids is 85 to 91% of the
pore's own diameter). Genuinely separate pores that touch on the same plate
pinch to a waist of 24 to 39% and their union has solidity 0.78 to 0.88.

`merge_oversplit_labels` therefore rejoins adjacent labels whose union has
solidity ≥ 0.95 **and** a neck ≥ 75% of the smaller fragment's diameter,
iterating until nothing more qualifies. It runs inside `filter_pores`, so the
classical, v1 and v2 paths all pass through it; `PoreParams.merge_oversplit`
switches it off.

**Validated, not tuned on that plate.** Scored on the same detections against
4,019 reviewed pores across PTRC and Test Folder A (a GT pore holding two or
more detection centroids is an over-split; a detection holding two or more GT
centroids is a false merge):

| Classical | GT pores over-split | extra detections | false merges | matched 1:1 |
|-----------|--------------------:|-----------------:|-------------:|------------:|
| before    | 125 | 158 | 135 | 1538 |
| after     | 81  | 105 | 139 | 1590 |

For the learned detectors the geometry test alone is **not** enough: their
blobs fuse across thin walls, so two real neighbours look exactly like one
split pore (on v1 it rejoined 17 over-splits and created 31 false merges). The
raw image's brightness along the cut does not separate the cases either
(measured; the distributions overlap). What does is the model's own pore
probability along the cut: a real wall dips it, a spurious cut through one pore
does not. Calibrated against the reviewed pores, the model's probability along the cut
does not separate the cases either: for v2.1 the median is 0.95 on both a
spurious cut and a real wall. So `MERGE_MIN_BOUNDARY_EVIDENCE` (0.5) is only a
sanity floor, and the decision is per model: the rule runs for multi-channel
models, where it is strongly favourable, and is skipped for pore-only models.

| v2.1 | GT pores over-split | extra detections | false merges | matched 1:1 |
|------|--------------------:|-----------------:|-------------:|------------:|
| before | 655 | 851 | 213 | 2666 |
| after  | 420 | 594 | 243 | 2871 |

| v1 (rule skipped) | 31 | 32 | 134 | 3540 |
|---|---:|---:|---:|---:|

## 7.7 Finding the sieve tube

Measured on the 24 reviewed PTRC plates (tube IoU against the reviewed
outline), no single source was reliable:

| Source | Median IoU | Plates < 0.5 | Median area ÷ true |
|--------|-----------:|-------------:|-------------------:|
| Classical (`find_tube_cell`) | 0.465 | 12 | 0.55 |
| Learned tube, raw (v2.1) | 0.354 | — | 0.84 |
| Learned tube, convex hull | 0.622 | 5 | 0.84 |
| **Wall cell if it holds the learned plate, else learned hull** | **0.706** | **3** | 0.86 |

Classical is bimodal. Its first route, a closed bright-wall cell around the pore
field, is right whenever it fires (0.81 to 1.00) but fires on a quarter of
images; otherwise it scales the pore field's hull up 25%, which under-sizes the
tube by half. The learned tube has the extent but not the shape: its raw mask
leaks and frays, and a morphological opening was tried and rejected because it
destroys thin masks. Sieve tubes image as convex outlines, so the convex hull is
the right regulariser for it.

`ModelStrategy.choose_tube` therefore takes a closed wall cell when one is found
*and it contains at least 80% of the learned plate* (anchoring the search on the
learned plate, rather than the classical pore cluster, is what fixes the plates
where classical grabbed a neighbouring cell: `Overhead_8` goes from 0.00 to
1.00); otherwise the convex hull of the learned tube and plate together;
otherwise whatever the classical path returns. Requiring the wall cell to also
match the hull's size was tried and rejected: it discards exactly the correct
cells that differ most from the learned extent.

**Desmond_unet_v2 borrows the regions.** Desmond_unet_v1 is the better pore
detector but is pore-only, and the classical tube it fell back on is the
under-sized one above. Desmond_unet_v2 is that pore detector with the bundled
multi-region model (v2.1) run as a companion for its plate and tube channels
(`region_model_for`, from the model card's profile; see `docs/ML.md`), so
v1's pores come with the tube choice above. Each model is run at its own
training scale. v1 itself keeps the classical tube, as in 0.2.0.

**The plate is the hull of the pores, not the learned channel.** v2.1's plate
channel follows the wrong outline in the same way its raw tube did, so it is
used only to anchor the wall-cell test. The plate reported is the convex hull
of the detected pores clipped to the tube: the construction the Adjust Tube
route (§7.6) has always used and the one the reviewed plates match (IoU 0.95
on `1m_1007` against the reviewed plate, 0.48 for v1's classical route). The
hierarchy is enforced in the pipeline for every detector: the plate is clipped
to the tube, and a pore whose centre falls outside the plate is excluded with
the reason `outside plate`.

One known failure the rule cannot repair: on `1m_1001` v2.1 misfires entirely
(its plate and tube land on the wrong cell), and every learned variant scores 0
where classical scored 0.51.

## 8. Reproducibility

Each result stores the full `AnalysisParams`, the `Calibration` (incl. source and
uncertainty), the app version, the image SHA-1, and UTC timestamp. Re-running with
the same image + params reproduces the numbers (verified by
`tests/test_pipeline.py::test_reproducible`). Manual edits are recorded with a
`source` of `manual`/`corrected` so provenance is never lost and corrections can
be exported as model training data.
```
