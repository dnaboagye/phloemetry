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

## 7.6b Separating touching pores on the model route (waist rule)

The pore network returns a probability map that is close to binary: inside a
pore it is flat near 1. Through 0.3.3 the model route seeded one marker per
maximum of the smoothed map, at least one "typical radius" apart, and ran a
watershed on the map. Two things made that cut single pores:

- The typical radius was the 75th percentile of the distance map over the pore
  mask. Measured against the reviewed pores it is 0.47 of the median pore
  radius (5th to 95th percentile over images: 0.40 to 0.55).
- A flat map has no single summit, so any pore with room for two seeds that
  far apart got two, and the watershed drew a straight cut between them.

Of the 1,110 cuts that rule made on 147 reviewed images, 591 ran through one
reviewed pore. The pores affected were the large and the elongated ones: 10.4 %
of pores with an aspect ratio above 3 were cut, against about 2 % of
near-round pores, and the rate rose with plate age (0.7 % on the SP24SP 1 m
plates, 3.9 % at 2 m, 6.8 % at 3 m). The 0.3.0 check in 7.6a did not show it
because it used PTRC and Test Folder A, which are mostly small round pores.

`split_at_waists` uses the shape of the mask instead. Two pores whose masks
have fused meet at a waist. One pore does not, whether it is round, long or
irregular. The rule:

1. Fill holes in the mask of up to 8 % of a typical pore's area
   (`PINHOLE_MAX_PORE_FRACTION`). Bright specks punch pinholes in a pore, and a
   pinhole lowers the distance map around it.
2. Take the distance map of the mask, smooth it lightly (sigma 0.15 of the
   typical radius, at least 0.7 px), and take its logarithm.
3. Seed one marker per summit that stands at least `log(1 / waist_ratio)`
   above the saddle to its neighbour. With `waist_ratio = 0.5`, two parts of a
   blob are separate pores only if the blob narrows between them to less than
   half the width of the narrower part. The logarithm makes this a ratio, so
   it does not depend on pore size.
4. Watershed on the negated log distance map, inside the mask.

A blob narrower than 2 px after smoothing (`MIN_INSCRIBED_RADIUS_PX`) gets no
label. The seed rule dropped such slivers too, by never seeding them.

Scored on the reviewed pores inside the reviewed tube, from the same network
output. A reviewed pore is split when two or more detections lie mostly inside
it, each covering at least 10 % of it. A detection is a false merge when it
holds more than half of each of two reviewed pores. Reviewed pores that touch
another reviewed pore are left out (see the note below).

| 76 hand-reviewed images, 9,532 pores | pores split | false merges | missed | detections with no reviewed pore | images off by > 10 % in count |
|---|---:|---:|---:|---:|---:|
| seed rule | 509 (5.3 %) | 8 | 447 | 402 | 22 |
| waist rule | 105 (1.1 %) | 11 | 418 | 429 | 9 |

On the 30 images of the locked test list (`training_runs/v3_1/dataset/splits.json`),
which were not used to choose the rule or its ratio: 119 split pores became 29,
and false merges went from 29 to 30. The median per-image error in the mean
pore area on the hand-reviewed images went from 9.3 % low to 6.0 % low. What
remains is not splitting; it is small spurious detections and where the 0.5
contour sits relative to a drawn outline.

Alternatives measured on the same images: the 7.6a rejoin rule after the seed
rule (402 split, 8 merged), no splitting at all (73 split, 54 merged), and
seeds that need a dip in the probability (160 split at a dip of 0.10, 114 at
0.20, with 12 and 21 merged). The 73 that remain without any splitting are
pores whose mask is in two pieces, for example where debris crosses the pore;
no seeding rule joins those.

The rule is chosen per model by the profile key `pore_split`. Desmond_unet_v2
and v3 use `"waist"`. Desmond_unet_v1 keeps `"seeds"` so that it still behaves
as in 0.2.0. `PoreParams.split_rule` overrides the profile, and
`PoreParams.waist_ratio` sets the ratio.

**What the waist rule leaves, and what was tried.** After it, about 1.1 % of
reviewed pores are still found in two or more pieces, 0.1 % are merged with a
neighbour, and about 4 % of detections have no reviewed pore. Three things were
measured against these on the same images and not adopted:

- *Joining two pieces by rule.* For 109 pairs of pieces of one reviewed pore
  and 4,401 pairs of neighbouring pores, the gap width, the probability in the
  gap, the gap's brightness, the size of the union and its convexity were
  recorded. The most useful single measure is the gap relative to the image's
  own wall width (median 0.46 for one pore, 1.00 for two). The best rules still
  joined two or three pairs of real neighbours for every six to eight pieces
  joined on the locked test images, and most of what they joined were waist
  cuts, not separate blobs. Many of these pores are in pieces because the
  network marks only the dark part of a shaded or debris-filled pore, which no
  joining rule restores.
- *Dropping detections by confidence or size.* The detections with no reviewed
  pore are small (median 0.19 of the image's median pore area) and less
  confident (median probability 0.76 against 0.95), but so are many reviewed
  small pores. Dropping blobs whose highest probability is under 0.9 removes
  151 of the 429 and also 352 detections that match a reviewed pore. Some of
  the 429 are pores the reviewer did not outline.
- *A pilot pore network with two outputs*, the whole pore and its core (the
  inner part of each reviewed outline), one pore per core. Trained for 3,000
  steps on 92 hand-reviewed images. On 15 locked test images of the same kind
  (1,886 pores), against the waist rule: pores in pieces 23 to 15, false merges
  7 to 4, missed 83 to 46, detections with no reviewed pore 68 to 126. On 15
  locked test images from the v2.1 dataset (1,600 pores): false merges 23 to
  37, missed 26 to 52, detections with no reviewed pore 81 to 159. Stricter
  decoding traded missed pores for stray ones about one for one.

These three errors come from the pore map, not from how it is divided, so the
way to reduce them further is a retrained pore network: whole-pore and core
targets as in the pilot, trained to convergence on every reviewed set, with the
labels that carry cuts repaired first.

**A note on the reviewed labels.** In the 71 images of the v2.1 dataset (PTRC,
Test Folder A, Trial 1, 1 m), 613 pairs of reviewed pores touch with no wall
between them, which a drawn outline does not produce and a watershed does. One
image is stored with 228 pores where the plate has about 128. Those labels
carry cuts from the detector they were reviewed from, so a detector that
makes the same cuts scores well against them. Counts against that set should
use only the reviewed pores that touch no other.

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

### 7.7a The tube from a whole-frame region model (Desmond_unet_v3)

The rule above was built around a region network that could not see the tube
whole. Measured on 147 reviewed images, v2's tube had a mean IoU of 0.765 and
was under-sized on material like its training set (median area 0.82 of the
reviewed tube on 66 hand-drawn tubes it had not seen) and over-sized where two
plates were in view (2.3 times the reviewed area on the Pair Test images).

Desmond_unet_v3 takes the tube from Desmond_unet_v3.1, a plate and tube network
run on the whole frame at 0.12 µm/px (`docs/ML.md`). Its tube mask is taken as
it is, one connected part per tube with holes filled; no wall-cell test and no
convex hull are applied. The main tube is chosen in three steps
(`ModelStrategy.find_tubes`):

1. Parts of the tube mask are tubes (`learned_tube_instances`). A part that
   covers two plates is two tubes whose shared wall the network painted over. A
   plate here is a connected part of the plate channel of at least 15 µm² with
   at least five detected pores. The part is divided between the plates by a
   marker watershed on the smoothed image (`segmentation.split_region`), which
   puts the cut on the brightest line between them.
2. The tube whose plate-channel area is largest, weighted toward the image
   centre, is the main tube (`_central_plate_tube`). If the top pore field lies
   in a different place and the convex hull of that field scores higher by the
   same measure, the pore field decides instead.
3. When the pore field decides, the tube is the part of the mask that holds at
   least half of it. If no part does, the mask is on another cell and the tube
   is built from the pore field by the classical route.

4. The chosen mask is not passed on as drawn. `segmentation.regular_tube`
   removes parts thinner than 3 µm with a morphological opening (radius 1.5 µm),
   which are spurs where the mask leaked through a gap in the wall, and returns
   the convex hull of the largest part that remains. If the opening would
   erase the mask, the hull of the whole mask is used.

The plate is unchanged: the convex hull of the pores clipped to the tube.

Why a convex hull. A sieve tube images as a round, oval or polygonal cell. Of
the 147 reviewed tube outlines, 139 fill at least 97 % of their own convex hull
and the median is 99.5 %. The raw masks of the region model are ragged by
comparison (median 98.2 %, lowest 69 %), with inlets where the network lost
confidence. After step 4 every v3 tube on the reviewed set fills at least 98.9 %
of its hull. The hull was compared with closing and opening alone and with a
low-pass of the contour (8 and 12 Fourier harmonics); those left visible
concavities and scored lower. Against the raw mask the hull raised IoU by more
than 0.01 on 51 of 147 images and lowered it by more than 0.01 on 19, the
largest loss being 0.03. The cost is that a tube which really is concave (8 of
the 147 reviewed tubes fill less than 97 % of their hull, for example
`CD 5mins_010`) is filled in and has to be redrawn. Section 7.7 rejected the
hull for v2 because it joined two tubes; here the mask is divided per tube
first (step 1), so the hull is taken of one tube at a time.

Steps 1, 2 and 4 were added on 30 November 2026. Steps 1 and 2 changed seven
tubes over the 147 reviewed images and made none worse (mean IoU 0.878 to
0.895, images below 0.5 from 5 to 2); six of the seven are images the region
model was trained on and one is a validation image. Step 4 brought the mean to
0.900. The table below is the 30 test images with all four steps. The settings
of step 4 were chosen with those images in view, so its share of the test gain
(0.844 to 0.850 mean) is slightly optimistic.

On 30 images held out of training and model selection, through the full
pipeline:

| | Tube IoU mean | median | 0.9 or above | Tube area within 10 % | Median boundary error |
|---|---:|---:|---:|---:|---:|
| v2 | 0.776 | 0.816 | 5 | 23 % | 1.02 µm |
| v3 as first built (steps 3 only) | 0.844 | 0.900 | 15 | 63 % | 0.60 µm |
| v3 now | 0.850 | 0.911 | 19 | 70 % | 0.52 µm |

The paired difference between v3 now and v2 is +0.075 (95 % bootstrap interval
+0.017 to +0.132); v3 is better on 23 images and worse on 6. Plate area and
pore count are essentially unchanged (plate within 10 % of the reviewed plate
on 73 % of images with v2 and 70 % with v3; pore count 1.01 times the reviewed
count). Three test images stay below 0.7 with v3: a frame with two adjacent
tubes where the other tube is taken (`2m_2004`), a frame where two adjacent
tubes are merged (`S-G C_068`), and a low-contrast callose image the region
model misses (`CD 5mins_013`, where the classical fallback gives 0.24).

### 7.7b Several sieve tubes in one image

One tube per image is the default (`SegmentationParams.single_tube = True`). With
it off, in model mode, `find_tubes` returns the main tube followed by every
further tube that passes all of these (`_further_tubes`):

- It has a pore field of its own: at least five pores and 0.5 µm² of pore area,
  with less than half of the field inside a tube already listed.
- It has an outline from a second line of evidence. The region model's tube
  around the field is taken first. Without one, a closed bright-wall cell around
  the field is taken (`find_tube_cell_ex` route `wall_cell`), and only if the
  field has at least 5 µm² of pore area. The other classical route, the field's
  hull scaled up, is a guess and is never used for a further tube.
- A learned outline is made smooth as in 7.7a step 4. Where it overlaps a tube
  already listed, the earlier tube keeps the shared strip.
- The part of the outline outside the tubes already listed is at least the
  minimum tube area, holds at least half of the field and does not touch the
  image border. A tube cut by the frame has no measurable area.
- Pore detection inside it finds at least five pores.

Each tube then gets its plate and pores exactly as a single tube does, and the
pipeline records `plate.tube_id` and `pore.plate_id`. Conductivity, the
intact-plate estimate and the tilt correction are computed per plate and are
never added across tubes (`core/tubes.py::tube_views` splits a result by tube
for the Results panel and the exports).

On the 147 reviewed images, every-tube detection added a second tube to 8
images. Each reviewed image has one outlined tube, so the extra tubes cannot be
scored against labels; by eye, 7 are sieve tubes with a plate and 1 is
uncertain (`F23SP-P1S1-1m_Overhead_7`), and 2 of the 7 are outlined only in part
(`S-G P_053`, `1m_1003`). The labelled tube of `2m_2004`, which
one-tube mode misses, is reported as tube 2 with IoU 0.76. The 5 µm² threshold
was set on these same images: wall cells that were not sieve tubes had 3.0 µm²
of pore area or less, and those that clearly were had 6.8 µm² or more.

Two things this does not do. It does not separate two adjacent tubes that the
region model covers with one tube region and one plate region (`S-G C_068`). A
test on the reviewed set showed that image brightness cannot decide this: of
165 borders between two pore fields of the same plate, 159 lay at least half on
"wall" (bright, at least 0.5 µm thick), the same as all 7 borders between two
cells. And it
does not report tubes cut by the image border, which are common in the 2m
series.

## 8. Reproducibility

Each result stores the full `AnalysisParams`, the `Calibration` (incl. source and
uncertainty), the app version, the image SHA-1, and UTC timestamp. Re-running with
the same image + params reproduces the numbers (verified by
`tests/test_pipeline.py::test_reproducible`). Manual edits are recorded with a
`source` of `manual`/`corrected` so provenance is never lost and corrections can
be exported as model training data.
```
