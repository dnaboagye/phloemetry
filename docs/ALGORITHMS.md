# Algorithms & measurement methodology

This document specifies exactly how Phloemetry turns pixels into numbers, so the
measurements are scientifically defensible and reproducible. Every reported value
traces back to the operations below plus the recorded parameter set.

Three trained models are built in: Builder V1, Arya 1 and Builder V2. What each
one learns and how it was tested is in [`ML.md`](ML.md); this document says what
is done with a model's output.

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

- a **black-tophat** response above 0.6 of its Otsu threshold, with a structuring
  element sized to the largest allowed pore (dark relative to a pore-sized
  neighbourhood);
- an **adaptive Gaussian threshold** with a window about one pore wide, so the
  bright mesh between pores stays above the local mean and keeps them apart.

Candidates are then instance-split (§4) and **shape-filtered**: dropped if too
small (`min_area_um2`), too large, or not compact (`min_solidity`, 0.5 by
default).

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
> features can be over-detected. The trained models (`ML.md`) address
> this gap, and manual correction closes what is left of it.

## 4. Pore instance extraction

From the dark-blob mask for a region:
1. **Close broken rims** with an elliptical element of radius `close_um`.
2. **Drop specks** below `min_area_um2` (noise floor) before splitting.
3. **Split touching pores** (if `watershed`): Euclidean distance transform →
   local-maxima seeds (min separation ≈ radius of the smallest allowed pore) →
   watershed on the inverted distance, constrained to the mask.

The output is an integer **label image**; re-filtering does not require
re-segmentation.

### 4.1 Pore-area limits set from the image

A pore is counted when its area lies between `min_area_um2` and `max_area_um2`.
Fixed values of 0.02 and 12 µm² fail on large-pored material: in 15 reviewed
tree micrographs 107 of 624 reviewed pores are larger than 12 µm², and in a
public micrograph with a 30 µm scale bar 36 of 43 are. With `PoreParams.auto_area`
the two limits are set for each image, and for each tube in it, from the pores found there
(`pores.auto_area_bounds`):

- The **typical pore** is the area-weighted median of the candidate pores: the
  area at which half of the summed pore area is reached. Stray specks are many
  and small, so they do not move it. Candidates of fewer than 4 pixels are left
  out.
- `min_area_um2` = 0.02 × typical and `max_area_um2` = 12 × typical. These are
  the fixed defaults restated for a typical pore of 1 µm².
- The upper limit is capped at 15 % of the region searched (a "pore" that large
  is the lumen) and is never below the typical pore.

The fixed limits reject 31 % of the pore area of the tree images and 83 % of that
of the public images.

On the model route the candidates are all the pores the network marks inside
the tube, so one pass is enough. The classical detector is different: its
structuring element is sized by `max_area_um2`, and it cannot see a pore larger
than that. There the tube is first searched with the detector 16 times larger,
the pores seen say how large it has to be (12 × typical), and the detection is
run at that size (`pores.auto_detector_params`). The detector is made larger
only when that size is more than 1.5 times the given limit and never smaller;
its size is then the upper limit. Inside the reviewed tube this raised the
reviewed pores found by the classical detector from 55 % to 75 % on the 15 tree
images and from 73 % to 92 % on the 2 public images.

The limits that were used are written into the result's parameters
(`result.params.pores`, with `auto_area` still true), so the exports state
them; with several tubes the record holds the smallest lower and the largest
upper limit. In the app the option is on until a limit is typed: typing one
switches it off and that limit is used as typed. `AnalysisParams()` built in
code keeps the fixed limits, and so does a stored record without the option.

### 4.2 Large pores from a second pore network (Builder V2)

The pore network of Builder V1, which Arya 1 shares, has three poolings and
sees a window of 92 px. A pore wider than about a third of that window is
marked only at its darkest part or in pieces. That is the case in the tree
micrographs of Section 4.1, where reviewed pores are up to 62 px across and the
cell behind the plate shows through them: on four of the 15 tree images the
pores Arya 1 reports cover 15 to 35 % of the reviewed pore area.

Builder V2 runs a second pore network on the same image
(`ModelStrategy.with_large_pores`, profile key `large_pores`). It has four
poolings and was trained with the tree pores at magnifications between 0.5 and
1.6 (`docs/ML.md`). Its map is thresholded at 0.5 and divided into connected
parts. A part whose area is at least that of a circle 30 px across
(`min_diameter_px`) is laid over the first network's map by taking the higher
of the two probabilities; every smaller part is ignored. The limit is in pixels
of the image as the networks are given it, because the first network's
shortcoming is one of pixels, not of micrometres. Pore extraction (Section
7.6b) then runs on the combined map as before.

Only the large parts are taken because the second network is the poorer one on
plates with small pores. On the tree images the 30 px rule raises the reviewed
pores matched one to one from 54 to 66 of 68 on the 2 validation images and from
253 to 299 of 365 on the 8 training images, and the marked pore area from 51 % to
95 % and from 38 % to 91 % of the reviewed area. On the 5 held-out tree images,
scored after the limit was fixed, it is 165 to 169 of 191 and 84 % to 93 %. A
limit of 45 px gave 64 of 68 and 288 of 365 on the tree validation and training
images.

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
micrograph cannot provide. Every k is reported **twice**: with the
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

1. **k itself.** A thinner plate has a higher k, and less so with the entrance term.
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

Every k is reported with and without this term (§7). The figure with it is the
primary one, because at a sub-micron `lp` the entrance term is the larger part of
the per-pore denominator (71% at `lp` = 0.2 µm for a typical pore), so leaving it
out overstates the plate term roughly 3.5-fold.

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
entrance correction `lp` does not cancel, because it is added to `3π·rp` rather
than multiplying it, so the real `lp` is used.

Because contribution goes as the square of area, a small number of pores usually
carries most of the conductance, and a segmentation error in one large pore moves
k far more than it moves porosity. Merging two pores into one is the common case:
holding total open area constant, splitting one pore into three lowers k by about
a quarter.

**Banding is by pore count, not by conductance.** Pores are ranked by share, then
the top 15% *of pores* form band 1, the next 60% band 2, and the remaining 25%
band 3 (all three cut points are settings). The conductance each band carries
therefore varies from plate to plate, and that variation is the reported result.

Contributions are **relative**, so they are recomputed after every pore add,
delete or exclude, alongside porosity and k. Excluded pores are reset to blank
rather than keeping a stale figure. Exports carry `k_contribution_pct` and
`k_contribution_band` per pore, and the three band shares per plate.

The display is a view: toggling it recomputes nothing and changes no measurement.

### 7.3 Partial plate reconstruction

Optional, off by default. Implemented in `core/reconstruct.py`. The geometry
(intact area, visible fraction, missing pores and their area) needs no
conductivity input; the k of the intact plate is reported when sieve element
length and plate thickness are given. What the results report once the estimate
is accepted is in §7.4a.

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

A band of the missing part in which no pore was observed is handled in one of
two ways (`reconstruct._missing_totals`). Where the observed part of the band
is large enough that at least 3 pores would be expected in it at the plate-wide
density, the band is taken as pore-free and adds nothing; with 3 expected,
seeing none by chance has a probability of about 5 %. Where the band was hardly
seen at all, as under a cover drawn over the middle of the plate (§7.8), it
takes the plate-wide density, mean weight and mean pore area.

**Gates.** Reconstruction is refused unless the plate really spans the tube:

| Gate | Limit | Catches |
|------|-------|---------|
| Plate area as a fraction of tube area | 0.55 refuse, 0.70 warn | A plate too small relative to its tube to be spanning it |
| Visible fraction | 0.75 | Too little left to model |

Coverage is the gate because it is the only thing that worked. Gap-based
statistics were tried first and abandoned: the gap ratio explodes when a plate
hugs its tube wall, and gap spread, perimeter contact and reconstruction
overshoot do not separate plates that span their tube from plates that do not.

> A limitation worth stating: from a partial plate alone, "a spanning plate with a
> bite out" and "a small plate in an oblique tube" are geometrically the same
> picture. Coverage works because the visible-fraction floor bounds the ambiguity,
> not because the two can be told apart directly. Between 0.55 and 0.70 the result
> is estimated but flagged, and the overlay shows exactly what was extrapolated so
> it can be judged by eye.

**Checking the thresholds.** `scripts/validate_reconstruction.py` takes complete
reviewed plates of a project, cuts known fractions away at several angles,
reconstructs them and compares the estimate with the intact plate. The inset
quantile is 0.40. Run the script on your own material before relying on the
estimate.

**Reporting.** Nothing is substituted. `conductivity_k_um2` stays the measured
value; the estimate appears as `conductivity_k_reconstructed_um2` alongside
`visible_fraction`, `reconstructed_plate_area_um2` and any refusal reason. A
quantity that could not be measured is written as null, never as a plausible
number. The results panel labels the estimate "this is an estimate, not a
measurement".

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
a reviewed plate outline traces the visible sieve area, so a model trained on it
learns the visible plate, not the intact one.

**A cut end found by the app.** Where a cut end was found on the plate outline
(§7.9, `plate.cut_edges`) and takes up at least 8 % of it, the estimate is told
that the plate is cut and where (`reconstruct_plate(cut_edges=...)`). Open
lumen against the edge of a plate is what a cut looks like; a small whole
plate in an obliquely cut tube does not have it. So the coverage gate is
skipped and the visible-fraction floor drops to 0.25, as with the reviewer's
mark. Two parts of the geometry also change. The inset to the wall is measured
only where the outline is not cut, as the distance from each such outline
point to the tube outline, at the 0.6 quantile. And the radial pore model is
centred on the estimated intact plate, not on the remnant. The estimate is
refused when less than 15 % of the outline is left to measure the inset on.

On a real plate part of a cut end can go unmarked; its points then read as far from
the wall and push a high quantile up, so 0.6 is used. A cut end found on a plate
that spans its tube changes little: its gates pass anyway, and only the inset is
measured differently. The accuracy of the estimate on plates that were really cut
is not known, because such plates have no intact outline to compare with.

### 7.4 Angled plate correction

Optional, off by default. Implemented in `core/tilt.py`. The angle and the
corrected areas need no conductivity input; the corrected k is reported when
sieve element length and plate thickness are given, and the bore-occlusion
check below is made only then, because it needs the plate thickness. What the
results report once a tilt is found is in §7.4a.

Larger tubes set their plates at an angle to increase surface area. Seen face-on,
an angled plate and every pore in it are foreshortened: lengths along one
direction are compressed by `cos θ`. Areas are therefore too small by `cos θ`, and
since conductance goes as the square of pore area, k is biased down. The
correction is `a_true = a_projected / cos θ` applied to the plate and each pore.
Estimating θ from one face-on image is the whole problem.

**Zeroing on a flat plate.** The affine fit below removes *any* uniform
compression, including one the pores were born with, so a flat plate can read as
tilted. The fitted compression is therefore divided by the flat-plate value
(`intrinsic_pore_ratio`, default 0.79, set on one species; a conductivity setting
because it is a property of the material) before the angle is read:
`cos θ = c_fit / c_flat`, clipped to 1. Set the ratio to 1.0 to recover the uncalibrated estimate. For your
own material, run the estimator with 1.0 on a few plates that face the viewer and
take the median.

**Why the textbook estimator fails.** The standard approach says pores are circles
in the plate plane, so their projected axis ratio *is* `cos θ`. Sieve pores are
often elongated on plates that are square to the viewer, and reading `cos θ` off
the axis ratio would then claim a tilt that is not there.

**What works.** Tilt is a uniform affine compression. It does not need pores to be
round, only **randomly oriented**. Compression makes their major axes cluster
perpendicular to it, so we search for the `(c, φ)` whose removal makes the
orientation distribution most uniform.

**Gates.** Only one is a refusal:

| Check | Limit | Behaviour |
|-------|-------|-----------|
| Orientation signal, `R` over its uniform expectation | 2.0 | **Refuse**: a plate square to the viewer has nothing to measure |
| Pore vs outline *direction* | 25°, widened as the outline approaches round | **Warn**: the pores may be intrinsically aligned |

The plate outline is the only independent check available and it is weak. Its
*magnitude* is unusable: a plate is not a circle in its own plane, so its
projected axis ratio mixes tilt with intrinsic shape. Its *direction* is usable only when the
outline is elliptical enough to have one, so the tolerance widens as the outline
approaches circular and disappears past 0.90.

A mismatch is reported as a warning on the result, and the drawn axes let it be
checked against the image. It is not a refusal, because that turned down plates
that are visibly angled.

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
inflate porosity and k. The segmented outline already encloses them.

**Reporting.** Measured areas are never mutated. `conductivity_k_um2` stays the
measured value; `conductivity_k_tilt_corrected_um2`, `tilt_theta_deg` and
`tilt_k_is_lower_bound` sit alongside it.

### 7.4a What the results report when a correction is applied

Implemented in `core/corrected.py`, the one place that turns the stored
measurements and the two correction records into reported figures. The Results
panel and every export read them there.

A result always stores the plate as measured: the visible plate, the visible
pores, their areas as projected. A correction that is switched on and accepted
for a plate (`reconstruction.ok`, `tilt.ok`) is applied to what is reported:

| Figure | Cut-through | Angle |
| --- | --- | --- |
| Plate area | the intact estimate | × 1 / cos θ |
| Pore count | + estimated missing pores | unchanged |
| Total pore area | + their estimated area | × 1 / cos θ |
| Porosity | total pore area / plate area | unchanged |
| One pore's area | unchanged | × 1 / cos θ |
| A radius | unchanged | × √(1 / cos θ) |
| k | k of the intact plate | k of the un-foreshortened plate |

A third record works like the cut-through estimate: `plate.cover_estimate`, the
whole plate when a part covered by other material is included with estimated
pores (§7.8). It appears as "covered part" among the corrections. It applies
only where the cut-through estimate does not, because the intact plate of that
estimate already holds the covered part as plate that was not seen.

With both on, the factor applies to the intact estimate. The estimated missing
pore area is, per normalised-radius band, missing area × pore density × mean
pore area seen in that band: the model of §7.3 with pore area in place of the
conductance weight. Minimum, maximum, median, mean and SD of pore area and the
mean pore radius describe the pores that were seen (scaled by the angle
factor); the pores estimated in a missing part are a count and an area, not
individual pores, so they have no row in a per-pore table.

Porosity does not respond to the angle correction, and should not: both of its
areas are foreshortened by the same factor. It responds to the cut-through
estimate only as far as pore density and size differ between the missing part
and the visible part.

A correction can be on and not apply to a plate: the estimate was refused, the
plate is whole, or it is square to the viewer. The measured figures are then
reported unchanged and the Results panel gives the reason. The cut-through
estimate is accepted for any plate that passes its checks, not only for plates
the reviewer marked as cut.

The summaries (user-facing workbook, CSV and PDF, the `summary` sheet, the
batch table) hold the reported figures, a `Plate Corrections Applied` column and
`Measured ...` columns with the figures before any correction. The per-object
tables (`pores`, `plates`, `tubes`) and the JSON hold the measurements, with the
corrected figures in `..._corrected` columns.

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

**The reviewer's pore edits outlive the redraw** (`core/edits.py`). The detector
knows nothing of what was done to the pores before, so the edits are put back
on top of the fresh detection:

- a pore the reviewer added (`source` `manual`) or switched on or off (`source`
  `corrected`) is kept as it is, and a freshly detected pore that coincides
  with it is dropped;
- a freshly detected pore that coincides with a pore the reviewer deleted is
  dropped. The outlines of deleted pores are kept on the result
  (`removed_pores`). Only detected pores are remembered: deleting a pore of
  one's own takes an addition back. Adding a pore where one was deleted takes
  the deletion back.

Two pores coincide when the centre of one lies inside the other, or when at
least half of the detected pore lies on the other. A kept pore that the new
outline leaves outside (the drawn plate, or the tube) is not thrown away: it is
excluded with the reason "outside plate" and included again when a later
outline takes it back in.

**So does a plate the reviewer drew.** When the tube is redrawn, a plate with
`source` `manual` stays the plate and the pores are detected inside it. Where
the new tube leaves the plate as it was, the plate keeps everything it carried
(covered parts, cut-away mark, intact outline). Where the plate reaches beyond
the new tube it is cut back to it. When less than half of the drawn plate lies
in the new tube, the tube is taken to be somewhere else and the plate is found
afresh.

A plate the app found is found again after a tube redraw; where it is the
convex hull of the pores, the hull takes in the kept pores that are included.
A plate that is found again, cut back or redrawn takes over what the reviewer
drew or decided about the old one: the covered parts they drew (§7.8) that
still lie on it, the cut-away mark, and the intact outline, cut back to the
tube where it reaches beyond it. A new analysis of the image starts afresh and
keeps none of this.

## 7.6a Rejoining over-split pores

Every detector separates touching pores with a watershed, and a watershed will
also cut one pore in two when its seed picker places two maxima in it. The two
fragments of one pore share a signature: their union is still convex, and there is
no waist between them. Separate pores that touch pinch to a waist, and their union
is not convex.

`merge_oversplit_labels` therefore rejoins adjacent labels whose union has
solidity ≥ 0.95 **and** a neck ≥ 75% of the smaller fragment's diameter,
iterating until nothing more qualifies. It runs inside `filter_pores`, so the
classical and the model routes both pass through it; `PoreParams.merge_oversplit`
switches it off.

For the learned detectors the geometry test alone is **not** enough: their
blobs fuse across thin walls, so two real neighbours look exactly like one
split pore. Neither the raw image's brightness along the cut nor the model's own
pore probability there separates the two cases. So `MERGE_MIN_BOUNDARY_EVIDENCE`
(0.5) is only a sanity floor, and the decision is per model: the rule runs for
multi-channel models and is skipped for pore-only models.

## 7.6b Separating touching pores on the model route (waist rule)

The pore network returns a probability map that is close to binary: inside a
pore it is flat near 1. The simple way to divide a blob, the seed rule, places
one marker per maximum of the smoothed map, at least one "typical radius" apart,
and runs a watershed on the map. Two things make it cut single pores:

- The typical radius is the 75th percentile of the distance map over the pore
  mask, which is smaller than the radius of a typical pore.
- A flat map has no single summit, so any pore with room for two seeds that
  far apart got two, and the watershed drew a straight cut between them.

The pores it affects are the large and the elongated ones.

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

No seeding rule joins a pore whose mask is in two pieces, for example where debris
crosses the pore.

The rule is chosen per model by the profile key `pore_split`. Arya 1 uses
`"waist"`, and so does Builder V2. Builder V1 uses `"seeds"`.
`PoreParams.split_rule` overrides the profile, and
`PoreParams.waist_ratio` sets the ratio.

What the waist rule leaves (pores in two pieces, missed pores and stray
detections) comes from the pore map, not from how it is divided. The way to reduce
it further is a retrained pore network.

## 7.7 Finding the sieve tube

How the tube is found depends on the model's profile (`docs/ML.md`).

| Model | Tube |
|---|---|
| Classical detection, Builder V1 | the classical route below |
| Arya 1, Builder V2 | the whole-frame region model, §7.7a |
| A custom model that names a region model and leaves `tube` at `"wall_or_hull"` | `choose_tube`, below |

**The classical route** (`segmentation.find_tube_cell_ex`) has two steps. The
first looks for a closed bright-wall cell around the pore field. Where none is
found the hull of the pore field is scaled up by 25 % in area. That is a guess, and
it is often smaller than the tube, so check the outline and redraw it if needed.

**`choose_tube`** serves a region network with a ragged, plate-sized tube
mask, which is what a network trained on small crops gives. It takes a closed
wall cell when one is found *and it contains at least 80% of the learned plate*
(anchoring the search on the learned plate keeps it off a neighbouring cell);
otherwise the convex hull of the learned tube and plate together; otherwise
whatever the classical route returns.

**The plate as the hull of the pores.** Unless the profile asks for a learned
or refined plate, the plate reported is the convex hull of the detected pores
clipped to the tube, the construction the Adjust Tube route (§7.6) uses as well.
The hierarchy is enforced in the pipeline for every detector: the plate is
clipped to the tube, and a pore whose centre falls outside the plate is excluded
with the reason `outside plate`.

### 7.7a The tube from a whole-frame region model (Arya 1, Builder V2)

A sieve tube is larger than the window a pore network sees, so the tube comes
from a separate network that is given the whole frame at 0.12 µm/px ("Arya 1
tube", "Builder V2 tube"; `docs/ML.md`). Its tube mask is taken one connected
part per tube with holes filled; no wall-cell test is applied. The main tube is
chosen and regularised in four steps (`ModelStrategy.find_tubes`):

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

Why a convex hull. A sieve tube images as a round, oval or polygonal cell. The raw
masks of the region model are ragged by comparison, with inlets where the network
lost confidence. The cost is that a tube which really is concave is filled in and
has to be redrawn. The mask is divided per tube first (step 1), so the hull is
taken of one tube at a time and does not join two.

Test figures of the tube models on tree phloem are in `docs/ML.md`. Three kinds of
failure are known: a frame with two adjacent tubes where the other tube is taken,
two adjacent tubes merged into one, and a low-contrast image the region model
misses, where the tube falls back on the classical route.

**The frame rule of Builder V2.** "Arya 1 tube" is run at 0.12 µm/px, and an
image coarser than that is run as it is. A micrograph of tree phloem with a field
of view of 207 µm is 1,536 px wide at 0.135 µm/px, and its wide sieve tubes fill
the network's view.
On the five such frames "Arya 1 tube" scored a mean tube IoU of 0.35. Shrinking
the frame alone did not repair it (0.54 at 0.2 µm/px, 0.52 at 0.3, 0.53 at
0.45), because the network had not seen such tubes at any scale.

"Builder V2 tube" is the same network trained with the tree images, under one
added rule for the scale of a frame: 0.12 µm/px, or, when the long side would
then be more than 512 px, the pixel size at which the long side is 512 px. The
training frames were prepared by this rule (`scripts/build_builder_v2_dataset.py`)
and the app applies it before it runs the model
(`ModelStrategy.region_run_factor`, `"max_frame_px": 512` in the model's card).
A frame is still never enlarged. A model whose card has no `max_frame_px`,
which is the case for "Arya 1 tube", runs at 0.12 µm/px. The tube that comes out is
treated by steps 1 to 4 above. Results are in `docs/ML.md`.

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

Two things this does not do. It does not separate two adjacent tubes that the
region model covers with one tube region and one plate region, because image
brightness cannot decide where the border lies. And it does not report tubes cut
by the image border.

## 7.8 The plate outline of Arya 1 and Builder V2, and plate parts covered by other material

**Plate outline.** With the profile value `"plate": "refined"` the plate of each
tube comes from a second model (`docs/ML.md`, "Arya 1 plate" and "Builder V2
plate"), which is given
the tube, the image and the pore map and outlines the freely observable porous
plate. The outline is kept if it holds at least half of the pore area found in
the tube; otherwise the convex hull of the pores is used, as for Builder V1.
Pores whose centre lies outside the plate are kept and marked excluded
("outside plate").

**Covered parts** (`core/occlusion.py`). A plate is often partly covered: a
flap of cell wall folded over it, a strand across it, a blob of cell content on
it. The covered part is plate, but its pores cannot be seen, so the outline
goes around it and leaves a notch. A cut-away leaves a gap too, with the lumen
showing through. The two are told apart by brightness. Candidates are the
parts of the plate's convex hull that lie inside the tube and outside the
plate, opened by 0.4 µm. A candidate is proposed as an occlusion when

- its area is at least 1 µm² and at least 3 % of the plate,
- its median grey is at least 0.6 of the way from the pore level to the level
  of the plate between the pores, and
- at least 0.55 of its border lies on the plate (the strip between a plate and
  the tube wall has plate on one side only).

Occlusions are looked for only when the plate is a model outline; a hull has no
notches.

Nothing is changed until the reviewer decides (`PlateOcclusion.treatment`):

| treatment | measured plate | reported |
|---|---|---|
| `ask` | visible plate | as `exclude` until decided |
| `exclude` | visible plate | plate area, porosity and k of the visible plate |
| `estimate` | visible plate | the whole plate: the covered part counted as plate once, with the pores estimated under it (the "covered part" correction below) |
| `complete` | visible plate, extended over the part of the cover the outline goes around | no pores added, so the porosity is lower |
| `dismissed` | plate as found | the region is not an occlusion and is not shown again |

`SegmentationParams.occlusion` sets what an analysis does with what it finds:
`ask` (default), `exclude`, `estimate`, `complete`, or `off` (do not look).
A batch run with `ask` asks once before it starts.

**Covered parts the reviewer draws.** A cover in the middle of the plate
touches no wall, so no plate outline can go around it, and the search above
only looks at notches in the outline. The "Covered" tool of the floating ribbon
draws such a part by hand: click around the material, double-click to close.
The drawn region is clipped to the sieve tube and must overlap the convex hull
of a plate; it becomes an occlusion of that plate with `source` `manual` and
the treatment set under Image Processing (with "Ask me", the question is asked
for it). Right-clicking a covered part changes its treatment or removes it.

A cover inside the outline is a hole in the plate, and an outline cannot show a
hole, so the measurement rule is stated on the area and not on the outline:

```
plate area = area of the outline − area of the outline under covers that are left out
```

where the outline is the plate as found, extended over covers treated as
`complete` that reach beyond it, and "left out" means `ask`, `exclude` or
`estimate`. For a cover the outline already goes around, the subtraction
removes nothing, so found and drawn covers follow one rule. A cover treated as
`complete` that lies inside the outline changes no area.

A pore whose centre lies under a standing cover (any treatment but `dismissed`)
is excluded with the reason "under covered part", whatever the detector
reported there; it is included again when the cover is removed or dismissed.
Porosity, k and every export are computed from the plate area and the included
pores, so they follow.

**Where a cover lies decides what it does to the plate area.** A cover attached
to the cell wall is usually one the plate outline goes around: its area is not
in the plate area as measured, and counting it as plate adds it. A cover that
is not bound to the outline lies inside it: its area is in the outline already,
and what is missing there is the pores. Adding its area again would count it
twice. Each cover is therefore compared with the plate outline as found
(`visible_polygon`), and the area of it inside that outline is stored
(`PlateOcclusion.inside_area_um2`). The Results panel and the question dialog
say which case a cover is: inside the outline (at least 90 % of it), outside
(at most 10 %), or partly. For each treatment:

| treatment | cover inside the outline | cover the outline goes around |
|---|---|---|
| `exclude`, `ask` | its area is taken out of the plate area | nothing to take out |
| `estimate` | no area added (the outline's own area is given back); pores estimated under it | its area added; pores estimated under it |
| `complete` | no area added, no pores | its area added, no pores |

A cover that is partly inside is split along the outline and each part follows
its column. A cover cannot be drawn over another one: a new drawing is cut back
to the part not yet marked, so no area can be counted twice that way either.

**The "covered part" correction** (`plate.cover_estimate`, built by
`reconstruct.estimate_covered`). With `estimate`, the reported plate is the
whole plate, in the same way as with the cut-through estimate of §7.3:

```
whole plate area = measured plate area + area of the covers treated as `estimate`
                   (the part inside the outline was subtracted to get the measured
                    area, so adding it gives the outline's own area back)
pores under a cover = for each band of normalised radius: covered area in the band
                      × pore density seen in that band, with the mean pore area
                      seen there (§7.3, including its rule for bands hardly seen)
```

Pore count, total pore area, porosity and, when sieve element length and plate
thickness are given, k describe that whole plate. The stored measurements stay
those of the visible plate, and the record is applied by `core/corrected.py`
like the other two (§7.4a), under the name "covered part".

The cut-through estimate (§7.3) treats a left-out cover as plate that was not
seen: its area is part of the missing area and receives the pores estimated for
its radial bands. The two are therefore never added together. Where the
cut-through estimate is on and accepted for a plate, it is the one applied, and
the Results panel says so under the covered part. The angle correction is
applied on top of whichever of the two is in effect.

A drawn cover belongs to the plate it was drawn on and is kept when that plate
is redrawn; found covers are notches of the old outline and go with it. The
plate label written for training is the plate as found with every standing
cover cut out, whatever treatment was chosen for measuring.

Thin flaps are usually missed: the plate model draws over them, or they fall below
the size limits. They can be drawn by hand.

## 7.9 The cut end of a plate

Implemented in `core/cut_edge.py`; profile key `"cut_edge": "trace"`, switch
"Follow the edge of a cut plate" on the Analyze tab
(`SegmentationParams.follow_cut_edge`, on by default).

**Which models use it.** Arya 1 and Builder V2 outline the plate with a plate
model and use one part of this section: the cut end as a record. The trace of
the cut end, the open lumen taken out of the hull, the detections dropped across
the lumen and the completed tube run only for a model whose card asks for them
with `"cut_edge": "trace"`. No model in the menu does; the option is there for a
custom model whose plate is the hull of the pores.

Where the plate is the convex hull of its pores, a plate that was cut through
ends in a straight chord across its outermost pores. The plate itself goes on
past those pores to a torn edge with the open lumen behind it, and it can carry
a pore-free flap there. With the trace the outline follows that edge. Where the
plate meets the cell wall it stays the hull.

A hull has a second fault on a cut plate: where the cut bites into the plate, the
hull runs straight across the bite and the plate then holds open lumen. That
lumen is taken out of the plate ("Open lumen inside the hull" below), and
detections on the far side of it do not stretch the hull.

The edge is found the way a magnetic lasso finds one (live-wire): as the
cheapest path over a cost image in which strong edges are cheap. A magnetic
lasso needs the user to lead it; here the hull is the guide.

1. Rays are cast from the centre of the plate, about one per pixel of its
   outline. On each ray the search starts where the hull ends and stops at the
   sieve tube outline or after a reach of 0.6 of the plate's equivalent radius
   (at least 2 µm, at most 6 µm).
2. Two grey levels are taken from the plate itself: the median of its pores
   and the median of the material between them. Open lumen is a region darker
   than their midpoint, outside the hull, of at least 1 µm² and twice the
   largest pore.
3. A point on a ray is an edge candidate when the smoothed image (Gaussian,
   0.08 µm) falls going outward, over 0.24 µm, by at least 0.3 of the
   pore-to-material contrast; when open lumen of this tube lies just beyond it
   (see "The tube outline as a limit" below) and none lies between it and the
   hull (the first edge is the one wanted);
   and when what does lie between is on average no brighter than plate material
   plus half the contrast (a cell wall is brighter; the first 0.3 µm are exempt
   because a cut edge often charges).
4. Over each stretch of neighbouring rays with a candidate, dynamic programming
   picks one distance per ray so that the total cost is least. A candidate
   costs 1 − step (as a share of the contrast); staying on the hull costs 1;
   distance from the hull costs up to 0.25 over the whole reach; and a change
   of distance between neighbouring rays costs 0.04 per pixel, at most 3 pixels.
5. A stretch is dropped when it covers less than 1.5 µm of hull outline, or
   reaches out further than half its own length (a wedge through a wall). The plate is the
   hull plus what the kept stretches add, after an opening of 0.12 µm. Where a
   kept stretch ends, the outline would step straight back to the hull along a
   ray; the notch that leaves beside it is closed (a closing of 0.5 µm, in
   plate material only, and only next to what the trace added). If the result
   adds less than 3 % to the hull, the hull is kept unchanged.

**Open lumen inside the hull.** The trace only moves the outline outward. The
cut-out that a hull spans is found from the pores and the grey levels
(`cut_edge.find_cut_end`):

1. One pore width is the median equivalent diameter of the plate's pores. The
   pore field is the pores closed with a disc of two pore widths, holes filled.
   The two grey levels of step 2 above are measured on the pore field, not on
   the whole hull: a hull that spans a cut-out is mostly lumen there, and its
   "material" would read as dark as the pores.
2. A bay is a connected part of the hull outside the pore field. It is looked
   at when it is at least 3 % of the hull and reaches at least one pore width
   into it.
3. Open lumen is a region no brighter than 0.3 of the way from the pore level
   to the material level, of at least 1 µm² and twice the largest pore. A bay
   is a cut-out when open lumen fills at least half of its core, the part two
   pore widths or more from any pore. A bay with less lumen than that loses
   only the lumen, and only if that is at least 3 % of the hull.
4. Along a cut edge the plate reaches a little beyond the outermost pores. The
   part of a cut-out that is not dark, lies within
   1.5 pore widths of the pore field and is joined to it therefore stays plate.
5. The plate is the hull, with its traced end if one was found, minus the
   cut-outs. A part left holding less than 5 % of the pore area is dropped, the
   outline is closed by 0.4 pore widths, and holes are filled.

Two limits keep a plate that is whole from being carved. On dark micrographs a
pore-free bar of plate between two sieve areas can be nearly as dark as a pore,
while open lumen sits at or below the pore level, which is why the lumen level is
0.3 and not the midpoint. And the cut-out is not looked for at all when the
material is less than 28 grey levels (of 255) brighter than the pores.

**Detections on the far side of the lumen.** A few false pores across the open
cell, or on a deeper plate seen through the cut, stretch a hull over the lumen.
The pores are grouped (two pores belong together when they lie within three
pore widths). A group with less than a quarter of the pore area of the largest
group is dropped when open lumen covers at least half of the straight line from
it to the largest group. A group with less than 1 % of the largest group's
pore area that lies eight pore widths or more away is dropped whatever lies
between. A group that
an occlusion separates from the rest has no lumen on the line and stays.

**The cut end as a record.** Once the plate is drawn, by the app or by the
reviewer, the stretches of its outline that border open lumen are found
(`cut_edge.cut_edges`): outline points with open lumen of this tube within
0.4 µm outside the plate, runs joined over gaps of up to 1 µm, runs shorter
than 1.5 µm dropped. They are stored with the plate (`cut_edges`), drawn as a
solid line with the cut-through estimate, and tell that estimate that the
plate is cut and where (§7.3). They are looked for with Arya 1 and
Builder V2, and with a model whose profile has `"cut_edge": "trace"`, while the option is on, again
whenever the plate or its tube is redrawn, and never with Builder V1 or
classical detection.

**The tube outline as a limit.** A tube the reviewer drew limits the search:
on the Adjust Tube route the plate always stays inside the tube that was drawn,
and only lumen inside it counts. A tube the app drew around a cut plate can
instead run along the cut end itself, through the open lumen and over a
pore-free flap of the plate. In the
analysis the tube outline is therefore no limit. What limits the search there
is whose lumen lies behind the edge: a dark region counts as this plate's own
lumen only if at least 0.5 µm² of it lies inside the tube outline. The lumen of
the next cell lies behind a wall, does not reach into the tube, and is not
followed.

**The tube of a cut plate.** A cell whose plate was cut through is mostly open
lumen and can look like any neighbouring cell to the region model, so its tube
channel may hardly respond there. The fallback
(`segmentation.find_tube_cell_ex`) looks for one closed cell that holds at least
half of the pore field, which a plate never gives, since every pore is its own
dark hole, and then enlarges the hull of the pore field to 1.25 times its area.
That tube follows the plate remnant.

The cut end supplies what was missing. The open lumen it borders (a dark region
that the first edge candidates face along at least 1.5 µm of hull outline) is
the rest of the plate's cell. Where a cut end was traced, the tube becomes the
convex hull of tube, plate and that lumen (`cut_edge.tube_with_lumen`; tubes
are convex, §7.7a). It is not used when the lumen runs to the image border,
when the result is outside the tube size range, or when tube, plate and lumen
fill less than 0.8 of that hull (two cells joined through a gap in a wall); the
tube is then the convex hull of tube and plate if the plate reaches past it,
and otherwise stays as it was. A tube never takes ground from another tube in
the frame. Where no cut end is traced and no cut-out is found the tube is left
alone. The lumen of a cut-out counts as lumen behind the cut, so a plate with a
bite out of it also has its tube completed.

The pores were looked for inside the first tube, so a completed tube can hold
pores that were missed. They are found again inside it, and a pore is kept only
if it lies on the plate already drawn or within one pore width (the median
equivalent diameter) of it or of a pore already kept
(`strategy.cut_edge_pores`). Without that rule one detection on the far side of
the lumen pulls the hull across the open cell.
The plate is then drawn once more from those pores. This runs in the analysis
only. A tube the reviewer drew is never changed.

**Limits.** Dark means lumen: a hole in a plate that is otherwise whole is cut out
like a bite, and a plate lying in deep shadow along a wall can be marked as cut
there. The cut-out is not looked for on a plate with less than 28 grey levels
between pores and material. Pores of a neighbouring plate that fall inside the
tube outline still stretch the hull when a wall, not lumen, lies between. A
completed tube can run into the next cell where the lumen behind the cut joins that
cell's lumen in the image. Undetected pores and a pore-free margin along the wall
are left out of the plate. The trace needs
dark lumen behind the cut: a cut with wall or cell content behind it is left
as a chord, and its tube is not completed. The outline is found on rays from one centre, so an edge that
doubles back behind itself is followed along its near side only. A completed
tube is convex and follows the inner face of the wall where the lumen ends,
so it is smaller than a tube drawn on the outside of the wall.

## 8. Reproducibility

Each result stores the full `AnalysisParams`, the `Calibration` (incl. source and
uncertainty), the app version, the image SHA-1, and UTC timestamp. Re-running with
the same image + params reproduces the numbers (verified by
`tests/test_pipeline.py::test_reproducible`). Manual edits are recorded with a
`source` of `manual`/`corrected` so provenance is never lost and corrections can
be exported as model training data.
