# Phloemetry v3 roadmap

Three features, in build order. Written after measuring the effect sizes on the
eight reviewed plates in `Test Folder A`; the numbers quoted below are from that
data, not from theory.

Decisions already made are marked **[decided]**. Everything else is open.

---

## Why the fourth power dominates all three features

`k` combines pore conductances in parallel, so a pore's share of the plate term is

```
share_p = (r_p^4 / 8 l_p) / SUM_q (r_q^4 / 8 l_q)
```

`l_p` is constant across a plate and `r^4 = (a/pi)^2`, so both cancel:

```
share_p = a_p^2 / SUM_q a_q^2
```

Two consequences that shape the whole roadmap:

1. **The contribution map needs only pore areas.** Not `l`, not `l_p`, not `k`.
2. **Area errors are squared.** Measured on real data: on image 1009 a single
   pore occupying 3.4% of the plate area carries 47.6% of the conductance. On
   1007, one pore at 1.0% of plate area carries 20.2%.

### Measured concentration (8 reviewed plates)

| Image | Pores | Top 15% | Mid 60% | Bottom 25% | Largest pore | Pores for half of k |
|-------|------:|--------:|--------:|-----------:|-------------:|--------------------:|
| 1001  | 144   | 38.4%   | 56.3%   | 5.3%       | 5.9%         | 34 (24%)            |
| 1007  | 150   | 69.7%   | 28.8%   | 1.6%       | 20.2%        | 4 (3%)              |
| 1008  | 199   | 39.7%   | 56.8%   | 3.5%       | 2.4%         | 43 (22%)            |
| 1009  | 42    | 72.2%   | 26.9%   | 0.8%       | 47.6%        | 2 (5%)              |
| 1010  | 115   | 44.6%   | 53.9%   | 1.5%       | 8.4%         | 21 (18%)            |
| 1014  | 175   | 43.4%   | 53.9%   | 2.7%       | 5.9%         | 34 (19%)            |
| 2010  | 125   | 34.2%   | 62.2%   | 3.6%       | 2.7%         | 32 (26%)            |
| 2015  | 181   | 46.3%   | 52.0%   | 1.7%       | 4.4%         | 31 (17%)            |

The 15/60/25 split separates the data well: the bottom quarter of pores carries
under 5% of conductance in every image.

### Known data issue (not a feature)

The two outliers are almost certainly segmentation artifacts, not biology:

| | 1009 | 1007 |
|---|---|---|
| Area | 4.56 um2 (3.4% of plate) | 4.99 um2 (1.0% of plate) |
| Conductance share | 47.6% | 20.2% |
| Eccentricity | 0.90 | 0.94 |
| Solidity | 0.58 | 0.52 |
| Source | auto | auto |

Solidity near 0.5 is strongly concave; a real pore is close to convex. These
read as merged pores where segmentation lost an interporal wall, and both passed
review because at 1-3% of plate area they are invisible in the porosity figure.

Cost of the merge on 1009 (illustrative l=200, lp=1), holding total open area
constant and only changing the partition:

```
k as currently segmented        : 1.74 um2
k if that pore is really 2 pores: 1.43 um2  (-18%)
k if that pore is really 3 pores: 1.32 um2  (-24%)
k if that pore is really 4 pores: 1.26 um2  (-27%)
```

Action: re-inspect those two pores before either image is used as training data
or as a benchmark reference.

---

## Feature 1: per-pore contribution display — SHIPPED (0.3.0)

**[decided]** Count percentiles. **[decided]** Gated behind `k` being computed,
toggle located under the conductivity settings.

### Behaviour

Rank the included pores of a plate by `share_p`, then band by *pore count*:
top 15%, middle 60%, bottom 25%. Band cut points are settings with those
defaults, not constants.

Because banding is by count, the summed share per band varies per plate and is
itself a reported result (see table above). Show the summed share in the legend.

Visible only when `ConductivityParams.is_usable()` is true.

### Data model

- `PoreMeasurement.k_contribution_frac: Optional[float]`
- `PoreMeasurement.k_contribution_band: Optional[int]`  (1 = top)
- `PlateMeasurement.contribution_band_shares: list[float]`

Shares are relative, so they must be recomputed on every pore add, delete, or
exclusion toggle. That reactivity is the main implementation risk; the drawing
is trivial. Recompute in the same place porosity is recomputed.

### Rendering

A distinct canvas layer beside the existing `show_tubes` / `show_plates` /
`show_pores` / `show_labels` flags in `phloemetry/ui/canvas.py`. Translucent
fills, not outlines, so it never reads as an annotation. Dim pore outlines while
the layer is active. Legend gives band, pore count, and summed share.

Colour: colourblind-safe sequential by default, with a "Mullendore 2010 style"
red-to-pale-pink option for figure parity.

Optional per-pore percentage labels, off by default, for figure export.

### Export

Add `k_contribution_pct` to the pore table and the three band shares to the
plate summary.

### Effort

Small. Days.

---

## Feature 2: partial plate reconstruction — SHIPPED (0.3.0)

Built as specified: aggregate estimator rather than pore synthesis, dual
reporting, thresholds set by the synthetic-occlusion sweep. See
`docs/ALGORITHMS.md` §7.3 for the calibration tables.

One thing the sweep found that this plan did not anticipate: on 3 of 8
plates the tube was sectioned obliquely, so its outline dwarfs the plate
and there is no inset to extrapolate from. Those are refused, which makes
feature 3 a prerequisite for reconstructing them rather than an independent
third step.

**[decided]** Report both. `k_measured` stays primary; `k_reconstructed` sits
alongside with `visible_fraction` and a confidence interval. Reconstruction
never silently changes the headline number.

### Precedent

Mullendore et al. 2010, Figure 3A caption: marginal portions of the plate were
sometimes covered by overhanging sidewalls, so the plate area `a_s` "had to be
estimated to some extent" to correct the conductivity of the visible area `a_v`.
The paper already does this by hand and says so. This feature automates an
acknowledged manual estimate; that is how it should be described in any writeup.

### Two cases, kept distinct

- **Occluded**: plate is intact, an overhanging sidewall hides its margin.
- **Truncated**: plate physically cut during sectioning.

Same reconstruction target, different detection cues and different confidence.
Record which was inferred.

### Boundary reconstruction

Primary method, per the tube-proximity idea:

1. On arcs where the plate boundary is complete, measure the radial gap `g(theta)`
   between plate boundary and tube boundary. Intact architecture makes this the
   wall inset: small and slowly varying.
2. Fit `g_hat` over the observed arcs.
3. On the missing arc, set plate boundary = tube boundary minus `g_hat`.

Cross-check: fit an ellipse to the surviving plate arc and close it independently.
Disagreement between the two reconstructions is the confidence signal. Do not
pick one and discard the other.

Requires a trustworthy tube boundary on the missing side, which is the assumption
most likely to fail. Detect and refuse when the tube is itself incomplete there.

### Pore reconstruction: estimate the aggregate, do not synthesise pores

`k` needs exactly one thing from the missing region: `SUM a_p^2`. Estimate it
directly rather than sprinkling synthetic pores:

```
SUM a^2_missing  ~=  A_missing * rho_hat(r) * E_hat[a^2 | r]
```

with areal pore density `rho_hat` and the second moment of pore area `E_hat[a^2|r]`
both fitted against normalised radial position using the observed pores.

Two reasons this beats synthesis:

- **Spatial structure.** Figure 3C shows large pores centrally and small ones at
  the margin, read by the paper as accommodating laminar flow. The occluded
  region is by definition marginal. Sampling the whole-plate size distribution
  would place large pores where small ones belong and systematically
  **overestimate** `k`.
- **Variance.** Because contribution goes as area squared, whether one synthetic
  large pore lands or not swings `k` by tens of percent (see the 1009 table).
  An aggregate estimate carries a computable confidence interval; a sprinkle does
  not.

If a picture is wanted, render a Monte Carlo realisation as an explicitly
labelled illustration that never feeds the number.

### Validation: manufacture the ground truth

Take the complete reviewed plates, synthetically occlude 10/20/30/40/50% of
each, reconstruct, and compare area and `k` against known truth. Produces an
error-versus-missing-fraction curve, which:

- sets the refusal threshold empirically instead of by guess,
- is a publishable figure on its own.

Eight reviewed plates is enough to prototype; more needed to publish.

### Reporting contract

- `k_measured` always present.
- `k_reconstructed`, `visible_fraction`, `reconstruction_ci`, `reconstruction_mode`
  present only when reconstruction ran.
- Hard refusal below a `visible_fraction` threshold set by the validation study.
- Exports carry every field, labelled. A reader skimming a spreadsheet must never
  mistake an estimate for a measurement.

### Effort

Large. This is a research contribution, not a feature.

---

## Feature 3: angled plate reconstruction — SHIPPED (0.3.0)

Built, but not the way this plan described. The plan's estimator assumed pores
are isotropic in the plate plane so their axis ratio gives cos(theta) directly.
They are not: median pore axis ratio is 0.49 to 0.69 on every reviewed plate,
including untilted ones. The shipped estimator instead fits the affine
compression that makes pore *orientations* uniform, which needs random
orientation but not roundness, and cross-checks it against the plate outline.
See `docs/ALGORITHMS.md` §7.4.

Also unlike the plan: bore occlusion is a warning rather than a refusal, and the
corrected k is labelled a lower bound.

**[decided]** Simple oblique plates only: one planar plate tilted relative to
the tube axis. Genuinely compound multi-area plates on stepped or curved end
walls are out of scope for v3.

### Correction

For tilt `theta` from the viewing axis, `a_true = a_projected / cos(theta)`,
applied to the plate and to each pore. Lengths compress by `cos(theta)` along the
tilt axis only.

Effect on `k`: when the plate term dominates, `k` scales as `SUM a_p^2 / a_s`,
which goes as `1 / cos(theta)`. Tilt correction raises `k`. Every angled plate
measured so far therefore carries a systematic downward bias.

### Estimating theta from a single image

If pores are on average isotropic within the plate plane, projection turns each
into an ellipse sharing the same orientation and the same axis ratio. So:

1. Fit an ellipse per pore.
2. Test the orientation distribution for clustering (Rayleigh test).
3. If strongly clustered: common orientation is the tilt axis, mean axis ratio
   is `cos(theta)`.
4. If not clustered: no tilt, or pores are not isotropic. Refuse.

Self-validating, which is the point. Offer manual entry from a longitudinal
section as an override, as `l` and `l_p` already work.

### Refusal conditions

- **Weak orientation clustering.** Pores may be genuinely elongated; callose
  deposition also breaks isotropy. Expect this to refuse more often than
  comfortable.
- **Bore occlusion.** At large `theta` the plate thickness occludes the pore
  bore: when `l_p * tan(theta)` approaches the pore diameter, the visible
  aperture is no longer the true one and the `1/cos(theta)` correction fails in
  the wrong direction. Hard refuse.

### Separating section obliquity from plate angling

The tube's own apparent ellipse gives section obliquity independently of the
pores. Report both, and treat the difference as the plate's angle relative to
the tube. The pore-ellipse estimator alone cannot separate them.

### Effort

Large, and dependent on validation data that may not exist yet.

---

## Sequencing

1. **Feature 1.** Small, and a prerequisite diagnostic: it tells you how much of
   `k` rides on how few pores, which sets how much reconstruction error features
   2 and 3 can tolerate.
2. **Feature 2**, starting with the synthetic-occlusion validation harness before
   any reconstruction code.
3. **Feature 3.**

## Open items

- ~~Refusal threshold for `visible_fraction`.~~ **Set to 0.75 by the sweep.**
- Whether any tilt ground truth exists (longitudinal sections, paired views) to
  validate feature 3.
- ~~Whether to add the Sampson entrance correction.~~ **Decided: shipped in
  0.3.0 as an opt-in checkbox, off by default.** With it on, `share_p` no longer
  reduces to `a^2 / SUM a^2` and the real `lp` is used; features 2 and 3 must
  read the flag rather than assuming the simple form.
- Refusal threshold for feature 2, still to be set by the validation study.
