# How Phloemetry works

A code-level guide for developers who need to change the analysis, add a detector
or model, or debug a result. It describes Phloemetry 1.0.0. The
scientific justification for each step, with the validation numbers, is in
[ALGORITHMS.md](ALGORITHMS.md); the model zoo and training data are in
[ML.md](ML.md); the on-disk formats are in [DATA_SCHEMA.md](DATA_SCHEMA.md);
[ARCHITECTURE.md](ARCHITECTURE.md) is a one-page overview.

Runtime used for the figures below: Python 3.12.2, NumPy 2.5, SciPy, scikit-image
0.26, OpenCV 5.0, ONNX Runtime 1.27, PySide6 6.11. The test suite has 391 tests.

## 1. Repository map

```
phloemetry/
  core/            headless science layer; never imports Qt
    schema.py        pydantic contracts: params, calibration, results
    imageio.py       loading, bit-depth reduction, metadata calibration, databar
    calibration.py   scale bar / manual calibration, uncertainty
    preprocessing.py background flattening, NL-means, CLAHE
    strategy.py      DetectionStrategy, ClassicalStrategy, ModelStrategy, profiles
    segmentation.py  classical wall/cell/tube geometry
    pores.py         classical pores, probability-to-pores, over-split merge, filter
    measure.py       regionprops in calibrated units, mask/polygon conversion
    stats.py         per-plate and per-image pore statistics
    pipeline.py      analyze_array / analyze_file and the derived quantities
    conductivity.py  k after Mullendore et al. 2010, Sampson term, contribution bands
    reconstruct.py   intact-plate estimate for cut or occluded plates
    tilt.py          plate inclination from pore anisotropy
    regions.py       re-detection inside a user-drawn tube or plate
    tubes.py         a result taken apart by tube; add, find and remove one tube
    updates.py       asks GitHub for the latest release; no download, no install
    overlay.py       OpenCV overlay renderer (exports and figures)
    export.py        JSON sidecars, CSV, Excel, PDF, HTML, batch tables
    project.py       project folder, SQLite index, sources, review state
    dataset.py       training-set export (masks, splits, resampling)
    annotations.py   COCO ground truth
    appconfig.py     ~/.phloemetry: known projects, prefs
    units.py         length units to micrometres
  ml/
    predictor.py     OnnxPredictor (inference, tiling); no torch at runtime
    unet.py          the pore U-Net and the whole-frame ContextUNet (training only)
    train.py         both training loops and ONNX export
  models/          bundled ONNX models + model_card.json (shipped in the app)
  ui/              PySide6 client (thin; all numbers come from core)
  cli.py           phloemetry info | analyze | annotate | dataset | train
  paths.py         resource lookup that works frozen (sys._MEIPASS) and unfrozen
packaging/         PyInstaller spec, launcher, DMG and Inno Setup scripts
scripts/           one-off research scripts (dataset build, reconstruction sweep)
tests/             pytest; synthetic fixtures in tests/fixtures/synthetic.py
```

The version is `phloemetry/version.py`, which the PyInstaller spec reads to stamp
the bundle. `pyproject.toml` repeats it and has to be changed with it.

## 2. Design rules the code depends on

1. Headless core, thin clients. The GUI, the CLI and the tests call the same
   `core.pipeline` functions, so interactive and batch results are identical. Nothing
   under `core/` imports Qt; keep it that way, because the CLI and CI run without a
   display.
2. One result type is both output and label. `ImageAnalysisResult` is what the
   analysis returns, what the reviewer edits, what is saved as the project sidecar
   (`annotations/<stem>_result.json`) and what the dataset exporter rasterizes into
   training masks. There is no separate annotation format to keep in sync.
3. Measured and estimated values never share a field. Reconstruction and tilt
   write their own records (`PlateReconstructionRecord`, `PlateTiltRecord`) beside
   the measured plate. Nothing overwrites `area_um2` or `conductivity_k_um2`.
   What is reported (Results panel, exports) applies those records to the
   measurements in one place, `core/corrected.py`, so a correction can be
   switched off again without loss.
4. Every number is reproducible from what is stored. The result embeds the
   calibration (with its source and uncertainty) and the full `AnalysisParams`, and
   the Excel export writes them to a parameters sheet.
5. Derived quantities are recomputed, never patched. After any edit the GUI
   reruns stats, k, contributions, reconstruction and tilt from the current pores
   and polygons (`MainWindow._recompute_derived`). Do not cache a derived value on a
   pore or plate and update it incrementally.

## 3. Data model (`core/schema.py`)

All coordinates are image pixels, `(x, y)`, origin at the top left of the full
image (not the databar-cropped region). All physical values are micrometres.

- `Calibration`: `um_per_px_x`, `um_per_px_y`, `source`
  (`CalibrationSource`), `rel_uncertainty`, optional `ScaleBar`. Derived
  properties: `um_per_px` is the geometric mean `sqrt(x*y)` (used for lengths),
  `area_um2_per_px2` is `x*y` (used for areas, exact for anisotropic pixels).
- `AnalysisParams`: `strategy` (`classical` | `model`), `model_name` (a path to
  an `.onnx`), and four parameter groups:
  - `PreprocessingParams`: `background_ball_um=5.0`, `denoise_strength=1.0`,
    `clahe_clip=2.0`, `clahe_grid=8`, each with an on/off flag.
  - `PoreParams`: `min_area_um2=0.02`, `max_area_um2=12.0`, `auto_area=False`
    (set the two limits from the pores found in each image; the app and the
    command line switch it on, see `ALGORITHMS.md` §4.1), `min_depth=14.0`
    (classical shadow filter), `split_merge_factor=1.8`, `min_solidity=0.5`,
    `close_um=0.05`, `exclude_edge`, `watershed`, `merge_oversplit` (all `True`).
  - `SegmentationParams`: `detect_databar`, `single_tube` (`True`; off makes
    model mode report every plate-bearing tube, see Section 6),
    `min_tube_diameter_um=6`, `max_tube_diameter_um=50`.
  - `ConductivityParams`: `enabled=False`, `sieve_element_length_um` and
    `plate_thickness_um` (schema default 0; the GUI sets lp to 0.19),
    `contribution_top_pct=15`, `contribution_mid_pct=60`, `reconstruct_partial`,
    `correct_tilt`, `intrinsic_pore_ratio=0.79`. `entrance_correction` is kept only
    so old files load; both forms of k are always computed. `is_usable()` is the
    gate every k-dependent step checks.
- Results: `PoreMeasurement` (area, area_px, perimeter, equivalent diameter,
  eccentricity, solidity, centroid, polygon, `edge_touching`, `excluded` +
  `exclude_reason`, `plate_id`, `source` auto/manual, contribution share and band),
  `TubeMeasurement`, `PlateMeasurement` (area, polygon, `tube_id`, `pore_ids`,
  `stats: PoreStats`, `conductivity_k_um2` with the Sampson term,
  `conductivity_k_plain_um2` without, band shares, `reconstruction`, `tilt`,
  `partial`, `intact_polygon`), and `ImageAnalysisResult` (image path and SHA-1,
  size, `analysis_roi`, calibration, params, tubes, plates, pores, image-level
  `PoreStats`, `warnings`, `reviewed`, schema and app version).

Parameter models inherit `_Tolerant`, a `model_validator(mode="before")` that drops
explicit `null`s so a field with a default falls back to it. Sidecars written by an
older build therefore still load after a field becomes required. Any new parameter
must have a default for this to work.

## 4. End-to-end call path

```text
analyze_file(path, calibration=None, params)          core/pipeline.py
  load_image(path)                                     core/imageio.py
    -> LoadedImage(gray uint8, rgb?, sha1, metadata, suggested_calibration, databar_height)
  calibration = calibration or loaded.suggested_calibration   (else UncalibratedError)
  analyze_array(loaded, calibration, params, progress)
    gray_roi = loaded.analysis_gray()                  databar rows removed
    strategy = get_strategy(params)                    core/strategy.py
    det = strategy.detect(gray_roi, cal, params, progress)
      -> DetectionOutput(plates=[PlateDetection(plate_mask, tube_mask, pore_labels)], tubes, preprocessed)
    for each PlateDetection:
      measure tube mask                                core/measure.py
      plate_mask &= tube_mask                          containment, rule 1
      measure plate mask
      for each pore label:
        regionprops -> RegionMeasurement
        _filter_pore: edge-touching / area / solidity  "below min area" is dropped, the rest flagged
        centroid outside plate_mask -> excluded, "outside plate"   containment, rule 2
      stats.compute_pore_stats(plate pores)
      set_plate_conductivity            k with and without the Sampson term
      assign_pore_contributions         per-pore share and band
      compute_plate_reconstruction      if reconstruct_partial and k usable
      compute_plate_tilt                if correct_tilt and k usable (uses the reconstruction)
    -> ImageAnalysisResult
```

`progress(percent, label)` is threaded through every stage. The GUI worker turns
it into the progress ribbon and into the cancellation point (Section 13).

Order matters at the end: tilt runs after reconstruction because, when a
reconstruction is accepted, the tilt correction is applied to the intact estimate
rather than to the cut plate.

## 5. Loading and calibration (`core/imageio.py`, `core/calibration.py`)

- Images are read with `tifffile` (TIFF) or OpenCV. Colour is converted to grey and
  higher bit depths are reduced to `uint8` by full-range min-max scaling. The
  original RGB is kept for display only. `sha1_of_file` identifies an image
  independently of its path, which is how the project index matches results to
  files after a folder is moved.
- `probe_calibration(path)` reads only the headers and is what the GUI uses to list
  uncalibrated files before a batch starts. Readers, in order: FEI/Thermo
  `FEI_HELIOS` tag (`Scan.PixelWidth/PixelHeight` in metres), OME-XML
  `PhysicalSizeX/Y` with units, ImageJ `unit` + `XResolution`. The plain TIFF
  `XResolution/ResolutionUnit` is deliberately not used as a scale (SEM software
  fills it with a print DPI).
- Databar: on FEI files the scanned line count in the metadata gives the height of
  the appended data bar exactly (`_databar_height_from_fei`). Otherwise
  `detect_databar_height` scans the bottom 30% for rows that look like the bar.
  `LoadedImage.analysis_roi` and `analysis_gray()` exclude it, so nothing below that
  line is ever segmented.
- `calibration_from_scalebar` computes `um_per_px = L_um / |p2 - p1|` and stores
  `rel_uncertainty = sqrt(2) * sigma_e / length_px` (sigma_e about 1 px);
  `area_uncertainty_fraction` doubles it.

## 6. Detection strategies (`core/strategy.py`)

### 6.1 Interface

```python
class DetectionStrategy(ABC):
    def detect(self, gray_roi, cal, params, progress=None) -> DetectionOutput: ...
```

`DetectionOutput` carries one `PlateDetection` per tube (currently one; the
pipeline loops so multi-tube frames are a detector change only), each with boolean
`tube_mask`, boolean `plate_mask` and an `int32` `pore_labels` image (0 =
background, 1..n = pores). Everything downstream works from these three arrays, so
a new detector only has to produce them. `get_strategy(params)` is the only
factory.

### 6.2 ClassicalStrategy

No trained model. The tube is located from the pores, because on dense plates the
bright mesh between pores reads as wall and breaks cell-geometry methods.

1. `preprocessing.preprocess` (background opening, NL-means, CLAHE) for geometry,
   and `pore_contrast_image` for pore detection.
2. `pores.detect_dark_blob_mask` over the whole frame (Section 7.1) gives a rough
   pore mask.
3. `segmentation.thick_walls` keeps walls thicker than 1 µm (an opening removes the
   thin inter-pore mesh). `largest_pore_cluster` dilates the pore mask by 1.5 µm,
   cuts it at those walls, and takes the field with the most pore area, biased to
   the image centre.
4. `find_tube_cell(_ex)`: if a connected non-wall component that does not touch the
   border holds at least half of the field and its hull is within the tube-size
   bounds, the tube is that cell's convex hull (route `"wall_cell"`). Otherwise the
   field's convex hull is scaled up to 1.25 times its area, clamped to the size
   bounds (route `"field_hull"`).
5. `segment_pores_in_region` inside the tube (Section 7.2).
6. Plate = `convex_hull_mask(pore_labels > 0) & tube_mask`.

### 6.3 ModelStrategy

`ModelStrategy(model_name, predictor=None, train_um_per_px=None, region_model=None,
region_predictor=None, profile=None)`. Predictors can be injected, which is how the
tests run it without ONNX files.

1. Training scale. `training_scale()` reads `train_um_per_px` from the
   `model_card.json` beside the model. `_inference_factor(cal)` returns
   `cal.um_per_px_x / train_um_per_px` when the image is finer than the training
   scale by more than `RESAMPLE_TRIGGER = 1.5`, else 1.0. The image is downscaled
   with `INTER_AREA` (sides at least `MIN_SIDE_PX = 64`), inferred, and every
   probability map is resized back to full resolution with linear interpolation.
   Coarser images are never upscaled. Without this, a 6144 x 4376 frame at 0.0096
   µm/px showed the network pores 3.7 times larger than it was trained on, took 6.6
   minutes and found one pore.
2. Channels. A 3-channel predictor (`n_channels >= 3`) gives `[pore, plate,
   tube]` directly. A 1-channel predictor gives the pore map only; if the profile
   names a region model, that model runs as a companion at its own training scale
   and supplies the plate and tube channels.
3. Tube (`choose_tube`, static): `learned_tube` and `learned_plate` are the
   0.5-thresholded channels cleaned by `clean_region_mask` (minimum 8 and 4 µm²).
   `find_tube_cell_ex` is anchored on the learned plate (or the pore cluster when
   there is none). Its wall cell is accepted only if it contains at least
   `WALL_CELL_MIN_PLATE_SHARE = 0.8` of the learned plate. Otherwise the tube is
   the convex hull of `learned_tube | learned_plate`; otherwise whatever the
   classical route returned.
4. Pores: `pores.pores_from_probability(pore_prob, tube_mask, cal,
   self.pore_params(params))` (Section 7.3). `pore_params` turns
   `merge_oversplit` off for 1-channel models and fills in `split_rule` from
   the profile key `pore_split` when the caller left it unset.
5. Plate: profile `"pore_hull"` (default) gives the convex hull of the pores
   clipped to the tube. Profile `"learned"` uses the plate channel; no bundled
   model does. Profile `"refined"` (Arya 1, Builder V2) runs the plate model the card names
   under `plate_model` on each tube (`ModelStrategy.refined_plate`,
   `ml.predictor.PlateRefiner`): a square crop around the tube, 1.25 times the
   longer side of its bounding box, is resampled to 320 px and given to the
   model as image, pore probability and tube mask. Its plate is thresholded at
   0.5, clipped to the tube, reduced to the part holding the most pore area,
   closed and filled. If that holds under half of the pore area the pore hull
   is used.
   With the profile key `"cut_edge": "trace"` (no bundled model has it) and
   `segmentation.follow_cut_edge` on, `ModelStrategy.hull_plate` hands the hull to
   `cut_edge.trace_cut_end`, which moves the end of a cut plate out to its real
   edge where open lumen lies behind it, takes open lumen that the hull spans
   out of the plate, and drops detections on the far side of that lumen
   (`cut_edge.find_cut_end`, `docs/ALGORITHMS.md` §7.9). In the
   analysis `ModelStrategy.hull_plate_and_tube` does this and also completes
   the tube: where a cut end was traced, the tube becomes the convex hull of
   tube, plate and the lumen behind the cut (`cut_edge.tube_with_lumen`), the
   pores are found again inside it (`strategy.cut_edge_pores` keeps those that
   join the plate) and the plate is drawn once more.
   After the plate is measured, `pipeline.find_plate_cut_edges` stores the
   stretches of its outline that border open lumen in `plate.cut_edges`
   (Arya 1, Builder V2 and `"cut_edge": "trace"` profiles with the option on; never
   Builder V1 or classical detection), and
   `compute_plate_reconstruction` passes them to `reconstruct_plate`. The
   window does the same after a plate or tube is redrawn
   (`MainWindow._refresh_cut_edges`).

6. Tube profile `"learned"` (Arya 1, Builder V2): instead of step 3,
   `learned_tube_instances` turns the region model's tube mask into one mask
   per tube (connected parts, holes filled; a part covering two plate regions
   of at least `MIN_PLATE_SEED_UM2 = 15` with `MIN_FIELD_PORES = 5` pores each
   is divided by `segmentation.split_region`). `_central_plate_tube` picks the
   one with the largest central plate region, unless the top pore field lies
   elsewhere and its hull is larger, in which case the mask holding at least
   half of that field is taken, and if none does `find_tube_cell(pre, cluster,
   ...)` builds the tube from the pores. A mask taken from the region model
   then goes through `segmentation.regular_tube(mask, cal,
   open_um=TUBE_SPUR_UM)` (`TUBE_SPUR_UM = 1.5`): an opening trims spurs and
   the convex hull of the largest remaining part is the tube, so the outline is
   never ragged. This profile is for a whole-frame region model; with a
   plate-sized tube mask it would under-size the tube.

7. Several tubes. `detect` is `evidence()` (the networks, returning an
   `Evidence` of `pre`, `pore_prob`, `plate_prob`, `tube_prob`) followed by
   `detect_from_evidence()` (geometry only). `find_tubes` returns the main tube
   and, when `single_tube` is off, the further tubes from `_further_tubes`: a
   pore field of at least five pores, outlined by the region model's tube mask
   or by a closed wall cell (then at least `MIN_WALL_CELL_PORE_AREA_UM2 = 5`),
   not touching the border and not overlapping a tube already listed. One
   `PlateDetection` is emitted per tube, and the pipeline numbers tubes and
   plates 1, 2, ... in that order. Classical detection always returns one tube.

A region model may have two channels. `region_channel_indices` reads
`output_channels` from its card and finds plate and tube by name ("Arya 1
tube" is `[plate, tube]`); without the field the layout is `[pore, plate, tube]`.

`pore_probability(gray_roi, cal)` and `pore_params(params)` are public so that the
redraw path (Section 12) runs exactly the same inference as the analysis.

ONNX sessions are cached per process in `_PREDICTORS` (keyed by resolved model
path) through `_load_predictor`, so redraws do not reload the network.

### 6.4 Model profiles

What a model does with its channels is declared in its card, not in code:

```json
"train_um_per_px": 0.0358,
"profile": {"regions": "Arya 1 tube", "plate": "refined", "plate_model": "Arya 1 plate",
            "tube": "learned", "pore_split": "waist"}
```

- `model_profile(path)` merges the card's `profile` over
  `DEFAULT_PROFILE = {"regions": "classical", "plate": "pore_hull", "tube": "wall_or_hull",
  "pore_split": "seeds", "cut_edge": "hull"}`. A browsed model with no card
  therefore behaves like Builder V1.
- `region_model_for(path)`, `plate_model_for(path)` and
  `large_pore_model_for(path)` resolve `regions`, `plate_model` and
  `large_pores.model` to a bundled model by name (hidden models included) or to
  a relative or absolute `.onnx` path.
- `"large_pores": {"model": ..., "min_diameter_px": 30}` (Builder V2) names a
  second pore network. `with_large_pores(pore_prob, run_img)` runs it on the
  image the first network was given and lays its connected parts of at least
  that diameter over the first map. It is called from `evidence()` and from
  `pore_probability()`, so an analysis and a redraw read the same map.
- A region model's card may hold `"max_frame_px"`. `region_run_factor(shape,
  cal)` then resamples a frame to `train_um_per_px` or, when its long side
  would exceed that many pixels, to the pixel size at which it is exactly that
  long. Without the key the model runs at `train_um_per_px` ("Arya 1 tube").
- `paths.bundled_models()` lists `phloemetry/models/*/model.onnx`, skipping cards
  with `"listed": false` unless `include_hidden=True`. A model's name is its
  folder name. The menu order is the card's `"menu_order"`, then the name, and
  the Analyze tab starts on the first model.
- A result stores the full path of its model. `paths.current_model_path` reads
  a path whose file is gone as the bundled model with the same folder name, so
  a result written by another copy of the app still finds its model.
  `model_profile` and `get_strategy` go through it. For models kept under other
  names, or no longer on the computer, `paths.model_aliases` reads the optional
  file `~/.phloemetry/models.json`: `names` maps a name to a bundled model,
  `profiles` gives the profile of a missing one, which an edit of its results
  asks for.

| Bundled model | Network | Profile | Menu |
|---|---|---|---|
| `Builder V1` | 1 channel, pore | `regions: classical` | listed, first |
| `Arya 1` | copy of Builder V1's weights | `regions: Arya 1 tube`, `plate: refined`, `plate_model: Arya 1 plate`, `tube: learned`, `pore_split: waist` | listed |
| `Arya 1 tube` | 2 channels, plate and tube, whole frame at 0.12 µm/px | none | hidden; serves Arya 1 |
| `Arya 1 plate` | 3 input channels (image, pore probability, tube mask) on a 320 px crop around one tube, 1 output channel, plate | none | hidden; serves Arya 1 |
| `Builder V2` | copy of Builder V1's weights | `regions: Builder V2 tube`, `plate: refined`, `plate_model: Builder V2 plate`, `tube: learned`, `pore_split: waist`, `large_pores: Builder V2 large pores, 30 px` | listed, last |
| `Builder V2 tube` | as `Arya 1 tube`, with `max_frame_px: 512`, also trained on tree phloem | none | hidden; serves Builder V2 |
| `Builder V2 plate` | as `Arya 1 plate`, also trained on tree phloem | none | hidden; serves Builder V2 |
| `Builder V2 large pores` | 1 channel, pore; four poolings (5.1 million weights) | none | hidden; serves Builder V2 |

## 7. Pore segmentation internals (`core/pores.py`)

### 7.1 `detect_dark_blob_mask` (classical candidates)

Two conditions on the CLAHE image, both required:

- black top-hat with an elliptical element sized to the maximum pore diameter,
  thresholded at `0.6 * Otsu` of the top-hat values inside the region (permissive,
  for faint pores);
- an adaptive Gaussian threshold (`THRESH_BINARY_INV`, block about half the
  maximum pore diameter, odd, at least 7 px). The window is about one pore wide so
  the bright inter-pore mesh stays above the local mean and keeps neighbouring
  pores apart.

Shadows that pass both are removed later by the depth filter.

### 7.2 `segment_pores_in_region` (classical instances)

The typical pore radius is the 75th percentile of the distance transform of the
candidate mask. Seeds are local minima of the smoothed CLAHE image
(`peak_local_max(-smoothed, min_distance = typical radius)`) that fall on
candidates. A watershed on the intensity surface grows each seed until it meets the
mesh, and each pore is the dark part of its basin. Then `filter_pores`.

### 7.3 `pores_from_probability` (model instances)

Foreground is `prob >= 0.5` inside the region. `params.split_rule` decides how a
blob of it becomes pores:

- `"waist"` (Arya 1, Builder V2): pinholes are filled (`_fill_pinholes`), then
  `split_at_waists` seeds one marker per summit of the log distance map that
  stands `log(1 / waist_ratio)` above its saddle, and a watershed on that map
  cuts the blob. A blob is cut only where it narrows to less than `waist_ratio`
  (0.5) of the narrower part's width. See `docs/ALGORITHMS.md` §7.6b.
- `"seeds"` or unset (Builder V1, browsed models): seeds are maxima of the
  Gaussian-smoothed probability (sigma `0.6 * typical radius`), at least one
  typical radius apart, and a watershed on the probability surface separates
  them. It cuts large and elongated pores in two.

Then `filter_pores(..., apply_depth=False, evidence=prob)`: the depth test is
skipped because the network already decided pore-ness.

### 7.4 `filter_pores` and `merge_oversplit_labels`

`filter_pores` first calls `merge_oversplit_labels` when `merge_oversplit` is on,
then applies the area bounds (upper bound at 1.5 times `max_area_um2` here; the
pipeline applies the exact bound and flags), solidity, and for the classical path
the depth test (the mean of a raw-image black top-hat over the pore must reach
`min_depth`; soft shadows are shallow, real holes deep), and relabels.

`merge_oversplit_labels(min_union_solidity=0.95, min_neck_ratio=0.75,
max_passes=3, evidence=None, min_boundary_evidence=0.5)` rejoins two adjacent
labels when their union is convex and has no waist: `_neck_ratio` samples the
distance transform of the union at 41 points along the centroid-to-centroid line
and divides the narrowest width by the smaller fragment's equivalent diameter.
With `evidence` it also requires the model's probability along the cut to stay at
least 0.5. The masks of a 1-channel model fuse real neighbours, so 1-channel
models skip the rule.

## 8. From masks to measurements (`core/measure.py`, `core/stats.py`)

- `measure_mask` and `measure_labels` wrap `skimage.measure.regionprops`. Area is
  the pixel count times `area_um2_per_px2`; perimeter is `perimeter_crofton` times
  `um_per_px`; equivalent diameter is `2*sqrt(area/pi)`. The polygon stored on
  each object is its largest external contour (OpenCV), used for drawing, editing
  and rasterizing training masks; measurements come from pixels, not from the
  polygon.
- `edge_touching` is true when the region's bounding box reaches the edge of the
  analysis region.
- `_filter_pore` in the pipeline: edge-touching (if `exclude_edge`), below
  `min_area_um2`, above `max_area_um2`, below `min_solidity`. "Below min area" is
  dropped entirely as noise; the other reasons keep the pore with `excluded=True`
  so the reviewer sees it.
- `compute_pore_stats` runs over included pores: count, mean, median, sample SD
  (ddof 1, 0 for n < 2), min, max, total, and the excluded count. Plate porosity is
  total included pore area divided by plate area.

## 9. Conductivity (`core/conductivity.py`)

```text
w_p   = rp^4 / (8 lp)               plain (Mullendore et al. 2010, eq. 2)
w_p   = rp^4 / (8 lp + 3 pi rp)     with the Sampson entrance term (Knoblauch et al. 2016, eq. A3)
k     = [ (sum w_p)^-1 + (r^4 / 8 l)^-1 ]^-1 * l / r^2         (um^2)
r^4   = (a / pi)^2                  from areas, no square roots
```

Pore radius comes from pore area and the sieve element radius `r` from plate area.

- `pore_conductance_weights(areas, lp, entrance_correction)` gives `w_p`.
- `sieve_tube_specific_conductivity(areas, plate_area, l, lp, entrance_correction)`
  returns `None` if any input is non-positive and `0.0` for a plate with no pores.
- `conductivity_from_plate_term(plate_term, plate_area, l)` is the second half,
  used by reconstruction and tilt, which build their own plate term.
- `pore_contribution_fractions` and `contribution_bands(fracs, top_pct, mid_pct)`
  rank pores by weight and cut the ranking by count into top, middle and bottom
  bands, returning each pore's band and each band's share of the plate term.

In the pipeline, `PRIMARY_ENTRANCE_CORRECTION = True`: `conductivity_k_um2`,
contribution shares, reconstruction and tilt all use the Sampson form;
`conductivity_k_plain_um2` and the `*_plain_*` fields of the two estimate records
carry the plain form.

## 10. Intact-plate estimate (`core/reconstruct.py`)

`reconstruct_plate(plate_polygon, tube_polygon, pores, image_shape, um_per_px, *,
element_length_um, plate_thickness_um, entrance_correction, force_partial=False)`:

1. The radial gap between plate and tube is sampled on `N_ANGULAR = 180` rays from
   the plate centre. The inset is the `INSET_QUANTILE = 0.40` quantile of the gap,
   so cut arcs (large gaps) do not set it. The intact plate is the tube eroded by
   the inset.
2. Gates, each returning `ok=False` with the reason in `notes`: plate area at least
   `MIN_PLATE_TUBE_COVERAGE = 0.55` of the tube (warning below 0.70), visible
   fraction at least `MIN_VISIBLE_FRACTION = 0.75`, gap uniformity at most
   `MAX_GAP_UNIFORMITY = 2.5` (provisional: only three non-spanning plates were
   available to set it). `MAX_INSET_RATIO = 0.25` is still computed but is reported
   only and is not a gate. `force_partial` (the reviewer's "cut away" toggle) skips
   coverage and uniformity and lowers the visible floor to
   `FORCED_MIN_VISIBLE_FRACTION = 0.25`.
3. Missing pores are not synthesized. The observed plate is divided into
   `N_RADIAL = 5` normalized-radius bands; per band, pore density and mean weight
   are measured, and `W_missing = sum(A_missing * density * mean_weight)`. k is
   recomputed from `W_observed + W_missing` on the intact area.

`reconstruct_from_intact` does the same with the reviewer's traced
`intact_polygon` as the geometry. `compute_plate_reconstruction` in the pipeline
runs whichever applies twice (Sampson and plain), and stores both k values and both
plate terms (`observed_weight`, `estimated_missing_weight` and their `_plain`
twins) so the tilt step can build on them.

## 11. Plate inclination (`core/tilt.py`)

A plate tilted by theta, with all its pores, is an affine compression by
`cos(theta)` along one direction, so its areas read too small by `cos(theta)`.
Reading `cos(theta)` from the pore axis ratio fails because sieve pores are
elongated even on flat plates, so the estimator works from orientations:

1. `pore_shapes` fits an ellipse (major, minor, angle) to each included pore. With
   fewer than `MIN_PORES = 25`, no estimate.
2. `axial_resultant` measures orientation clustering (mean resultant of
   `2*theta`). Below `MIN_R_OVER_NULL = 2.0` times the uniform expectation
   `sqrt(pi) / (2 sqrt(n))`, the plate is called square to the viewer.
3. `fit_compression` grid-searches `(c, phi)` (37 x 37, then a local 9 x 9
   refinement) for the compression whose removal makes the orientations most
   uniform. `outline_compression` gives the direction implied by the plate outline;
   disagreement beyond `MAX_ANGLE_DISAGREEMENT_DEG = 25` (tolerance widening as the
   outline becomes round, no check above ratio `OUTLINE_ROUND_LIMIT = 0.90`) adds a
   warning but does not block.
4. Zeroing: `cos(theta) = min(1, c_fit / intrinsic_compression)`, with
   `INTRINSIC_PORE_COMPRESSION = 0.79`, set on one species
   (overridden by `ConductivityParams.intrinsic_pore_ratio`). Above
   `MIN_CORRECTABLE_COS = 0.995` no correction is applied.
5. Bore occlusion: `lp * tan(theta) / median pore diameter` above
   `MAX_BORE_OFFSET_RATIO = 0.25` sets `severe_bore_occlusion`, and the corrected k
   is reported as a lower bound.

`compute_plate_tilt` then divides plate and pore areas by `cos(theta)`. If the
plate has an accepted reconstruction, it corrects that instead: the visible pores'
weights are recomputed from corrected areas exactly, the missing weight is scaled
by the same ratio, and k is rebuilt on the corrected intact area (`basis =
"reconstructed"`; otherwise `"measured"`).

## 12. Manual edits and re-detection

The canvas emits signals; `MainWindow` (in `ui/main_window.py`) turns them into
result edits and then calls `_recompute_and_refresh`, which marks the result
reviewed and runs `_recompute_derived` (stats, both k values, contributions,
reconstruction, tilt) before re-rendering.

- Redraw tube (`_set_tube`): `regions.detect_pores_in_region(gray_roi,
  polygon, cal, params)` re-detects pores inside the drawn outline. For the model
  path it calls `get_strategy(params).pore_probability(...)` and
  `pores_from_probability(..., strat.pore_params(params))`, i.e. the same
  inference, scale handling and merge rule as the analysis. The returned plate is
  the hull of the new pores clipped to the drawn tube, with a cut end traced as
  in the analysis but never past the drawn tube.
- Redraw plate (`_set_plate`): the polygon is clipped to the tube
  (`_clip_polygon_to_tube`), pores are re-detected inside it, and the drawn polygon
  is kept as the plate.
- Trace intact plate sets `plate.intact_polygon`; Cut away toggles
  `plate.partial` (both feed reconstruction).
- Pore tools: delete, toggle exclude, magic-wand add (flood fill from the
  clicked pixel), polygon add; added pores pass `_pore_location_ok` (inside a
  plate).
- Undo/redo: `_push_undo` snapshots a deep copy of the result before every
  edit (`_snapshot`), capped at 50; `undo`/`redo` swap snapshots and recompute.

Changing only the conductivity settings after an analysis
(`_on_conductivity_changed`) swaps `result.params.conductivity` and recomputes the
derived values without re-detecting anything and without marking the image
reviewed.

## 13. GUI architecture (`ui/`)

- `app.py` creates the `QApplication`, applies `theme.DARK_QSS` and shows
  `MainWindow`. `packaging/launcher.py` imports it as a package so relative imports
  work when frozen.
- `main_window.py`: a `QStackedWidget` with three pages (welcome, canvas,
  projects), a document tab bar (one tab per open image or project), a left tool
  rail, a top toolbar, and one right-hand dock holding the Analyze, Results and
  Annotations tabs (`widgets.ParamsPanel` + `CalibrationPanel`, `ResultsPanel`,
  `AnnotationQCPanel`). The dock width is the user's: content cannot resize it, and a
  drag is stored in prefs (`side_panel_width`).
- `canvas.py`: `MicrographCanvas`, a `QGraphicsView` whose scene coordinates are
  image pixels. `Tool` is the modal tool enum (view, zoom, scale bar, pore tools,
  adjust tube/plate/intact, draw and measure tools). Overlays are rebuilt in
  `render_overlays` as layers with show flags (tubes, plates, pores, labels,
  contributions, reconstruction, tilt). Region tracing uses the magnetic lasso in
  `livewire.py` (intelligent scissors on the image gradient).
- `ribbon.py`: the floating edit ribbon and the Save/Next ribbon share
  `_FloatingFrame` (drag by the grip, kept inside the canvas, not re-placed once
  moved), plus `ProgressRibbon` with its Cancel button.
- `worker.py`: `AnalysisWorker(QThread)` runs a job `job(emit)` off the GUI thread.
  `emit(percent, label)` becomes a queued `progress` signal; once `cancel()` is
  called, the next `emit` raises `Cancelled`. `Cancelled` derives from
  `BaseException` on purpose so a batch job's per-image `except Exception` cannot
  swallow it. Results that finished before the cancel stay saved.
- `sources.py`: `SourcePickerDialog` (files and folders for a project) and
  `CalibrationPromptDialog`, which shows each image of a batch that has no
  pixel-size metadata before anything is analyzed. The scale bar is drawn on
  that preview (`ScaleBarView`: drag to draw, wheel to zoom, right-drag to
  move, Shift to keep the line level) and its printed length typed beside it,
  or the pixel size is typed, or the image is left out; one answer can be
  applied to the images that follow. `calibrations()` and `skipped()` return
  the outcome to `MainWindow._resolve_batch_calibrations`.
- `widgets.ParamsPanel.params()` builds an `AnalysisParams` from the controls and
  `load_conductivity(cp)` loads one back; `ResultsPanel.set_result` renders the
  results table.

## 14. Projects and persistence (`core/project.py`, `core/appconfig.py`)

```text
<project>/
  project.json        name, schema_version, sources (files and folders)
  index.sqlite        images(sha1, path, width, height, calibration_json, updated_utc)
                      results(sha1, result_path, n_tubes, n_plates, n_pores, porosity,
                              created_utc, reviewed)
  annotations/        <stem>_result.json   the editable result (Section 2, rule 2)
  results/<stem>/     exports and overlays
  ground_truth/ masks/ images/ models/
```

`resolve_source_images` expands sources (folders contribute their top-level
images only, so `results/` overlays are never re-ingested). `Project.qc_items()`
drives the Annotations tab; `backfill_reviewed()` fills the `reviewed` column where
it is empty. `~/.phloemetry/projects.json` holds the known-project registry and
last image per project; `~/.phloemetry/prefs.json` holds UI preferences (band
colours, panel width), and the optional `models.json` the user's own model names
(Section 6.4). Tests must not write to the real registry.

## 15. Export (`core/export.py`) and the CLI (`cli.py`)

- `write_result_json` / `read_result_json`: the sidecar format.
- `pores_dataframe`, `plates_dataframe`, `tubes_dataframe`: one row per object.
  Plate rows carry both k forms, lp, l, band percentages and shares, the
  reconstruction and tilt fields with `tilt_basis`.
- `export_single_image_excel` / `export_project_excel`: a Summary sheet
  (`_image_summary`, one row per image, estimates blank when off and `n/a` when
  refused), per-image sheets, and a parameters sheet (`_params_dataframe`).
- CSV, PDF (`fpdf2`) and HTML (`jinja2`) variants, and `render_overlay` /
  `save_overlay_png` for annotated images.

CLI: `phloemetry info` (size, databar, calibration), `analyze` (files or folders
to an output folder; `--um-per-px`, `--model`), `annotate` (into a project),
`dataset` (training export, `--val`, `--include-excluded`), `train` (`--epochs`,
`--crop`, `--base`, `--multi-region`).

## 16. Machine learning (`ml/`, `core/dataset.py`)

- Network (`unet.py`): four-level U-Net, `base=32` (channels 32, 64, 128, 256),
  double 3 x 3 conv + BatchNorm + ReLU blocks, transposed-conv upsampling, a 1 x 1
  head with one independent sigmoid per output channel (pore, plate and tube
  overlap, so no softmax). Fully convolutional; inputs are padded to a multiple of
  16.
- Region network (`unet.ContextUNet`, `train.train_region_model`): four
  downsampling levels and a dilated bottleneck, base 16, outputs `[plate, tube]`.
  It is trained and run on the whole frame at 0.12 µm/px with the databar removed
  (dataset from `scripts/build_region_dataset.py`), where its receptive field is
  about 380 px. Whole-frame augmentation (rotation, scale, shift, mirror,
  contrast), per-channel Dice, whole-image validation, and a test list scored
  once and written to the card. CLI: `phloemetry train <dataset> --whole-frame`.
- Dataset (`dataset.export_training_dataset`): rasterizes reviewed results into
  per-channel masks (pore, plate, tube, and intact plate where traced), makes a
  deterministic train/val split by image, and with `target_um_per_px` resamples
  every image and mask to one pixel size so training and inference geometry match.
- Training (`train.train_model`): random crops (256 px) with flips and 90°
  rotations applied identically to image and masks, Adam (lr 1e-3), loss = BCE with
  logits + soft Dice, best validation Dice checkpoint, MPS on Apple silicon. Export
  to ONNX on CPU and write `model_card.json` (channels, Dice per channel, splits,
  `train_um_per_px`). Add a `profile` to the card by hand to change how the app uses
  the model.
- Inference (`predictor.OnnxPredictor`): input `(1, 1, H, W)` float32 in
  [0, 1]; outputs passed through a sigmoid if they look like logits. Frames larger
  than 1,024 px run in 1,024-px tiles with 64-px overlap, overlapping predictions
  averaged. `n_channels` comes from the model's declared output shape. Environment
  variable `PHLOEMETRY_ORT_THREADS` caps intra-op threads and disables the memory
  arena, for running several analyses side by side.

## 17. Tests

`QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest -q`. Most tests use the
synthetic plates in `tests/fixtures/synthetic.py` and injected predictors, so they
run without ONNX files or micrographs. `test_real_samples.py` uses the bundled
models and sample images when present. Headless GUI tests need
`QApplication.processEvents()` after a worker finishes, because cross-thread
signals are queued. `QMessageBox.buttons()` is ordered by role, not by insertion;
pick buttons by identity or text in tests.

## 18. Packaging

`pyinstaller packaging/phloemetry.spec --noconfirm --distpath dist/vX.Y.Z --workpath
build/vX.Y.Z` builds a windowed app that bundles `phloemetry/models` and
`phloemetry/resources` under the `phloemetry/` prefix (found through `paths.resource`
and `sys._MEIPASS`) and ONNX Runtime's dynamic libraries; torch is excluded. The
bundle identifier is `org.phloemetry.app` and the version comes from
`phloemetry/version.py`. For distribution on macOS, every Mach-O inside the app
(about 465), then the 16 frameworks, then the app must be signed inner-to-outer with
a Developer ID, hardened runtime and a secure timestamp, then notarized and stapled;
no entitlements are needed. `codesign --deep` is not sufficient. The recipe is in
[SIGNING.md](SIGNING.md). Windows builds must be made on Windows.

## 19. Extending it

- A new detector: subclass `DetectionStrategy`, return `DetectionOutput` with
  tube, plate and label arrays, and branch in `get_strategy`. Containment, filtering,
  measurement, k and the estimates come for free.
- A new model: train with `phloemetry train` (or `--multi-region`), drop the
  folder under `phloemetry/models/<name>/`, and set `train_um_per_px` and `profile`
  in its card. No code change is needed to list it or to give it a region
  companion.
- A new parameter: add a field with a default to the right params model, read
  it where it is used, add a control in `ParamsPanel` and wire it in both
  `params()` and the matching `load_*`. It is exported automatically on the
  parameters sheet.
- A new result field: add it with a default to the result model, compute it in
  the pipeline (and in `_recompute_derived` if edits change it), and add the column
  in `export.py`. Sidecars without the field load with the default.

## 20. Known sharp edges

- With Arya 1 and Builder V2 the tube depends on the regions their tube model
  predicts; where its mask misses the pore field the tube is built from the pores by the
  classical route, and where it marks a neighbouring cell the reviewer must
  redraw the tube.
- No model in the menu follows the edge of a cut plate on a hull plate or
  completes the tube of a cut plate (`"cut_edge": "trace"`). The code is there
  for custom models and is tested.
- One tube per image is the default. A frame with two plate-bearing tubes can
  then give the neighbour; "Detect every sieve tube in the frame"
  reports both. Two adjacent tubes under one tube region and one plate region
  of the region model stay merged, further tubes cut by the image
  border are not reported, and classical mode ignores the option.
- Every automatic tube outline is convex (`regular_tube` on the learned route).
  A tube that is really concave is filled in and has to
  be redrawn with the Tube tool, which keeps whatever shape is drawn.
- A result can hold several tubes. The Results panel, the exports and the main
  window's edits go through `tube_views` and the helpers beside it; code that
  reports a per-tube figure should do the same, since k must not be added
  across tubes.
- `intrinsic_pore_ratio` was set on one species only. For another species
  it must be re-derived from that species' face-on plates (fit compression with
  `intrinsic_compression=1.0` on a few flat plates and take the median).
- k is only as good as the user's `l` and `lp`; the schema defaults are 0, which
  disables k rather than inventing a value.
- Very large frames with a coarse pixel size (overviews and tile sets, above about
  0.12 µm/px) are not plate micrographs; batch scripts should skip them rather than send them through the pipeline.
