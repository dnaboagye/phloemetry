# Changelog

## 0.3.4

### Changed
- **Desmond_unet_v2 and v3 no longer cut large or elongated pores in two.** The
  model route seeded one marker per maximum of the pore probability, spaced by
  a radius estimate that came out at about half the real pore radius. The
  probability is flat inside a pore, so a pore with room for two seeds got two
  and was cut straight across. v2 and v3 now cut a blob of the pore mask only
  where it pinches to less than half the width of the narrower part
  (`pores.split_at_waists`), and fill pinholes left by bright specks first. On
  76 hand-reviewed images (9,532 pores) the pores cut in two went from 509
  (5.3 %) to 105 (1.1 %), with false merges going from 8 to 11. On the 30
  locked test images they went from 119 to 29, false merges from 29 to 30.
  Images whose pore count was off by more than 10 % went from 22 to 9 of the
  76. Pore counts and mean pore areas from v2 and v3 will differ from 0.3.3 on
  plates with large or elongated pores. Details in `docs/ALGORITHMS.md` §7.6b.
- **Model profile key `pore_split`** (`"seeds"` or `"waist"`). Desmond_unet_v1
  and models without a card keep `"seeds"`, the 0.2.0 rule, so v1 results do
  not change. `PoreParams.split_rule` overrides the profile and
  `PoreParams.waist_ratio` (default 0.5) sets how deep a waist must be.
- The tooltip of "Split threshold" in the Analysis tab now says that it applies
  to classical detection only. It never affected model runs.

## 0.3.3

### Added
- **Desmond_unet_v3: the sieve tube from a whole-frame region model.** v3 is
  v1's pore network with a new hidden companion, Desmond_unet_v3.1, which
  predicts plate and tube from the whole micrograph resampled to 0.12 µm/px
  (databar removed). The v2.1 region network judged each pixel from a 92 px
  (3.3 µm) window and marked little beyond the porous plate, so its tubes came
  out under-sized, or spanned two tubes when two plates were in view. v3.1 sees
  about 46 µm around each pixel. On 30 reviewed images held out of training and
  model selection, run through the full pipeline, tube IoU went from 0.776 mean
  / 0.816 median (v2) to 0.844 / 0.900 (v3), tubes at IoU 0.9 or above from 5
  to 15, and tubes within 10 % of the reviewed area from 23 % to 63 %. v2 and
  v1 are unchanged and still selectable.
- **Model profile key `tube`.** `"learned"` takes the region model's tube
  channel as the tube, keeping the connected part that holds at least half of
  the chosen pore field; if no part does, the tube is built from the pore field
  by the classical route, so a region mask on the wrong cell is never borrowed.
  The default, `"wall_or_hull"`, is the 0.3.0 rule that v2 uses.
- **Region models name their channels.** A region model's card lists
  `output_channels` (v3.1: `["plate", "tube"]`) and the channels are looked up
  by name; a card without the field is read as `[pore, plate, tube]`.
- **`phloemetry train --whole-frame`** trains a plate and tube network on whole
  frames (`ml.train.train_region_model`, network `ml.unet.ContextUNet`).
  Validation scores whole images, the Dice loss is averaged per channel, and a
  `test` list in `splits.json` is scored once after training and written to the
  card. `scripts/build_v31_dataset.py` builds the dataset and the split.

- **Several sieve tubes in one image.** "Detect every sieve tube in the frame"
  (Analysis tab, model mode, off by default) reports every tube that shows a
  sieve plate and lies wholly inside the frame, each with its own plate, pores
  and conductivity. A further tube needs a pore field of its own and an outline
  from a second source: the region model's tube mask, or a closed bright-wall
  cell around a field with at least 5 µm² of pore area. On the 147 reviewed
  images this added a second tube to 8 images and never a third. Checked by
  eye, 7 of the 8 are sieve tubes with a plate (2 of those outlined only in
  part) and 1 is uncertain. The schema is unchanged: tubes, plates and pores
  were already lists linked by id.
- **Editing with several tubes.** A tube drawn with the Tube tool replaces the
  tube it overlaps and is added as a new tube when it overlaps none (with one
  tube per image it replaces the tube, as before). Tubes cannot overlap. A
  redrawn tube or plate re-detects only that tube's plate and pores. Right-click
  inside a tube to delete it with its plate and pores, or to mark its plate as
  cut away; the ribbon's "Cut away" acts on the tube last edited. With several
  tubes the image shows "Tube 1", "Tube 2", and the Results panel and pore
  table say which tube each figure belongs to.
- **Exports per tube.** An image with several tubes gives one summary row per
  tube, with a "Sieve Tube" column after ImageID (`tube_id` in the batch
  table), and conductivity is never added across tubes. The column appears
  only when an exported image holds several tubes, so single-tube exports keep
  their layout. `core/tubes.py` holds the per-tube bookkeeping.

- **Check for updates.** Help > "Check for updates…" asks GitHub for the latest
  published release and compares it with the running version. If a newer one
  exists, a dialog names it, shows the release notes and offers Download (the
  installer for this computer opens in the web browser: the arm64 or x86_64
  disk image on a Mac, the zip on Windows), What's new, Skip this version or
  Later. The same check runs by itself at most once a day at start-up, says
  nothing unless there is a newer release, and can be switched off with Help >
  "Check for updates automatically". Phloemetry does not download or install
  anything itself. The request carries nothing about the user or their images.
  `core/updates.py`; `certifi` is now a GUI dependency and is bundled, so HTTPS
  works inside the packaged app.

### Changed
- **v3 tube outlines are smooth.** The region model's tube mask is no longer
  passed on as drawn. Parts thinner than 3 µm (spurs through a gap in the wall)
  are trimmed and the outline is the convex hull of what remains
  (`segmentation.regular_tube`). Of 147 reviewed tube outlines, 139 fill at
  least 97 % of their own convex hull (median 99.5 %), while the raw masks went
  as low as 69 %. Every v3 tube on the reviewed set now fills at least 98.9 % of
  its hull. On the 30 locked test images, through the full pipeline, v3 went
  from 0.844 mean / 0.900 median tube IoU to 0.850 / 0.911, tubes at 0.9 or
  above from 15 to 19, tube area within 10 % from 63 % to 70 % and median
  boundary error from 0.60 to 0.52 µm (v2: 0.776 / 0.816, 5, 23 %, 1.02 µm).
  The spur width and the choice of the hull over a contour low-pass were made
  with the test images in view, so read the test gain of this step as slightly
  optimistic. A tube that really is concave (8 of 147 reviewed tubes fill less
  than 97 % of their hull) comes out filled in and needs the Tube tool.
- **v3 tube selection.** Two changes, both in one-tube mode as well. A tube mask
  that covers two plates of the region model (each at least 15 µm² with five
  pores) is divided between them along the brightest line between the plates.
  And the main tube is the one whose plate is the largest central plate,
  comparing the region model's plate areas with the convex hull of the top pore
  field, instead of always following the top pore field. Over the 147 reviewed
  images these two changed 7 tubes and made none worse (mean IoU 0.878 to
  0.895, images below 0.5 from 5 to 2). Six of the seven are training images
  and one is a validation image; no test image changed. With the smoothing
  above the mean over the 147 is 0.900. v1, v2 and classical detection are
  unchanged.

- **The build workflow signs the Windows executable.** On a tag push or a
  manual run, `Phloemetry.exe` is signed with Azure Artifact Signing before it
  is zipped, once the repository's `release` environment is configured
  (`docs/SIGNING.md`). Branch and pull-request builds are unsigned, as is every
  build until the environment is configured. The macOS disk images are still
  signed by hand.

### Known limits
- **The update check needs public releases.** The app asks GitHub without
  signing in, so it only sees releases of a repository anyone can read (see
  `docs/PACKAGING.md`, "Update check"). It offers a release only once that
  release is published with its installers attached.
- With one tube per image, a frame with two plate-bearing tubes can still give
  the neighbour (`SP24SP P1S1 2m_2004`: the labelled tube is reported as tube 2,
  IoU 0.76, only with every-tube detection on).
- Two adjacent tubes that the region model covers with one tube region and one
  plate region stay merged (`S-G C_068`, IoU 0.58). Brightness cannot separate
  them: on the reviewed set the pore-free parts of a single plate are as bright
  as a cell wall.
- Tubes cut by the image border are not reported as further tubes, and
  every-tube detection does nothing in classical mode.
- The 5 µm² pore-area threshold for wall-cell tubes was set on the same 147
  images it is reported on.
- v3 was worse than v2 on the four callose-series test images, which v2.1 had
  trained on.

## 0.3.1

### Fixed
- **Tilt estimator zeroed on flat plates.** The affine fit removed *any*
  uniform pore compression, including the elongation morning-glory pores have
  when the plate is face-on: on five reviewer-flat plates (SP24 P1S1 4m 1024,
  1027, 2005, 2006, 2002) it read 28–43° of tilt, and the survey of 6,241
  micrographs called 84 % of plates tilted. The fitted compression is now
  divided by the flat-plate value (0.79, the median of those five) before the
  angle is read, so only compression beyond a flat plate counts as tilt. The
  value is a conductivity setting (*Flat-plate pore axis ratio*; 1.0 restores
  the old behaviour) since it is a property of the material.

## 0.3.0

First release of the 0.3 line. The 0.3.1–0.3.5 entries below were internal
builds that were never released; everything in them ships here.

### Changed
- **Desmond_unet_v2 is the bundle to use.** It is v1's pore network with the
  multi-region model (v2.1) run alongside for the sieve tube (closed bright-wall
  cell containing the learned plate, else the hull of learned tube and plate),
  the plate as the **convex hull of the pores clipped to the tube** — the shape
  the Adjust Tube route always produced and the reviewed plates match — plus the
  tilt correction and cut-away reconstruction. What a model does with its
  channels is now declared in its `model_card.json` (`"profile"`); v2.1 ships
  hidden (`"listed": false`) and only serves v2. On PTRC 1026 v2 finds the
  reviewed 105 pores and the reviewed tube (IoU 1.00) with a reconstruction at
  85 % visible.
- **Desmond_unet_v1 behaves as it did in 0.2.0**: learned pores, classical
  tube, plate from the pores. No companion.
- **Containment is enforced for every detector**: the plate lies inside the
  tube, and a pore centred outside the plate is excluded (`outside plate`).
- **k is always reported both ways.** The Sampson entrance switch is gone from
  the conductivity settings; Results shows *With Sampson Entrance* and
  *Without Sampson Entrance* under *Sieve-tube specific conductivity*, then
  plain `label: value` lines (lp, l, the three bands, estimated intact k and
  plate area, tilt-corrected k, plate angle and area). Estimates use the form
  with the entrance term. Exports carry `conductivity_k_um2` (with the term)
  and `conductivity_k_without_entrance_um2`.
- **Contribution bands** read *Top band · value · colour*; "by pore count" is
  the tooltip on *Show each pore's contribution to k*.
- **Side panel width is yours.** It opens at 380 px and no longer widens or
  narrows with its text; drag the splitter and the width is remembered
  (`side_panel_width` in prefs).
- **Tube and plate redraws select pores exactly as the analysis does.** The
  redraw route ran the model at native resolution and without the model's
  merge rule, so on fine images it was a different, poorer detector and the
  hull plate that followed was wrong. Both routes now share
  `ModelStrategy.pore_probability` (training-scale resampling) and
  `pore_params`; the ONNX session is cached, so a redraw no longer reloads the
  network. On PTRC 1026 a tube redraw reproduces the analysis: 105 pores,
  plate 420.2 µm².
- **Results tab** is a sectioned label/value table (Sieve tube, Sieve plate,
  Sieve-tube specific conductivity, Estimated intact plate, Tilt correction,
  Pores). The two Sampson lines and every estimate carry a fixed colour code:
  label in the default top-band orange, value in the default middle-band amber.
- **Hand tool** has a proper open-hand glyph.
- **Tilt correction builds on the intact-plate estimate** when reconstruction
  is on and accepted: the corrected area is the intact area un-foreshortened
  and the corrected k includes the estimated missing conductance (tilted
  plates are the ones most often cut through). The tilt record and export
  carry `tilt_basis` = `measured` / `reconstructed`.
- **Save / Next ribbon floats** like the edit ribbon: drag it by its grip out
  of the way; either ribbon can be moved mid-trace without disturbing the
  tool, and a moved ribbon stays where it was put.
- **Estimates report both k forms** too: the intact-plate and tilt-corrected
  k are given with and without the Sampson entrance term, in Results and in
  the export (`…_without_entrance_um2` columns).
- **Export** gains lp, l, the band percentages and shares, the intact-plate
  and tilt estimates (and their basis) on the Summary sheet and per plate.
- Results labels: *Sieve-tube specific conductivity (k)*, *Sieve Plate
  Thickness (lp)*, *Sieve Element Length (l)*, *Top 15% Pore contribution to
  'k'* (and Middle / Bottom).
- **Edit ribbon**: every tool now carries its name under its glyph (Delete,
  Exclude, Wand, Outline, Tube, Plate, Intact, Cut away), the region tools have
  drawn glyphs instead of tiny words, and the intact-plate tool no longer shows
  the plate tool's icon. Calibration reads "Calibration: 0.0358 µm/px — from
  FEI/Thermo metadata" instead of the raw source key.

## 0.3.5

### Added
- **Trace intact plate** tool and **Plate is cut away** toggle. From a partial
  plate, geometry cannot tell a large cutaway from a small plate in an oblique
  tube, so the reconstruction gates refused genuine cutaways (PTRC 1026: plate
  49% of the tube, floor 55%). The toggle skips those gates and lowers the
  visible floor, flagging the estimate low-confidence; the tool records the
  reviewer's intact outline, which then supplies the geometry directly, with
  only the missing pore conductance estimated. The measured plate is untouched.
  The outline is exported as the `plate_intact` training label, which is what a
  reconstruction model needs and no existing annotation supplies.

### Fixed
- **Pores split in two by the watershed are rejoined.** Reviewed pairs such as
  45/52 and 53/58 on PTRC 1026 share a signature: the union of the fragments is
  still convex (solidity 0.97 to 0.99) with no waist between them (the narrowest
  width along the centroid line is 85 to 91% of the pore diameter), where real
  touching pores pinch to 24 to 39%. Adjacent labels meeting both tests are
  rejoined after every detector. Scored on the full pipeline against 4,019
  reviewed pores: for **v2.1**, the model 1026 was analysed with, over-split
  pores fall from 655 to 420 and correctly matched pores rise from 2,666 to 2,871
  (+205) for 30 more false merges; for classical, 125 to 81 for 4 more. **v1 is
  left as it was**: its masks fuse real neighbours across thin walls, so its
  cuts are mostly right (31 over-splits in 4,019) and the rule undid 42 correct
  splits for 19 fixes; neither the image brightness nor the model's probability
  along the cut separates its cases, so the merge is skipped for pore-only
  models rather than mis-gated. `PoreParams.merge_oversplit` switches it off.
- **Sieve tube outlines.** Classical found the tube right on a quarter of the
  reviewed PTRC plates and half-size on the rest (median IoU 0.465, area 0.55×
  the true tube); v2.1's raw tube had the size but a ragged shape (0.354). The
  tube is now the closed bright-wall cell when one contains the learned plate,
  otherwise the convex hull of the learned tube and plate: median IoU 0.706,
  three plates under 0.5 instead of twelve, and `Overhead_8` from 0.00 to 1.00.
  A pore-only model (v1) now borrows the plate and tube channels from the
  bundled multi-region model, so v1's pores come with the same outlines and the
  manual tube redraw is no longer the routine.

## 0.3.4 (unreleased)

### Fixed
- **The model ran at native resolution on frames far finer than it was trained
  on.** A 6144 × 4376 frame at 0.0096 µm/px shows pores ~110 px wide where the
  network expects ~30; it took 6.6 minutes and found one pore. The model card now
  records the training pixel size (0.0358 µm/px), and inference downsamples
  finer images to it and upsamples the probability maps back. The same frame
  returns 81 pores. This, with the previously invisible progress panel, is what
  made a folder containing such frames look like "only 8 of 36 analyzed": every
  image in that folder carries calibration metadata and every one analyzes.
- **A batch launched from the project picker ran with whatever the analysis
  panel happened to hold**, before the panel was even on screen. Creating a
  project or adding images now lands in the working window on the Analyze tab,
  with the button reading "Analyze N image(s) into <project>"; the run starts
  when it is pressed. Opening an image or leaving the project drops the pending
  batch.
- **Compute conductivity ticked with sieve element length at 0** produced a
  batch with no k and no explanation. The launch now asks: go back and enter it,
  or continue without k.
- **The contribution-band percentage cell** hid its digits under the left
  border at 64 px; it is 88 px and reads "15 % [swatch] Top band", value first.
- Batch jobs decoded each image twice (once to analyze, once for the hash and
  dimensions the result already carried). On 27 MB frames the second decode cost
  as much as the first.
- `Cancelled` is a `BaseException`, so a job that wraps each image in
  `except Exception` cannot log a stop as a failure and run on.

### Added
- **Desmond_unet_v2.1 is built in** beside v1, selectable under *Mode of
  Analysis → Model*. A three-channel (pore, plate, tube) model retrained on 71
  reviewed images from four projects, deduplicated by image hash and resampled to
  0.0358 µm/px. Validation Dice: plate 0.924 (v2: 0.785), tube 0.811 (0.786),
  pore 0.834 (0.909). On PTRC plates it lifts tube and plate IoU by 0.2 to 0.7
  over v1's classical outlines, and partial-plate reconstruction, which is
  computed from those outlines, accepts plates v1 had refused. Its pore channel
  over-detects relative to v1; v1 remains the better pore detector on its own
  kind of material.
- **Training sets can be resampled to one pixel size** (`export_training_dataset
  (..., target_um_per_px=)`), and the trainer writes that scale into the model
  card, which inference reads. Mixed-scale sets showed the network the same pore
  at 2.8× different sizes.
- `scripts/build_v21_dataset.py` records how the v2.1 set was assembled.

### Changed
- **Document tabs behave like an editor's.** They start at the left and grow
  rightward (the platform style had been centring them), can be dragged into a
  different order, and carry a close × that brightens on hover. Closing or
  switching away from an image with unsaved corrections asks first: save to the
  project (or export, for a single image), don't save, or cancel; cancelling
  leaves the tab and the selection exactly as they were.

## 0.3.3 (unreleased)

### Fixed
- **Batches no longer fail silently on images without calibration metadata.** A
  36-image folder in which 28 files carried no pixel size analyzed 8 and dropped
  the rest into the failure list. A header-only probe now finds those images
  before the worker starts, and the app asks once how to calibrate them: enter
  the pixel size, or draw the scale bar on each (the image opens on the canvas
  and the batch continues when the bar is drawn), with the option to apply one
  answer to every affected image, or to skip them. The metadata route is not
  offered, since the prompt only appears when there is none. Applies to
  analyzing into a project, batch export, and Restart.
- **The progress panel showed nothing when a batch was started from the start
  screen or the Projects page.** It was a child of the image canvas, which those
  pages hide, so the run looked stalled. It now sits over the page stack and
  shows on every page.

### Added
- **Starting a project asks for the images.** Name, location, and then a picker
  that takes any mix of individual images and folders in one place, showing how
  many images that resolves to; the analysis begins as soon as the project is
  created. Previously a new project sat empty until the user found the separate
  menu command. *Analyze images into a project* uses the same picker, and a new
  *Projects → Add images or folders to project…* extends a project at any time.
  Sources are recorded in `project.json`. Images the project has already analyzed
  are skipped rather than overwritten, so adding an overlapping folder never
  discards reviewed corrections; Restart remains the explicit way to redo.
- **Cancel on every analysis.** The progress panel has a Cancel button. Stopping
  is cooperative, at the job's next checkpoint (the next image in a batch, the
  next phase in a single analysis), and the button says "Cancelling…" until then
  rather than pretending the stop was instant. Results saved before the stop are
  kept and the message says how many finished.

### Changed
- A manually entered calibration no longer silently overrides the embedded pixel
  size of every image in a batch. Folders routinely mix magnifications (three in
  one eight-image test folder), so one override was wrong for most of them. The
  embedded value is used where it exists; a manual value is offered as the
  default in the prompt for images that have none.

## 0.3.2 (unreleased)

### Fixed
- **Partial-plate reconstruction was refusing plates it handles well.** The gate
  used the plate-to-tube gap, expressed as a ratio with the smallest gap in the
  denominator, which explodes toward infinity as the plate approaches the tube
  wall. On a project where plates hug their tubes it refused nearly everything,
  including plates with an obvious bite missing that reconstruct to within 1%.

  Four candidate statistics were tried against ground truth (gap ratio, gap
  spread, perimeter contact, reconstruction overshoot) and none separated the
  cases that reconstruct accurately from those that do not. **Plate-to-tube area
  coverage does**, cleanly: across 27 reviewed plates from two projects, cut 20%
  away at six angles, everything at 0.73 coverage or above reconstructed to
  within 12% and everything at 0.68 or below was off by +16% to +75%. Because the
  visible-fraction floor caps how much can be missing, the observed coverage
  inherits that separation. Reconstruction now refuses below 0.55 coverage and
  warns between 0.55 and 0.70.
- **Angled-plate correction was refusing plates that are visibly tilted.** It
  required the plate outline to corroborate the pore estimate in both direction
  and magnitude. The magnitude comparison is invalid: a plate is not a circle in
  its own plane, so its projected axis ratio mixes tilt with intrinsic shape (a
  plate with no pore signal at all still measured 0.64). And a near-round outline
  has no meaningful major axis to compare directions against. The outline is now
  used for direction only, with a tolerance that widens as it approaches round,
  and a mismatch warns instead of refusing. On the affected project this accepts
  the plates the microscopist identified as tilted, at 43 to 60 degrees.
- **Opening a single image no longer hijacks the open project.** The project
  stayed attached, so the resume point written on load pointed the project at an
  unrelated image and reopening the project landed on it.

### Added
- **Open-document tabs** beneath the action bar, one per open project and per
  single image, so moving between them is a click. A tab stores only what is
  needed to reopen, so switching runs the same open path rather than caching
  images and results in memory. A project tab shows which of its images is open.

### Changed
- **Contribution bands are one row each**: the colour swatch, a narrow cell for
  the share, and the band name, so the control is its own legend. The bottom band
  is filled in from the other two rather than asked for, and the middle clamps so
  the three always partition the pores. Its colour is selectable like the others.
- **Removed the hover descriptions** from the conductivity controls. The labels
  say enough.

## 0.3.1

### Fixed
- **Adjusting the sieve plate now re-detects the pores inside it.** Adjusting the
  tube already re-ran the plate and the pores; the plate did not follow suit, it
  only dropped pores whose centroid fell outside the new boundary. That left the
  pores inside stale and could never find pores in a region the old plate had
  excluded. On a test plate shrunk to 42% of its area, filtering kept 56 pores
  where re-detection finds 95. The order is now consistent: a new **tube** re-runs
  the plate and the pores, a new **plate** re-runs the pores.

### Added
- **Conductivity features apply when toggled after an analysis**, not only during
  the initial run. Reviewing a project image and switching on conductivity, the
  contribution bands, partial-plate reconstruction or the angled-plate correction
  now recomputes them on the image already open. Detection is not re-run and no
  measurement changes, only the quantities derived from them, so this does not
  count as review. Changes are debounced, since a spin box emits per keystroke and
  reconstruction costs about 100 ms per plate.
- **The panel adopts the settings a saved result was computed with** when an image
  is opened. Previously it kept the previous image's values, so an image analysed
  at one sieve element length displayed another's, and the first toggle silently
  rewrote the record.
- **Choosable colours for the contribution bands**, which double as the legend:
  each row shows the swatch actually drawn on the image beside what it means
  ("Top 15% of pores"), tracks the band cut points as they change, and opens a
  colour picker when clicked. Stored as a user preference in `~/.phloemetry`,
  never in an analysis record, so a colour choice can never read as something that
  affected a measurement.
- **Exported annotated images now include whichever optional layers are on
  screen.** `save_overlay_png` was discarding them, so an exported figure showed
  only the base outlines regardless of what had been reviewed.

## 0.3.0

### Added
- **Pore entrance resistance (Sampson term)**, a checkbox under the conductivity
  settings. Each pore then contributes `rp⁴/(8·lp + 3π·rp)` instead of
  `rp⁴/(8·lp)`, matching Knoblauch et al. (2016) *eLife* 5:e15341 eq. A3 rather
  than Mullendore et al. (2010) eq. 2 as printed. Off by default, so existing
  results keep their meaning. Checked against the *Ipomoea nil* geometry in the
  2016 paper's own source data: the default form returns about 1.31x that paper's
  reported conductivity, the corrected form about 0.84x. The choice is recorded
  in the analysis parameters, named beside k in the results panel, and written to
  the audit sheet of every export, because values computed the two ways are not
  comparable.
- **Per-pore contribution to k**, a toggle under the conductivity settings
  (available once k is computed). Colours each pore by its share of the plate's
  conductance, as translucent fills that sit under the annotations rather than
  replacing them. Pores are banded by *count*: the top 15%, the next 60% and the
  remaining 25%, all three cut points adjustable. Since conductance goes as the
  square of pore area, a handful of pores usually carries most of it; on eight
  reviewed plates the top band carried 30% to 40% of k and the bottom quarter of
  pores carried under 5%. The banding also surfaces merged-pore segmentation
  errors, which move k far more than they move porosity. Exports gained
  `k_contribution_pct` and `k_contribution_band` per pore, and the three band
  shares per plate.
- **Conductivity settings in the export audit sheet.** `l`, `lp`, the entrance
  correction and the formula name were not recorded anywhere in exports before.
- **Conductivity per plate in the plate export.** `conductivity_k_um2` was
  computed and displayed but never written to the plates table.

- **Partial plate reconstruction**, a checkbox under the conductivity settings.
  Plates cut through during sectioning, or with their margin hidden by an
  overhanging sidewall, get their intact area and k estimated from how closely the
  plate approaches the sieve tube wall, plus a radial model of the pore population
  that was measured. Automates the manual estimate Mullendore et al. (2010)
  describe in their Figure 3A caption. The missing pores are *not* synthesised:
  what k needs is one aggregate, the summed pore conductance weight, and
  estimating it directly avoids both the marginal-pore bias and the variance a
  stochastic sprinkle would carry. Estimates never replace measurements; they
  appear in their own columns beside them, with the visible fraction and any
  refusal reason, and unmeasurable quantities are written as null. Refused when
  less than 75% of the plate is visible or the plate does not span the tube.
  Thresholds were calibrated by cutting known fractions from complete reviewed
  plates and measuring the error, not chosen: see `docs/ALGORITHMS.md` §7.3 and
  `scripts/validate_reconstruction.py`.
- **Angled plate correction**, a checkbox under the conductivity settings.
  Estimates how far a plate is tilted out of the viewing plane and undoes the
  foreshortening of its areas. The textbook estimator (read `cos θ` off the pore
  axis ratio) does not work here: measured across eight reviewed plates, pores are
  intrinsically elongated with a median axis ratio of 0.49 to 0.69 even when the
  plate is square on, so that method would claim every plate is tilted ~50°.
  Instead the angle is found as the affine compression whose removal makes pore
  *orientations* most uniform, which needs pores to be randomly oriented but not
  round, then cross-checked against the plate outline; both must agree, since
  intrinsically aligned pores otherwise mimic tilt. Compound plates are treated as
  one surface with one angle, dividing bars included in the plate area. Where the
  plate is thick relative to its pores, part of each aperture is hidden before it
  is measured, so the corrected k is flagged as a lower bound; that threshold
  scales with the entered `lp`. Measured areas are never altered; the correction
  is reported alongside. See `docs/ALGORITHMS.md` §7.4.
- **Overlays for every estimate**, each separately toggleable and each purely a
  view. The estimated intact plate is drawn as a dashed outline with the missing
  region shaded and the measured percentage labelled; an angled plate gets its
  hinge, its foreshortening direction, the measured angle, and a face-on outline.
  Estimated geometry is magenta throughout, distinct from the measured tube, plate
  and pore colours, and dashed where measured outlines are solid. Both render in
  exported images as well as on screen.

### Changed
- **`lp` now defaults to 0.19 µm and the Sampson entrance term is on**, in the app.
  Sub-micron plate thickness is what has actually been measured (0.39 µm in
  *Phyllostachys*, Mullendore et al. 2010); the 1.0 µm from Knoblauch et al. (2016)
  is an assumed constant in that paper's source data. At sub-micron `lp` the
  entrance term is the larger part of the per-pore denominator, so omitting it
  overstates the plate term about 3.5-fold. Schema defaults are unchanged, so a
  result recorded before these settings existed still reads back with the
  convention it was computed under.
- **Re-analysing inside a project now asks its scope**: this image only, or all
  analysed images with the current settings. Settings are usually changed because
  the first pass used the wrong ones, and silently re-running only the open image
  left a project half analysed one way and half the other. The all-images path
  backs up the annotations first and names how many reviewed images would lose
  their corrections; *this image only* is the default button.
- **The review list ends somewhere.** On the last image, *Save and next* becomes
  *Save and export results*, or plain *Export results* when every image is already
  reviewed, since Save sits beside it. Previously the last image reported "end of
  the list" and left the export to be found in a menu.

## 0.2.0

### Added
- **Start screen.** The app opens on a welcome page — *Start a new project*, *Open
  an existing project*, *Analyze a single image*, *Analyze a folder into a
  project* — with recent projects underneath, instead of an empty canvas.
- **Tiled Projects view** (**Projects**, Ctrl+P). Every known project as a tile
  with analyzed / reviewed / pore counts and a review-progress bar; the active
  project is badged. Backed by a new `Project.summary()` that reads the SQLite
  index, so tiles stay fast without parsing large result JSONs.
- **Refreshed icon set.** Glyphs are painted at 3x and downscaled, so they stay
  sharp on Retina instead of the soft 1x bitmaps a fixed-size pixmap produced.
  One 26px grid, consistent stroke weight, solid fills reserved for the element
  carrying the meaning. Undo/redo are now mirrored circular arrows, the magic
  wand and paintbrush have separate glyphs (they previously shared one), and the
  buttons that used bare unicode characters — Home, Projects, Undo, Redo, Save,
  Previous/Next and the start-screen cards — use the same family.
- **Dark tool rail and action bar**, matching the ribbons and start/Projects
  pages. The icons are painted in a light stroke, so on the system light palette
  they were washing out; the active tool now highlights instead.
- **One side panel with three tabs** — *Analyze*, *Results*, *Annotations* —
  replacing three separate docks that collided. It has no title bar, cannot be
  dragged out of place, and spans the full height of the window. *Analyze* holds
  calibration first and the analysis parameters beneath it, and is always first.
  *Annotations* is enabled only when a project with annotations is open.
  After a single-image analysis the panel switches to *Results*; after a
  folder/project run it switches to *Annotations*, pointing at what to do next.
- **Sieve tube–specific conductivity (k)**, optional. Enter sieve element length
  (l) and sieve plate thickness (lp) in the Analysis tab and Phloemetry reports k
  in µm² per plate, using the per-pore equation of Mullendore et al. (2010) summed
  over every measured pore. Added to the Excel/CSV/PDF exports as
  *Conductivity k (µm²)*, blank when l/lp are not supplied. See
  `docs/ALGORITHMS.md` §7.
- **Live progress bar.** Analysis runs on a worker thread with a bottom-centre
  ribbon showing the engine ("Classic Analysis" / "Model … is analyzing") and a
  connected 0–100% bar: per-phase for a single image, per-file for a folder.
- `phloemetry train --multi-region` (learn tube + plate + pores) and `--base`
  (U-Net capacity).

### Fixed
- **Projects containing older annotations failed to open.** A sidecar written by
  an earlier build could hold `null` where a parameter later became a required
  number (e.g. `pores.max_area_um2`), which failed validation and rejected the
  whole project. Such nulls now fall back to the current default. A single
  unreadable sidecar no longer aborts loading either.
- **The floating correction ribbon did not come back.** Visiting Projects hid it,
  and returning to the image left it hidden, so the correction tools were gone
  until the image was re-analysed. It now reappears whenever there is a result.
- **Reviewing a large project was slow.** The Annotations list re-parsed every
  annotation JSON — each holding every pore polygon — on every refresh, i.e.
  after each save. It now reads the project index (`Project.qc_items()`), with a
  one-time backfill so projects indexed before the `reviewed` column report
  their progress correctly.

### Changed
- The single Analyze button lives in the Analyze tab; the redundant one in the
  top action bar is gone. The action bar moved into the central column so the
  side panel can reach the top of the window.
- Analysis no longer blocks the UI; the window stays responsive while it runs.
- `results.reviewed` is now stored in the project index (auto-migrating existing
  projects) so review progress is queryable.
- The PyInstaller spec reads `phloemetry/version.py`, so bundle version metadata
  cannot drift from the package.
- Docs: `ALGORITHMS.md` §7 (conductivity), `ML.md` (both models, how to improve
  v2), `PACKAGING.md`, `README.md`.

### Notes
- **Bundled model is `Desmond_unet_v1` only.** The multi-region
  `Desmond_unet_v2` (learns the tube and plate directly) is kept in
  `models_experimental/` and loads via *Browse for .onnx file…*; its pore Dice
  (0.909) is below v1's (0.929) and its tube gain is modest, for the
  training-label reason documented in `docs/ML.md`.

## 0.1.0

First packaged release: classical CV pipeline, calibration, measurement,
interactive correction UI, projects, CSV/Excel/image/report export, batch mode,
trained model (`Desmond_unet_v1`), Windows `.exe` and macOS `.dmg`.
