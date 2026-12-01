# Phase 3 — trainable models

Two trained models ship with the app, selectable per run in the Analysis tab (or
`--model` on the CLI). Both are the same small U-Net backbone; they differ in what
they predict:

| Model | Output channels | What is learned | What stays classical | Shipped? |
|-------|-----------------|-----------------|----------------------|----------|
| **Desmond_unet_v1** | 1 — `pore` | pore foreground only | sieve tube **and** plate geometry (classical pore-clustering) | **bundled** |
| **Desmond_unet_v2** (0.3.0) | 1 — `pore` (v1's weights) + companion | pores from v1; plate and tube channels from **v2.1** run alongside, used to anchor the tube | the plate is the convex hull of the pores clipped to the tube (§7.6 / §7.7 of ALGORITHMS.md) | **bundled**, the default choice |
| **Desmond_unet_v2.1** | 3 — `pore, plate, tube` | trained on 71 reviewed images from four projects, scale-normalised to 0.0358 µm/px | — | bundled but **hidden** from the menu: it serves v2 (`"listed": false` in its card) |
| **Desmond_unet_v3** | 1 — `pore` (v1's weights) + companion | pores from v1; the sieve tube from **v3.1**'s tube channel | the plate is the convex hull of the pores clipped to the tube | **bundled**, listed |
| **Desmond_unet_v3.1** | 2 — `plate, tube` | whole frames at 0.12 µm/px, 147 reviewed images (105 train / 12 validation / 30 test) | — | bundled but **hidden**: it serves v3 |
| *Desmond_unet_v2 (2026-07, experimental)* | 3 — `pore, plate, tube` | first multi-region model | classical only as fallback | `models_experimental/` |

As of 0.2.0 only **v1 is bundled** in the packaged app: v2's pore Dice is a little
lower and its tube gain is modest, for the label-quality reason set out under
"How to improve v2". v2 stays in `models_experimental/` and loads via **Browse for
.onnx file…** (or `--model`).

The two detection paths (`classical` / `model`) and the two models are all drop-in
swappable and produce the same result shape.

## Why v2 exists

In v1 the model improved *pore* detection only: the sieve tube was still found by
the classical pore-clustering, so the model's tube selection was **identical** to
the classical one on almost every image (it literally was the classical one). v2
fixes that by learning the tube and plate directly from the ground-truth region
masks — which the dataset was already exporting and training was ignoring.

## Design

- **Architecture:** a small fully-convolutional **U-Net** (`phloemetry/ml/unet.py`),
  `base=32`, four downsampling levels. The output head has `out_channels` maps;
  each channel is an **independent sigmoid mask**, not a softmax over classes (a
  pore pixel is simultaneously a plate and tube pixel, so the regions overlap).
- **Channel order (v2):** `[pore, plate, tube]` — defined once in
  `train.CHANNELS_V2` and mirrored in `OnnxPredictor.CHANNELS_V2`. The order is the
  model's output-channel order; do not reorder one without the other.
- **Train with PyTorch, ship with ONNX.** Training uses `phloemetry[train]`
  (torch, Apple-Silicon MPS supported). The net is exported to `model.onnx`; the
  desktop app runs it via **ONNX Runtime** (`phloemetry[ml]`) — no torch in the
  shipped app, fully offline. Export is fixed-shape input `(1,1,H,W)` with dynamic
  H/W; output is `(1,C,H,W)`.
- **Inference → regions + instances** (`ModelStrategy` in `core/strategy.py`):
  - `OnnxPredictor.n_channels` is read from the model, so **v1 (1-ch) and v2 (3-ch)
    both load** with no code change. `predict()` returns the pore channel `(H,W)`;
    `predict_all()` returns every channel `(C,H,W)`.
  - **Tube:** for a 3-channel model the tube is `clean_region_mask(tube_prob ≥ 0.5)`
    (largest connected component, holes filled). If that channel is empty it falls
    back to the classical pore-clustering, so the path is always robust.
  - **Plate:** the learned plate channel, clipped to the tube; falls back to the
    convex hull of the detected pores when the channel is weak.
  - **Pores:** `pores.pores_from_probability` turns the pore channel into instances.
    How touching pores are separated is set by the profile key `pore_split`
    (below). Large images are tiled with overlap to bound memory.

## Workflow

```bash
# 1. Accumulate + review annotations (Phase 2), then export a dataset:
phloemetry dataset my_project -o my_dataset
#   the dataset already contains masks/pores_binary, masks/plate, masks/tube

# 2. Train (developer machine; MPS/CUDA GPU recommended):
pip install 'phloemetry[train]'

#   v1-style, pores only (1-channel):
phloemetry train my_dataset -o Desmond_unet_v1 --epochs 150

#   v2, learn tube + plate + pores (3-channel):
phloemetry train my_dataset -o Desmond_unet_v2 --epochs 150 --multi-region

# 3. Use a trained model:
phloemetry analyze "new_images" --model Desmond_unet_v2/model.onnx -o out/
#   or in the GUI: Analysis tab → Strategy = model → pick the built-in model.
```

`phloemetry train` writes `<name>/model.onnx` and `<name>/model_card.json`
(architecture, `output_channels`, epochs, best mean validation Dice,
**per-channel** Dice, train/val counts, provenance). Models placed under
`phloemetry/models/<name>/` are auto-discovered and appear as built-in options.

## Measured performance (current bundled models)

Trained on 89 / validated on 22 of the reviewed micrographs (14,799 pores).

| Model | Val Dice — pore | plate | tube |
|-------|-----------------|-------|------|
| Desmond_unet_v1 | **0.929** | — | — |
| Desmond_unet_v2 | 0.909 | 0.785 | 0.786 |

**Learned tube vs classical tube** (IoU against the ground-truth tube masks, 22
val images): v2 **0.697** vs classical **0.655**; v2's tube is closer to ground
truth on 10 of 22 images and, unlike v1, is genuinely independent of the classical
result.

**Tradeoff, stated plainly:** v2 spreads one small network across three tasks, so
its pore Dice (0.909) is slightly below v1's pore-only 0.929. Both models ship —
use v1 when only pore accuracy matters, v2 when you want the model to choose the
tube and plate too.

## Desmond_unet_v2.1 (bundled in 0.3.4)

v2 retrained on every reviewed image across the PTRC, Test Folder A, Trial 1 and
1m projects: 71 unique images (7 reviewed in two projects were taken once, from
the most recent review), 57 train / 14 validation, every image and mask
resampled to 0.0358 µm/px (41 of 71 needed it). v2's known weakness was being
taught the classical tube on 42% of its set; here every tube outline was
hand-checked.

| Channel | v2 val Dice | **v2.1 val Dice** |
|---------|------------:|------------------:|
| plate   | 0.785 | **0.924** |
| tube    | 0.786 | **0.811** |
| pore    | 0.909 | 0.834 |

On four PTRC plates against the reviewed outlines, tube IoU went from 0.19 / 0.56 /
0.20 / 0.55 (v1, classical tube) to 0.68 / 0.77 / 0.74 / 0.54, and plate IoU from
0.13 / 0.67 / 0.29 / 0.48 to 0.88 / 0.84 / 0.87 / 0.57. Partial-plate
reconstruction, which is computed from those two outlines, was refused on two of
the four with v1 and accepted on all four with v2.1.

**The pore channel is the trade-off.** Its validation Dice (0.834) sits below v1
(0.929) and v2 (0.909), and on the same four plates v2.1 returned 1.3 to 2.4 times
the reviewed pore count where v1 returned far too few. The validation set now
includes the fine-scale PTRC frames, so the Dice figures are not on the same
footing as v1's, but the over-detection is real. Use v2.1 where the tube and
plate outlines matter (reconstruction, tilt); v1 remains the better pore
detector on material like its training set. Both are built in and selectable
under *Mode of Analysis → Model*.

What v2.1 cannot do is reconstruct: every plate label it learned from traces the
*visible* sieve area. A learned intact outline needs intact outlines drawn,
through the overhang or cut, as a separate polygon; see the changelog for the
proposed `intact_polygon` / `plate_intact` channel.

## Desmond_unet_v2 = v1's pores + v2.1's regions (model profiles)

Since 0.3.0 what a model does with its channels is declared in its
`model_card.json` under `"profile"`, read by `strategy.model_profile`:

| key | values | meaning |
|-----|--------|---------|
| `regions` | `"classical"` (default) or the name of a bundled model | where the plate/tube channels come from when the primary is pore-only |
| `plate` | `"pore_hull"` (default) or `"learned"` | the plate is the convex hull of the detected pores clipped to the tube, or the model's plate channel |
| `pore_split` | `"seeds"` (default) or `"waist"` | how a blob of the pore mask is divided into pores: probability maxima a typical radius apart (the 0.2.0 rule), or a cut only where the blob pinches (`docs/ALGORITHMS.md` §7.6b) |

**Desmond_unet_v2** is v1's network (a copy of the same `model.onnx`) with the
profile `{"regions": "Desmond_unet_v2.1", "plate": "pore_hull", "pore_split": "waist"}`: v1 detects
the pores, v2.1 supplies the plate and tube channels, and the tube is chosen by
the wall-cell-else-hull rule in `docs/ALGORITHMS.md` §7.7. The learned plate is
only the anchor for that rule; the plate reported is the hull of the pores,
which is the shape the reviewed plates have and what the Adjust Tube route
built all along. Touching pores are separated by the waist rule.
**Desmond_unet_v1** carries `{"regions": "classical"}` and so
behaves as it did in 0.2.0, the seed rule included. A browsed model without a card gets the v1 profile.
v2.1 ships with `"listed": false`: it is not offered in the menu, only run for
v2. On the reviewed PTRC 1026 (105 pores, cut-away plate) v2 finds 105 pores,
the reviewed tube exactly (IoU 1.00) and a reconstruction at 85 % visible; v1
finds 19 pores in a tube a third the size, as 0.2.0 did.

Whatever the profile, the plate is clipped to the tube and a pore whose centre
falls outside the plate is excluded (`outside plate`), so the tube ⊃ plate ⊃
pores hierarchy holds for every detector.

## Desmond_unet_v3 = v1's pores + a whole-frame region model (v3.1)

The v2.1 region network is the pore U-Net with three outputs. Its receptive
field is 92 px, which is 3.3 µm at the training scale, and it was trained on
256 px crops. A sieve tube in the reviewed set is 12 to 37 µm across. From a
3.3 µm window a pixel in the open lumen cannot be told from one in the next
cell, and the tube channel that resulted follows the pore field: its median IoU
with the reviewed tube is 0.68 on its own training images. More labelled images
do not change that.

v3.1 is a separate network for the regions only (`ml.unet.ContextUNet`: four
downsampling levels, a dilated bottleneck, 16 base channels, 6.3 MB as ONNX).
It is given the whole frame resampled to 0.12 µm/px with the databar removed,
where its receptive field is about 380 px (46 µm), and it predicts
`[plate, tube]`. Training uses whole frames under random rotation, scale, shift,
mirror and contrast changes (`ml.train.train_region_model`). The Dice term is
averaged per channel, validation scores whole images after the tube component
is selected, and the 30-image test list is scored once at the end.

| | n | Tube IoU mean | median | Below 0.5 |
|---|---:|---:|---:|---:|
| Validation (selects the checkpoint), at 0.12 µm/px | 12 | 0.893 | 0.932 | 0 |
| Test, at 0.12 µm/px | 30 | 0.837 | 0.900 | 2 |
| Test, v3 through the full pipeline at full resolution | 30 | 0.844 | 0.900 | 2 |
| Test, v2 through the full pipeline | 30 | 0.776 | 0.816 | 3 |

On the test images v3 was better than v2 by more than 0.02 IoU on 23 and worse
on 6 (paired difference +0.069, 95 % bootstrap interval +0.012 to +0.125). Half
of the test images were in v2.1's training set and several of their reviewed
outlines are v2's own output accepted by the reviewer, so the comparison
favours v2. The split is by image, stratified by source; it is not by plant.

**Desmond_unet_v3** carries the profile
`{"regions": "Desmond_unet_v3.1", "plate": "pore_hull", "tube": "learned", "pore_split": "waist"}`.
The `tube` key is new:

| value | meaning |
|-------|---------|
| `"wall_or_hull"` (default) | the 0.3.0 rule (`choose_tube`): a closed wall cell that holds the learned plate, else the hull of learned tube and plate |
| `"learned"` | the region model's tube channel, thresholded at 0.5, one connected part per tube with holes filled; a part covering two plates is divided between them. The main tube is the one with the largest central plate, or the one holding the top pore field when that field is the bigger plate. Its outline is then made smooth: spurs thinner than 3 µm trimmed, convex hull taken. If no part holds the pore field, the tube is built from it by the classical route (`docs/ALGORITHMS.md` §7.7a) |

A region model's card names its channels in `output_channels`, and
`ModelStrategy.region_channel_indices` finds plate and tube by name, so a
two-channel region model needs no code change. A card without the field is read
as `[pore, plate, tube]`.

To retrain it:

```bash
python scripts/build_v31_dataset.py training_runs/v3_1/dataset \
    --dataset training_runs/v2_1/dataset \
    --annotations "<project>/annotations::manual::* 2m_*,* 3m_*" \
    --annotations "<another project>/annotations"
phloemetry train training_runs/v3_1/dataset -o Desmond_unet_v3.1 --whole-frame --epochs 150
```

Training took 25 minutes on an M1 laptop. Known limits: the reviewed outlines
were traced to two definitions (on the wall crest in July, 0.25 µm inside it in
November), which the model averages; and every training image has one outlined
tube, so a second plate-bearing tube in the frame was background during
training. The model marks such neighbours on some frames and not on others
(of eight further tubes found on the reviewed set, two came from its mask and
six from closed wall cells).

### Several tubes per image, and what that means for the next region model

With "Detect every sieve tube in the frame" on, v3 reports every tube that
shows a plate (`docs/ALGORITHMS.md` §7.7b), and tubes can be added, redrawn and
deleted one at a time in the GUI. Saved results then hold several tubes, and
`phloemetry dataset` and `scripts/build_v31_dataset.py` already rasterise every
tube and plate of a result into the masks. A region model retrained on frames
where all plate-bearing tubes are outlined would stop learning the neighbours as
background. To let it separate adjacent tubes it also needs a channel that
marks the wall between them (a boundary or centre-distance channel); the plate
and tube channels alone merge two cells that share a wall.

## Inference at the training scale

A convolutional network's receptive field is fixed in **pixels**, but a
micrograph's pixel size is set by the microscope. The bundled model was trained
on crops from micrographs at a median **0.0358 µm/px** (range 0.019 to 0.046);
at that scale a sieve pore is roughly 30 px across. A frame acquired at
0.0096 µm/px shows the same pore at ~110 px, a shape the network has never seen.
Measured on a 6144 × 4376 frame at that pixel size, native-resolution inference
took 6.6 minutes and returned **one** pore.

So `ModelStrategy` reads `train_um_per_px` from the model's `model_card.json`
and, when the image is finer than that by more than 1.5×, downsamples it to the
training scale (area interpolation) before inference, then upsamples the
probability maps back to full resolution so every downstream mask matches the
image. The same frame then returns 81 pores. Coarser images are never upscaled:
that adds pixels, not information. A model without a card, or without the field,
runs at native resolution as before.

Two consequences worth knowing:

- **Record the scale when you train.** `train_um_per_px` is the median pixel
  size of the source micrographs in `dataset_dir`; write it into the card of any
  new model, or inference on fine-scale material will silently degrade.
- **Inference is no longer the bottleneck on large frames; post-processing is.**
  Watershed, region cleaning and per-pore measurement still run on the full
  27 MP map. The 6144 × 4376 frame took 353 s after this change, against 396 s
  before, and the classical strategy is in the same range on the same frame.
  Frames that size are unusual; this is documented rather than optimised.

## Data contract

The trainer reads a dataset from `phloemetry dataset` (see
[`DATA_SCHEMA.md`](DATA_SCHEMA.md) / `core/dataset.py`):

- input image: `images/<name>` (grayscale, normalized to `[0,1]`),
- targets (one PNG per channel, 0/255): `masks/pores_binary/<stem>.png`,
  `masks/plate/<stem>.png`, `masks/tube/<stem>.png`,
- `splits.json` for the train/val split.

Instance masks (`masks/pores_instance/`) and COCO annotations are also exported, so
the same dataset can train a Cellpose-style instance model instead if preferred.

## How to improve v2

> Superseded for the tube and plate channels. The levers below assume the
> 256 px crop design, whose limit is context, not data (see the v3 section
> above). They still apply to the pore channel.

The v2 tube is a real but modest win (IoU ~0.70). Concrete levers, roughly in
order of expected payoff per unit effort:

1. **More labelled tubes/plates.** 89 training images is small for a three-task
   model, and the tube is a large, comparatively ambiguous region. Review and add
   more micrographs (each corrected annotation is saved as ground truth), then
   re-export and retrain. This is the single biggest lever.
2. **Clean the tube/plate ground truth.** Many plate masks in the current set are
   auto-generated convex hulls that were never hand-corrected, so the model is
   partly learning the classical heuristic rather than the true boundary. Redraw
   tube/plate outlines on a subset in the GUI; even 20–30 carefully corrected
   plates materially sharpen those channels.
3. **Weight the region losses.** Training currently sums an equal BCE+Dice loss
   over all three channels. Up-weighting the tube (and plate) loss, or adding a
   boundary-aware term, trades a little pore Dice for a better tube — appropriate
   now that pore detection is already strong. (`train_model`, the loss in the epoch
   loop.)
4. **Give the model more capacity.** Bump the U-Net base channels with
   `phloemetry train ... --base 48` (or 64). The net is only ~7.7 MB at base 32; a
   larger backbone costs little at inference via ONNX and helps the harder
   tube/plate channels most. `base` is recorded in each model card.
5. **Longer / scheduled training.** 150 epochs at a flat `lr=1e-3`. A cosine or
   step LR decay and 200–300 epochs typically add a couple of Dice points on the
   region channels without overfitting, given the augmentation already in place.
6. **Post-process the tube.** The learned tube is cleaned with
   `clean_region_mask` (largest component + fill holes). Adding a convex-hull or
   smoothing step, or snapping to the bright wall ring detected classically, would
   regularize occasional ragged edges — a cheap inference-time gain with no
   retraining.
7. **Test-time augmentation.** Averaging predictions over flips/rotations (the same
   augmentations used in training) is a standard, retraining-free way to lift
   segmentation IoU a little.

A note on evaluation: report tube quality on a **held-out test split** separate
from the val split that selects the model, and — ideally — against tube masks
corrected by a second annotator, so the 0.70 is measured against a trustworthy
reference rather than one person's outlines.
