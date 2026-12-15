# Models

Three trained models are built in, selectable on the Analyze tab or with `--model`
on the command line. Each is a folder under `phloemetry/models/`, and the folder
name is the model's name. Classical detection needs no model and returns the same
kind of result.

| Model | Pores | Sieve tube | Sieve plate | In the menu |
|-------|-------|------------|-------------|-------------|
| **Builder V1** | its own network | classical (`ALGORITHMS.md` §7.7) | the convex hull of the pores | first |
| **Arya 1** | Builder V1's network | "Arya 1 tube" | "Arya 1 plate" | second |
| **Builder V2** | Builder V1's network, with the large pores of "Builder V2 large pores" added | "Builder V2 tube" | "Builder V2 plate" | third |

The five companion networks are bundled and not listed in the menu
(`"listed": false` in their cards).

| Companion | Input | Output |
|-----------|-------|--------|
| **Arya 1 tube** | the whole frame at 0.12 µm/px | plate, tube |
| **Arya 1 plate** | image, pore map and tube mask, cropped around one tube to 320 px | plate |
| **Builder V2 tube** | the whole frame at 0.12 µm/px, or with its long side at 512 px if that is coarser | plate, tube |
| **Builder V2 plate** | as "Arya 1 plate" | plate |
| **Builder V2 large pores** | as the pore network | pore |

## The image sets

Results are given for two sets of reviewed micrographs.

| Set | Images | Split |
|---|---|---|
| **Tree** | 15 micrographs of tree phloem, 10 of one sample and 5 of another, at fields of view of 52 to 207 µm | 8 train, 2 validation, 5 test |
| **Public** | 2 published plate micrographs, calibrated from their 10 µm and 30 µm scale bars | test only |

The split is by image, not by plant. Test images were not used to train a model or
to choose a checkpoint. Builder V1 and Arya 1 were trained on other micrographs, of
stem phloem, and Builder V2 on those and the tree set. The stem micrographs are not
described here, and no results are given for stem phloem.
None of the micrographs is part of this repository.

## The pore network

A small fully convolutional U-Net (`phloemetry/ml/unet.py`) with 32 base channels,
trained on 256 px crops for 150 epochs. It sees a window of 92 px, which is 3.3 µm
at its training scale of 0.0358 µm/px. Builder V1, Arya 1 and Builder V2 hold the
same weights.

How a blob of its output is divided into pores differs. Arya 1 and Builder V2 cut a
blob only where it pinches (the waist rule); Builder V1 places one marker per
maximum of the map (the seed rule), which cuts some large and elongated pores in
two (`ALGORITHMS.md` §7.6b).

## Arya 1

**Tube.** A sieve tube is many times wider than the window of the pore network. From
3.3 µm a pixel in the open lumen cannot be told from one in the next cell, so the
tube comes from a separate network (`ml.unet.ContextUNet`: four downsampling
levels, a dilated bottleneck, 16 base channels). It is given the whole frame
resampled to 0.12 µm/px with the databar removed, where it sees about 46 µm, and
predicts `[plate, tube]`. Training uses whole frames under random rotation, scale,
shift, mirror and contrast changes (`ml.train.train_region_model`). The plate
channel carries loss only on images whose plate was drawn or checked by hand. How a
tube is chosen from the mask and made smooth is in `ALGORITHMS.md` §7.7a.

**Plate.** The plate of a sieve tube is taken to be the freely observable porous
plate. It includes the rim beyond the outermost pores, stops at the edge of a cut
and goes around material lying over the plate. The convex hull of the pores, which
Builder V1 uses, misses corners where edge pores are not detected, cannot have a
notch, and stretches to any false pore. "Arya 1 plate" looks at one tube at a
time. Its input is a square crop around the tube (side 1.25 times the longer side
of the tube's bounding box) resampled to 320 x 320 px, with three channels: the
image, the pore probability and the tube mask. It was trained for 3,000 steps with
rotation, scale, shift, contrast and a grown or shrunk tube mask as augmentation
(`scripts/train_plate_refiner.py`).

In the app (`ModelStrategy.refined_plate`) the model's plate is thresholded at 0.5,
clipped to the tube, reduced to the part holding the most pore area, closed and
filled. If it holds under half of the pore area the pore hull is used.

**Known limits.**

- Pores the network misses, mostly grey or shaded ones. The plate outline does not
  shrink with them, so they lower the porosity.
- Which tube. With two plates in view the tube taken is not always the one you want.
- Small covers. A thin flap over the plate is usually drawn over by the plate model
  and is below the size limits of the occlusion rule (`ALGORITHMS.md` §7.8).
- Every training image has one outlined tube, so a second plate-bearing tube in
  the frame was background during training. The model marks such neighbours on some
  frames and not on others.

## Builder V2

Builder V2 has Arya 1's design. Its three companions were also trained on
micrographs of tree phloem, which have wide sieve tubes and large pores and were
taken at fields of view up to 207 µm. Three things were changed for such images.

1. **The tube.** "Builder V2 tube" brings a frame to 0.12 µm/px or to 512 px on the
   long side, whichever is coarser, so that a wide frame is seen whole
   (`ALGORITHMS.md` §7.7a). Each tree training image is listed four times
   (`scripts/build_builder_v2_dataset.py --repeat 4`).
2. **Large pores.** The pore network marks a large see-through pore only in part.
   "Builder V2 large pores" has four poolings and 5.1 million weights. It was
   trained further for 2,000 steps on batches of which 40 % came from the tree
   training images, at magnifications of 0.5 to 1.6. The checkpoint of step
   1,200 was kept, chosen on the validation images. Builder V2 takes from it only
   the pores at least 30 px across (`ALGORITHMS.md` §4.2).
3. **The plate.** "Builder V2 plate" is trained as "Arya 1 plate", with each tree
   plate listed four times. Given the reviewed tube, it outlines the 5 tree test plates with a mean IoU of 0.803 and a
   mean area error of 12 % ("Arya 1 plate": 0.788 and 24 %).

The pore-area limits are set from each image for every model (`ALGORITHMS.md`
§4.1).

## Test results through the whole pipeline

Both models with automatic pore-area limits. A reviewed pore counts as matched when
it is paired one to one with a found pore.

| Set | n | Model | Tube IoU | Plate IoU | Reviewed pores matched | Found pores that match | Median plate-area error |
|---|---:|---|---:|---:|---:|---:|---:|
| Tree | 5 | Arya 1 | 0.637 | 0.576 | 159 of 191 (83 %) | 58 % of 274 | 89 % |
| Tree | 5 | Builder V2 | 0.810 | 0.754 | 166 of 191 (87 %) | 72 % of 230 | 11 % |
| Public | 2 | Arya 1 | 0.471 | 0.515 | 51 of 168 (30 %) | 74 % of 69 | 48 % |
| Public | 2 | Builder V2 | 0.895 | 0.968 | 161 of 168 (96 %) | 92 % of 176 | 3 % |

On three of these seven images (one tree image and both public ones) the reviewed
plate is the outline "Arya 1 plate" draws for the reviewed tube, accepted as it
was, and on that tree image the reviewed tube is Arya 1's as well, so Arya 1 scores
1.00 there by construction. Given the same tubes, "Builder V2 plate" scores 0.86,
0.99 and 0.98 against those outlines.

Arya 1 is meant for stem phloem with small to medium pores, and Builder V2 for wide
sieve tubes, large pores and wide fields of view. No stem results are given here, so
compare the two on a few of your own images before a batch.

**Known limits of Builder V2.**

- Stray pores. On the tree test images 28 % of the pores it reports match no
  reviewed pore. The worst image has 84 pores reported for 42 reviewed, with a tube
  IoU of 0.64.
- Two of the five tree test plates stay near 0.6: that image, and one with the
  right tube (IoU 0.86) and a plate IoU of 0.59.
- The training set holds 8 tree images of two samples. How the model does on other
  species and microscopes is not known beyond the two public images.

## Model profiles

What the app does with a model's output is declared in its `model_card.json` under
`"profile"`, read by `strategy.model_profile`.

| Key | Values | Meaning |
|-----|--------|---------|
| `regions` | `"classical"` (default), or the name of a bundled model or an `.onnx` path | where the plate and tube channels come from when the model itself predicts pores only |
| `tube` | `"wall_or_hull"` (default) or `"learned"` | a closed wall cell that holds the learned plate, else the hull of learned tube and plate; or the region model's tube mask, one part per tube, chosen and made smooth (`ALGORITHMS.md` §7.7, §7.7a) |
| `plate` | `"pore_hull"` (default), `"learned"` or `"refined"` | the convex hull of the pores, the region model's plate channel, or the plate model named in `plate_model` |
| `plate_model` | a model name or path | the per-tube plate model of `"refined"` |
| `pore_split` | `"seeds"` (default) or `"waist"` | how a blob of the pore mask is divided into pores (`ALGORITHMS.md` §7.6b) |
| `large_pores` | `{"model": ..., "min_diameter_px": 30}` | a second pore network whose large pores are added (`ALGORITHMS.md` §4.2) |
| `cut_edge` | `"hull"` (default) or `"trace"` | with a hull plate, whether the outline follows the edge of a cut (`ALGORITHMS.md` §7.9); no bundled model uses `"trace"` |

A model without a card gets the defaults, which is how Builder V1 works. A region
model's card names its channels in `output_channels` and may set `max_frame_px`.
Whatever the profile, the plate is clipped to the tube and a pore whose centre
falls outside the plate is excluded, so tube, plate and pores are nested for every
detector.

Each output channel is an independent sigmoid mask, because a pore pixel is also a
plate and a tube pixel. Training uses PyTorch (`phloemetry[train]`, Apple and CUDA
GPUs supported). The network is exported to ONNX and the app runs it with ONNX
Runtime, so the app does not contain PyTorch.

## Training your own model

```bash
# 1. Review results in the app, then export a dataset from the project
phloemetry dataset my_project -o my_dataset

# 2. Train (a GPU is recommended)
pip install -e ".[train]"
phloemetry train my_dataset -o my_pore_model --epochs 150                    # pores
phloemetry train my_dataset -o my_region_model --epochs 150 --multi-region   # pores, plate, tube

# 3. Use it
phloemetry analyze new_images --model my_pore_model/model.onnx -o out/
```

In the app, choose **Browse for .onnx file…** in the model menu. `phloemetry train`
writes `model.onnx` and `model_card.json`; a folder placed under
`phloemetry/models/` appears in the menu.

A whole-frame tube model is trained from a dataset that
`scripts/build_region_dataset.py` assembles. It also writes a test list that
training never reads:

```bash
python scripts/build_region_dataset.py my_frames --annotations "<project>/annotations"
phloemetry train my_frames -o "My tube" --whole-frame --epochs 150
```

Training a tube model took 25 minutes on an M1 laptop. The other two dataset
scripts, `build_arya1_dataset.py` and `build_builder_v2_dataset.py`, add further
projects to such a set the way it was done for the bundled models. A dataset holds
every tube and plate of a result, so frames where all plate-bearing tubes are
outlined teach a model not to ignore the neighbours.

## Inference at the training scale

A convolutional network's receptive field is fixed in **pixels**, but a
micrograph's pixel size is set by the microscope. The pore network was trained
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
runs at native resolution.

Two consequences:

- **Record the scale when you train.** `train_um_per_px` is the median pixel
  size of the source micrographs in `dataset_dir`; write it into the card of any
  new model, or inference on fine-scale material will silently degrade.
- **On very large frames the time goes into post-processing.** Watershed, region
  cleaning and per-pore measurement run on the full map. The 6144 × 4376 frame
  takes about 350 s, and the classical strategy is in the same range.

## Data contract

The trainer reads a dataset from `phloemetry dataset` (see
[`DATA_SCHEMA.md`](DATA_SCHEMA.md) / `core/dataset.py`):

- input image: `images/<name>` (grayscale, normalized to `[0,1]`),
- targets (one PNG per channel, 0/255): `masks/pores_binary/<stem>.png`,
  `masks/plate/<stem>.png`, `masks/tube/<stem>.png`,
- `splits.json` for the train/val split.

Instance masks (`masks/pores_instance/`) and COCO annotations are also exported, so
the same dataset can train a Cellpose-style instance model instead if preferred.
