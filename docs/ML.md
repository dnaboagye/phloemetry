# Phase 3 — trainable pore model

The model **improves pore detection only**; the sieve-tube and plate geometry are
still found by the robust classical pore-clustering, so the two detection paths
(`classical` / `model`) are drop-in swappable and produce the same result shape.

## Design

- **Architecture:** a small fully-convolutional **U-Net** (`phloemetry/ml/unet.py`)
  predicting a per-pixel pore-foreground probability.
- **Train with PyTorch, ship with ONNX.** Training uses `phloemetry[train]`
  (torch). The trained net is exported to `model.onnx`; the desktop app runs it via
  **ONNX Runtime** (`phloemetry[ml]`) — no torch in the shipped app, fully offline.
- **Inference → instances.** `OnnxPredictor` returns a probability map; the model
  strategy turns it into pore instances with the same seed + watershed used by the
  classical detector (`pores.pores_from_probability`), then finds the tube by
  pore-clustering (`ModelStrategy` in `core/strategy.py`). Large images are tiled
  with overlap to bound memory.

## Workflow

```
# 1. Accumulate + review annotations (Phase 2), then export a dataset:
phloemetry annotate "Training SEM Micrographs" --project my_project
#   ...review/correct in the GUI...
phloemetry dataset my_project -o my_dataset

# 2. Train (needs a GPU for reasonable speed; developer machine):
pip install 'phloemetry[train]'
phloemetry train my_dataset -o Desmond_unet_v1 --epochs 100

# 3. Use the trained model:
phloemetry analyze "new_images" --model Desmond_unet_v1/model.onnx -o out/
#   or in the GUI: Analysis tab → Strategy = model → Choose model (.onnx)…
```

`phloemetry train` writes `Desmond_unet_v1/model.onnx` and `Desmond_unet_v1/model_card.json`
(architecture, epochs, best validation Dice, train/val counts, provenance).

## Data contract

The trainer reads a dataset from `phloemetry dataset` (see
[`DATA_SCHEMA.md`](DATA_SCHEMA.md) / `core/dataset.py`):

- input image: `images/<name>` (grayscale, normalized to `[0,1]`),
- target: `masks/pores_binary/<stem>.png` (0/255 pore foreground),
- `splits.json` for the train/val split.

Instance masks (`masks/pores_instance/`) and COCO annotations are also exported, so
the same dataset can train a Cellpose-style instance model instead if preferred.

## Status & limitations

- The **infrastructure** (training script, ONNX inference, `ModelStrategy`, model
  selection in CLI/GUI) is complete and tested end-to-end with a stand-in ONNX
  model. A *trained* model still requires accumulating and reviewing a good batch of
  annotations and running `phloemetry train` on a GPU machine.
- v1 predicts pore foreground only; a **boundary channel** (to further improve
  splitting of touching pores) and dedicated **plate/tube models** are natural
  extensions. The dataset already exports the masks needed for both.
