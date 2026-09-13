# Experimental models (not bundled with the app)

Models here are **kept out of `phloemetry/models/`** on purpose: only that folder
is packaged into the `.app`/`.exe`, so anything here stays available for research
without shipping to end users.

Load one at any time via **Analysis tab → Strategy = model → Browse for .onnx
file…**, or on the CLI with `--model <path>`.

## Desmond_unet_v2

Multi-region U-Net predicting `[pore, plate, tube]`, so the sieve tube and plate
are learned rather than borrowed from the classical clustering (which is what
v1 does). Trained on 89 / validated on 22 reviewed micrographs.

| Channel | Val Dice |
|---------|----------|
| pore    | 0.909 |
| plate   | 0.785 |
| tube    | 0.786 |

Tube IoU against ground-truth tube masks (22 val images): **0.697**, versus
**0.655** for the classical path — better on 10 of 22 images.

**Why it is not shipped in 0.2.0:** its pore Dice (0.909) sits below the bundled
`Desmond_unet_v1` (0.929), and the tube gain is modest. The known cause is
training-label quality rather than the architecture: at the time of training,
42% of tube masks and 39% of plate masks in the dataset were still uncorrected
classical auto-output, so on nearly half the set the model was taught to imitate
the classical tube. See `docs/ML.md` ("How to improve v2") and the correction
worklist for the path to a v3 worth bundling.

## Superseded by Desmond_unet_v2.1 (0.3.4)

v2.1 is v2 retrained on 71 reviewed, scale-normalised images and is **bundled**
in `phloemetry/models/`. Plate Dice 0.785 → 0.924, tube 0.786 → 0.811; pore
0.909 → 0.834. v2 stays here for comparison. See `docs/ML.md`.
