# Phloemetry

Phloemetry is a desktop app for macOS and Windows that measures **sieve tubes**,
**sieve plates** and **sieve pores** in scanning electron micrographs of plant
phloem. It calibrates an image, outlines the tube, the plate and every pore, and
reports areas, perimeters, radii, porosity and, if you supply two measurements
from longitudinal sections, the sieve tube-specific conductivity. Every outline
can be corrected by hand, and the results follow the correction.

The analysis runs on your computer. No image or result is sent anywhere, so the
app can be used with unpublished data. The one thing it asks the internet is
whether a newer version exists, and that can be switched off in the Help menu.

## Download

The files are on the [releases page](https://github.com/dnaboagye/phloemetry/releases/latest).

| Computer | File |
|---|---|
| Mac with Apple Silicon | `Phloemetry-arm64.dmg` |
| Mac with Intel | `Phloemetry-x86_64.dmg` |
| Windows (64-bit) | `Phloemetry-windows-x64.zip`: unzip it, then run `Phloemetry.exe` |

## What it measures

- **Calibration.** The pixel size is read from FEI/Thermo, OME-TIFF or ImageJ
  metadata. For any other image, draw a line along the printed scale bar and type
  its length, or type the pixel size.
- **Sieve tube**: area, perimeter and radius.
- **Sieve plate**: area, radius and porosity.
- **Pores**: the number, the area and radius of each pore, and the mean, median,
  standard deviation, minimum, maximum and total area. Pores cut by the image edge
  are flagged and left out.
- **Conductivity (k)**, optional. Enter the sieve element length and the plate
  thickness, and k is computed per plate by the per-pore formula of Mullendore et
  al. (2010), with and without the Sampson entrance term.
- **Two plate corrections**, optional. One estimates the intact plate where a
  plate was cut through. The other corrects the areas of a plate that is tilted
  toward the viewer. The figures before correction are exported beside the
  corrected ones.
- **Covered plate parts.** Material lying over a plate can be marked and left out,
  or included with the pores under it estimated.

Results are exported as Excel, CSV, PDF, HTML and JSON files and as an annotated
image. Each result stores its calibration and all of its settings.

How each figure is computed is in [`docs/ALGORITHMS.md`](docs/ALGORITHMS.md).

## Models

Three trained models are built in, and classical detection, which needs no model,
is available beside them.

| Model | Sieve tube | Sieve plate | Use it for |
|---|---|---|---|
| **Builder V1** (selected at the start) | classical | the convex hull of the pores | images where you outline the tube yourself |
| **Arya 1** | learned | learned: it stops at the edge of a cut and goes around material lying over the plate | stem phloem with small to medium pores |
| **Builder V2** | learned | learned, as Arya 1 | wide sieve tubes, large pores and wide fields of view, such as tree phloem |

All three find pores with the same network. Builder V2 adds a second network for
pores that are too large for the first.

These are test results on micrographs that no part of the models was trained on,
scored by intersection over union (IoU, 1 is a perfect match) against reviewed
outlines:

| Test images | Model | Tube IoU | Plate IoU |
|---|---|---:|---:|
| 5 of tree phloem | Arya 1 | 0.637 | 0.576 |
| 5 of tree phloem | Builder V2 | 0.810 | 0.754 |
| 2 published plates | Arya 1 | 0.471 | 0.515 |
| 2 published plates | Builder V2 | 0.895 | 0.968 |

These are seven images, so expect to correct outlines, and check them on stem
phloem too, for which no test results are given. Details and the known failures are
in [`docs/ML.md`](docs/ML.md).

## Using the app

The start screen offers four ways in: analyze a single image, analyze images into
a project, start a new project, or open an existing one. A project keeps a set of
micrographs, their corrected outlines and their results together.

1. **Open** an image. Where the pixel size is not in the file, use the scale bar
   tool. Before a batch, each image without a pixel size is shown so that its
   scale bar can be drawn.
2. Choose a model on the **Analyze** tab and run the analysis. If the wrong cell
   is taken, outline the sieve tube with the magnetic lasso, the freehand,
   polygon or ellipse tool, and choose "Set as sieve tube". The plate and the
   pores inside it are then found again.
3. **Correct** the result. Add, delete or exclude pores, redraw the tube or the
   plate, or mark a covered part. Your edits are kept when the tube or the plate
   is redrawn.
4. **Save** to the project and **export**.

The smallest and largest pore area that count are set for each image from the
pores found in it. Typing a limit under "Pore selection conditions" replaces
that. One sieve tube per image is analyzed unless "Detect every sieve tube in the
frame" is ticked.

Each open image has a tab that keeps its outlines, settings and undo history. A
running analysis can be cancelled, and results saved before that are kept.

### Command line

```bash
phloemetry info  path/to/image.tif                     # size, databar, embedded calibration
phloemetry analyze path/to/folder -o out/              # a folder of images and one summary table
phloemetry analyze img.tif --um-per-px 0.0193 -o out/
phloemetry analyze img.tif --model "phloemetry/models/Arya 1/model.onnx" -o out/
```

Without `--model` the command line uses classical detection.

## Running from source

Python 3.10 to 3.12 is needed.

```bash
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -e ".[gui,ml,dev]"
phloemetry-gui
```

On macOS, double-clicking `Phloemetry.command` does the same. Keep the folder's
path free of colons (`:`), which Python's `venv` and PyInstaller reject.

Run the tests with:

```bash
QT_QPA_PLATFORM=offscreen pytest
```

## Documentation

| Document | Contents |
|---|---|
| [`docs/ALGORITHMS.md`](docs/ALGORITHMS.md) | every measurement and estimate, with its checks and limits |
| [`docs/ML.md`](docs/ML.md) | the models, their training data and test results, and how to train one |
| [`docs/HOW_IT_WORKS.md`](docs/HOW_IT_WORKS.md) | a guide to the code |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | a one-page overview of the code |
| [`docs/DATA_SCHEMA.md`](docs/DATA_SCHEMA.md) | project folders and result files |
| [`docs/PACKAGING.md`](docs/PACKAGING.md), [`docs/SIGNING.md`](docs/SIGNING.md) | building and signing the apps |
| [`CHANGELOG.md`](CHANGELOG.md) | changes by version |

## License

MIT (see [`LICENSE`](LICENSE)). PySide6/Qt is used under the LGPLv3.
