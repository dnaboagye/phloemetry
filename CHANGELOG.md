# Changelog

## 1.0.0

The first release of Phloemetry, a desktop app for macOS and Windows that measures
sieve tubes, sieve plates and sieve pores in scanning electron micrographs.

### Measurement
- Calibration from FEI/Thermo, OME-TIFF or ImageJ metadata, from a line drawn over
  the printed scale bar, or from a typed pixel size. Images of a batch that carry
  no pixel size are shown one by one before the analysis so that their scale bar
  can be drawn.
- Area, perimeter and radius of the sieve tube; area, radius and porosity of the
  sieve plate; the area and radius of every pore, with summary statistics.
- Limits for the smallest and largest counted pore, set for each image from the
  pores found in it, or typed.
- One sieve tube per image, or every sieve tube in the frame with its own plate,
  pores and figures.
- Sieve tube-specific conductivity (k) after Mullendore et al. (2010), with and
  without the Sampson entrance term, and each pore's share of it.

### Detection
- Three built-in models: Builder V1 (pores), Arya 1 (pores, sieve tube and sieve
  plate, for stem phloem) and Builder V2 (the same, for wide sieve tubes, large
  pores and wide fields of view). Their training data, test results and limits are
  in `docs/ML.md`.
- Classical detection, which needs no model, and a file browser for a model of your
  own in ONNX format.

### Plate corrections
- An estimate of the intact plate where a plate was cut through. The cut end is
  found on the plate outline with Arya 1 and Builder V2.
- A correction for plates tilted toward the viewer.
- Parts of a plate covered by other material are found or drawn, and left out,
  counted as plate, or included with the pores under them estimated.
- Results with a correction are exported beside the figures as measured.

### Review and projects
- Magnetic lasso, freehand, polygon and ellipse tools for tubes, plates and pores;
  undo and redo; edits that are kept when a tube or plate is redrawn.
- Projects that keep images, corrected outlines and results together, with a tab
  for each open image.
- Excel, CSV, PDF, HTML and JSON exports and annotated images, for one image or a
  whole project.
- Export of reviewed results as a training set, and training of new models from the
  command line.

### App
- Signed and notarised disk images for Macs with Apple Silicon and Intel, and a
  signed Windows build.
- A check for newer versions, which can be switched off. It sends nothing about you
  or your images.
