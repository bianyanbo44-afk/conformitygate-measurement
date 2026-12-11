# Figure 1: ConformityGate workflow

The diagram shows sensor and reference processing, calibration, feature construction, UK model fitting, and review of external data products.

## Draw the figure

```sh
python revision_20261129_R2/figure1_mechanism/source/build_fig1_v3.py fig1_mechanism.svg
```

`source/figkit.py` provides the canvas, palette and text layout. The drawing uses Comic Sans MS and Times New Roman from `C:/Windows/Fonts/`.

## Source data

- `source_data/fold_groups.csv`: UK assessment blocks by site-device group and outer fold.
- `source_data/thumbnails.json`: example blocks from the three domains, with raw CF1 and reference daily means for the seven prior-reference days and the 30-day assessment period.
- `source/prepare_data.py`: creates these inputs from the saved scores and processed daily data.

The final PDF, SVG, PNG and TIFF exports are in `revision_20261029/manuscript/figures/figure1_workflow.*`. PDF and raster exports were produced from the SVG in Adobe Illustrator. Queue symbols and scatter glyphs illustrate the workflow; the example time series come from the listed source data.
