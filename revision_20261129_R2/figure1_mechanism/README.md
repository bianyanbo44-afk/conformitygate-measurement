# Figure 1 (second revision): mechanism figure

Figure 1 was redrawn for the second revision. The published files are
`revision_20261029/manuscript/figures/figure1_workflow.{pdf,svg,png,tiff}`.

- `source/build_fig1_v3.py` writes the vector figure (`fig1_mechanism.svg`):
  `python revision_20261129_R2/figure1_mechanism/source/build_fig1_v3.py fig1_mechanism.svg`.
- `source/figkit.py` holds the shared drawing toolkit (canvas, palette, text
  with measured bounding boxes, glyphs). Text widths use the Comic Sans MS and
  Times New Roman font files from `C:/Windows/Fonts/`.
- `source_data/fold_groups.csv` lists evaluable UK blocks per site-device group
  and outer fold; `source_data/thumbnails.json` holds the three example blocks
  shown as thumbnails (raw CF1 and reference daily means, seven pre-assessment
  audit days and the 30-day assessment block). `source/prepare_data.py` derives
  both from the saved scores and the processed daily table; the daily table
  itself is built from the public datasets and is not redistributed here.
- The PDF, PNG and TIFF were exported after importing the SVG into Adobe
  Illustrator; text remains editable and no raster images are embedded.

The figure contains no new analysis: fold sizes and thumbnail series are read
from existing inputs, and the bars, queue and scatter glyphs are schematic.
