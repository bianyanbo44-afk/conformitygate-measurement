# ConformityGate

ConformityGate ranks completed 30-day PM2.5 sensor data products for quality review. It combines a protocol-based conformity target with a machine-learning score, so that products from different calibration pipelines can be compared in a common review queue.

This repository accompanies [ConformityGate: Machine learning for cross-domain quality ranking of low-cost PM2.5 sensor data products](https://doi.org/10.1016/j.measurement.2026.124156), published in *Measurement*.

**[Code archive](https://doi.org/10.5281/zenodo.25082813)** · **[Article](https://doi.org/10.1016/j.measurement.2026.124156)**

## Getting started

Use Python 3.12 and install the dependencies in a virtual environment:

```sh
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
```

Download the three datasets listed below, place them in `data/raw/`, then run:

```sh
python run_revision.py
```

The workflow prepares daily data, constructs deployment windows, fits the UK models, evaluates their rankings in the UK, India and United States, and exports the result tables and figures. Large files stored in `.artifact_parts/` are assembled automatically. To assemble them separately, run `python materialize_artifacts.py`.

The analysis uses NumPy 1.26.4, pandas 2.2.3, SciPy 1.16.3 and scikit-learn 1.3.2. Figure fonts and rendering can vary across platforms.

## Data

Download the input files from their original repositories:

| Dataset | Source | Repository path |
|---|---|---|
| QUANT sensor data | [Zenodo](https://doi.org/10.5281/zenodo.10775692) | `data/raw/quant/QUANT_SensorSystems_hourly.csv` |
| QUANT reference data | [Zenodo](https://doi.org/10.5281/zenodo.10775692) | `data/raw/quant/QUANT_Reference_hourly.csv` |
| India | [Berkeley](https://doi.org/10.6078/D1RQ70) | `data/raw/india/Campmier_Manuscript_Data.xlsx` |
| U.S. EPA | [EPA](https://doi.org/10.23719/1522388) | `data/raw/epa_us/Data_DevelopmentUSPAcorrection_210408/Full24hrdataset.csv` |

The raw files remain with their original providers and retain their licences. `raw_data_manifest.json` lists the file hashes used in the analysis. The Indian workbook contains three site aggregates derived from seven PurpleAir units.

## Repository guide

| Location | Contents |
|---|---|
| `run_revision.py` | Main entry point |
| `revision_20261029/src/` | Data preparation, model fitting, ranking, sensitivity analyses and figure generation |
| `revision_20261029/results/` | Saved scores, models, result tables and figure data |
| `revision_20261029/manuscript/figures/` | PDF, SVG, PNG and TIFF figure exports |
| `revision_20261129_R2/src/` | Review-queue summaries |
| `revision_20261129_R2/results/` | Review counts and policy comparisons |
| `revision_20261129_R2/figure1_mechanism/` | Figure 1 drawing code and input data |
| `ANALYSIS_SPECIFICATION.md` | Analysis settings and evaluation protocol |
| `archive/submitted_specification.zip` | Earlier model specification and results used for methodological comparisons |

## Reproducing the review-policy tables

The saved scores can be used to reproduce the policy summaries without fitting the models again:

```sh
python verify_review_policies.py
python revision_20261129_R2/src/queue_identifiers_r2.py
```

`B` denotes the number of prior reference days per deployment; `q` denotes the fraction of deployments reviewed. The nomination-and-review policy selects the highest-scoring product in each deployment, then orders the selected products by score. The fixed-EPA policy keeps the EPA product in every deployment and can use either score ordering or unranked review.

At `B=0`, the U.S. review queues are:

| Policy | Top 5%: 12 blocks | Top 10%: 24 blocks | Top 20%: 47 blocks |
|---|---:|---:|---:|
| Score nomination and ordering | 10/12 (83.33%) | 20/24 (83.33%) | 32/47 (68.09%) |
| Fixed EPA, score ordering | 6/12 (50.00%) | 17/24 (70.83%) | 28/47 (59.57%) |
| Fixed EPA, unranked review | 56.28% | 56.28% | 56.28% |

The 27.06-percentage-point gains at 5% and 10% compare nomination-and-review with unranked fixed-EPA review. Their paired 95% intervals are 11.56–48.06 and 3.90–39.79 points. These queues include 6, 15 and 24 of the 40 U.S. collocation identifiers. Overall product yield is reported separately in `deployment_policies.csv`.

## Using the score

The score supports review of completed sensor products. Establishing a product's historical conformity requires reference observations from the same assessment period, with at least 23 paired daily means under the study protocol. A later co-location provides evidence about subsequent performance.

The evaluated domains are the UK, India and United States. The Indian dataset contains 17 assessment blocks from three site aggregates; its sensitivity results are included in `revision_20261029/results/`. `ANALYSIS_SPECIFICATION.md` describes the validation groups, uncertainty estimates and processing sensitivities.

## Citation and licence

Please cite the [article](https://doi.org/10.1016/j.measurement.2026.124156) and the [code archive](https://doi.org/10.5281/zenodo.25082813). Citation metadata are provided in `CITATION.cff`.

The analysis software is released under the MIT licence. Third-party data and materials retain their original licences and attribution.
