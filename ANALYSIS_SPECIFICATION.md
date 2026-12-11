# Analysis protocol

This document describes the settings used to produce the article's result tables and figures. The analyses were developed during manuscript revision using the existing study data.

## Daily data and assessment windows

Sensor and reference daily means are calculated separately. Each requires 18 valid hourly values. Assessment uses non-overlapping 30-calendar-day windows with at least 23 sensor days, preceded by a 14-day history. Conformity labels require at least 23 paired sensor–reference days. Prior-reference budgets use available paired dates within the preceding 14 days.

## Calibration and conformity models

Six calibration pipelines are evaluated: uncorrected CF1, the published EPA correction, ordinary linear regression, ridge regression, random forest and histogram gradient boosting. The composite conformity target combines slope, intercept, linearity and error requirements. Classifier hyperparameters and the target definition are shared across domains.

UK evaluation uses five GroupKFold folds by site-device group. Calibration predictions and learned features are rebuilt within each training fold; target-site and target-device records are excluded when constructing a group's calibration outputs. The models fitted on UK data are then applied to India and the United States.

## Ranking comparisons

The conformity classifier is compared with logistic regression, a training-set pipeline prior, source-support and prior-reference heuristics, predicted RMSE, predicted absolute bias and predicted normalized constraint violation. Error-regression targets are used for training, while predictions are constructed from the permitted features.

Feature analyses cover pipeline identity (I), sensor and environmental context (E), output summaries (P), their seven nonempty combinations, and variants excluding month, valid-hour and channel fields, or prior-reference features. These analyses share the UK outer folds.

## Deployment policies

Prior-reference budgets are `B=0,1,3,7` days. Review fractions are `q=0.05,0.10,0.20,0.30`. Reference days are shared across calibration variants within a deployment.

Policy comparisons use matched deployment blocks and distinguish candidate ranking, one-product-per-deployment nomination, review precision and overall product yield. Fixed-pipeline selection uses the UK training groups. The nomination-and-review policy selects the highest-scoring candidate per block, then orders those nominees by score. Fixed EPA retains the EPA candidate and evaluates score ordering and unranked review separately.

## EPA and within-pipeline analyses

The U.S. sensitivity analyses first remove EPA candidates from the saved scores, then fit the UK scoring model with both EPA candidates and EPA-derived disagreement features excluded. Within-pipeline and budget-specific results provide the corresponding ranking comparisons.

## Uncertainty estimates

Principal ranking and policy comparisons use 2,000 paired bootstrap replicates. Clusters are UK site-device groups and U.S. collocation identifiers. Indian intervals use assessment blocks conditional on the three observed site aggregates, accompanied by site-cluster sensitivity results. Leave-one-cluster-out summaries and fully rebuilt UK leave-one-group-out evaluation are also included.

Label stability uses paired circular moving-block resampling within each assessment window, with block lengths of 3 and 5 days and 500 replicates per setting. Outputs include per-criterion 95% percentile intervals and the frequency of satisfying the composite target.

## Sensitivity settings

- Conformity thresholds: slope half-width 0.30/0.35/0.40; absolute intercept 4.5/5/5.5; R² 0.68/0.70/0.72; RMSE 6.5/7/7.5; NRMSE 27/30/33%. One-at-a-time and joint settings are reported alongside the primary definition.
- Reference perturbations describe the stated input scenarios. The moving-block intervals measure finite-sample stability of the empirical criteria.
- QUANT A/B channel screening uses both an absolute daily difference above 5 µg/m³ and a relative difference above 61%. The Indian release does not provide the raw channel records for this analysis.
- Daily-processing sensitivity applies a 22-of-24-hour sensor-day threshold to the UK and India. U.S. daily records retain their source quality control. The common-feature model removes valid-hour and channel fields absent from the U.S. release.
- Measured assessment RMSE and bias provide reference-assisted ranking comparisons. Additional analyses omit the R² criterion and group blocks by within-window reference variability.
- The earlier logistic model and ridge coefficients are examined using the saved model and feature definitions. Prior-reference shrinkage coefficients are 0.25, 0.50 and 0.70.

Result tables and figure inputs are in `revision_20261029/results/`; review-queue summaries are in `revision_20261129_R2/results/`.
