# Initial public-data benchmark

Exploratory internal validation. No clinical or universal-stress claim.

Intervals resample participants from existing out-of-fold predictions; they do not include model-refitting uncertainty. Multiple panel/model comparisons are exploratory.

Panel size counts included assays, not nonzero fitted coefficients. Regularization and tied inner scores can produce identical predictions across panels. Inclusion frequency alone does not establish biomarker value.

## academic4 / elasticnet

81 participants; 81 observations. 5 outer / 3 inner folds; seed 20261207.

| Panel | MAE | Conditional 95% interval | Improvement vs cortisol | Paired interval |
|---|---:|---|---:|---|
| covariates | 9.690 | [8.119, 11.028] | -0.024 | [-0.146, +0.081] |
| cortisol | 9.666 | [8.184, 11.012] | +0.000 | [+0.000, +0.000] |
| selected_1 | 9.735 | [8.194, 11.072] | -0.069 | [-0.250, +0.084] |
| selected_2 | 9.649 | [8.151, 10.992] | +0.017 | [-0.036, +0.067] |
| selected_3 | 9.666 | [8.184, 11.012] | +0.000 | [+0.000, +0.000] |
| all_4 | 9.666 | [8.184, 11.012] | +0.000 | [+0.000, +0.000] |

Positive improvement means higher AUROC or lower MAE. Panel identities are selected inside each outer training set, not on held-out people.

## academic4 / xgboost

81 participants; 81 observations. 5 outer / 3 inner folds; seed 20261207.

| Panel | MAE | Conditional 95% interval | Improvement vs cortisol | Paired interval |
|---|---:|---|---:|---|
| covariates | 9.729 | [8.180, 11.065] | +0.319 | [+0.010, +0.641] |
| cortisol | 10.048 | [8.521, 11.484] | +0.000 | [+0.000, +0.000] |
| selected_1 | 10.006 | [8.596, 11.410] | +0.042 | [-0.823, +0.834] |
| selected_2 | 10.604 | [8.986, 12.178] | -0.556 | [-1.469, +0.345] |
| selected_3 | 10.670 | [9.075, 12.227] | -0.622 | [-1.452, +0.221] |
| all_4 | 10.297 | [8.748, 11.702] | -0.249 | [-0.907, +0.430] |

Positive improvement means higher AUROC or lower MAE. Panel identities are selected inside each outer training set, not on held-out people.

## tsst / elasticnet

144 participants; 720 observations. 5 outer / 3 inner folds; seed 20261207.

| Panel | AUROC | Conditional 95% interval | Improvement vs cortisol | Paired interval |
|---|---:|---|---:|---|
| covariates | 0.478 | [0.386, 0.569] | -0.153 | [-0.270, -0.037] |
| cortisol | 0.631 | [0.552, 0.706] | +0.000 | [+0.000, +0.000] |
| cortisol_saa | 0.656 | [0.577, 0.729] | +0.025 | [-0.005, +0.058] |

Positive improvement means higher AUROC or lower MAE. Panel identities are selected inside each outer training set, not on held-out people.

## tsst / xgboost

144 participants; 720 observations. 5 outer / 3 inner folds; seed 20261207.

| Panel | AUROC | Conditional 95% interval | Improvement vs cortisol | Paired interval |
|---|---:|---|---:|---|
| covariates | 0.480 | [0.389, 0.571] | -0.100 | [-0.172, -0.027] |
| cortisol | 0.580 | [0.499, 0.665] | +0.000 | [+0.000, +0.000] |
| cortisol_saa | 0.591 | [0.512, 0.673] | +0.011 | [-0.018, +0.039] |

Positive improvement means higher AUROC or lower MAE. Panel identities are selected inside each outer training set, not on held-out people.
