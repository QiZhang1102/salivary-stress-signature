# Data dictionary and provenance

Source snapshot checked on 2026-12-07. File URLs, expected counts and SHA-256 hashes live in `configs/datasets.json`. Hash mismatch is a hard error, not an automatic update.

## TSST

Source: [OSF](https://osf.io/6mvq7/), `Analysis/data/GARP-TSST-mastersheet.xlsx`.

144 participants, 75 stress and 69 control in the checked workbook. Seven scheduled saliva samples per participant, with assay-specific missingness. The independent sample size is 144, not 1,008.

| Source field | Meaning / transformation |
|---|---|
| VPN | Participant grouping key; never a predictor |
| Condition | Experimental stress/control target; never a predictor |
| Age, Sex, Wakeup_Time | Available covariates; sex is coded female=1/male=0 from source labels |
| Sv*_Cort | Cortisol, nmol/L; natural log of positive observed values |
| Sv*_Amylase | sAA activity, U/mL; natural log of positive observed values |
| VAS*_1 | Subjective stressed rating, 0–100; reserved for later secondary analysis |

The original [02_hormone_analysis.R](https://osf.io/download/dnqk2/) verifies the phase mapping:

| Observed visit | Source slot | Phase |
|---:|---:|---|
| 1 | Sv1 | Baseline 1 |
| 2 | Sv2 | Baseline 2 |
| 3 | Sv3 | TSST-G / control task |
| 4 | Sv4 | Early 1 |
| 5 | Sv5 | Early 2 |
| 6 | Sv8 | Late 1 |
| 7 | Sv9 | Late 2 |

Prediction uses visits 3–7. Log-change is `log(current) - log(baseline 2)`. Only an already observed baseline is used. No future trajectory average, peak or full-course area is a prediction feature. Visit indicators are identical across compared panels and represent matched experimental phases, not elapsed minutes. Exact sampling timestamps are not invented.

The dataset supplies wake-up time, not a validated per-sample time-since-waking variable. The model therefore does **not** claim complete circadian adjustment. Formal time correction needs exact collection times. Source dates/batch identifiers are not predictors, and the two assay formats are not treated as interchangeable concentrations.

## Academic four-marker

Source: [Figshare](https://plos.figshare.com/articles/dataset/_p_Analyzed_data_p_/31105899), supplementary workbook of [PLOS One e0340316](https://doi.org/10.1371/journal.pone.0340316).

81 unique participants, one record each. Four markers and the continuous outcome have no empty cells in the checked supplement. This is analyzed supplementary data; upstream exclusion/outlier choices cannot be reconstructed from this file alone.

| Source field | Model field | Units |
|---|---|---|
| Stress percentage | target | SISCO percentage, 0–100 |
| Sex | female | Covariate |
| Cortisol (ng/mL) | log_cortisol | ng/mL before natural log |
| IL-1 Beta (pg/mL) | log_il1b | pg/mL before natural log |
| PCR (ng/mL) | log_crp | Source label for C-reactive protein, ng/mL |
| IgA (ng/mL) | log_iga | ng/mL; not silently relabeled secretory IgA |

`Stress level` is derived from the outcome and must not be a predictor. Sample ID, degree program and program year are excluded from the first benchmark. Covariate-only uses sex; all marker panels retain the same covariate.

## MAST

Source: [OSF](https://osf.io/jbecx/), `Data/Recode_Data/MAST_371_20261204_Raw_Recode.xlsx`.

371 unique participants with five cortisol observations. This workbook declares an incorrect worksheet dimension (`A1`); the loader resets worksheet dimensions and uses nonempty `SubID` rows. Trailing formatted rows must not inflate the sample count.

The checked recoded file has **240 stress / 131 control**. The paper reports **241 / 130**. Do not silently modify a participant's label to force agreement. Resolve the source discrepancy before a confirmatory transfer analysis. Raw and recoded versions must not be mixed without checking the recoding notes.

Round 2 compared the current author's raw and recoded workbooks by participant: all 371 group labels agree at 240/131, while assay differences are rounding-sized. The paper discrepancy remains unresolved. An explicitly exploratory source-only TSST→MAST transfer and all single-control-relabeling sensitivity scenarios are now complete; see [round 2 results](../reports/round2/saliva/RESULTS.md). No labels were corrected to match the paper.

`Cortisol_01`–`05` are nmol/L according to the paper. This is distinct from the ng/mL units in the academic dataset. Five timepoints correspond to two baselines, immediately after the task, approximately +30 min, and approximately +60 min. Baseline change uses timepoint 2. State-anxiety/PANAS variables are available upstream but are not used as cortisol classifier inputs.

## Shared processing rules

1. Retain each cohort separately and preserve its own endpoint.
2. Check hashes, unique participant IDs, expected participant counts and label vocabulary.
3. Convert invalid/nonpositive concentrations to missing for log analysis; do not manufacture detection-limit values.
4. Fit missing-value imputation and scaling only inside training partitions. Do not impute targets.
5. Keep all longitudinal rows of one participant together in inner and outer CV.
6. Report assay-specific missingness. Do not apply the original study's all-data outlier threshold inside a prediction workflow; the first benchmark uses positive values with logs and regularization.
7. Raw data, processed individual records, subject splits and prediction rows are Git-ignored. Aggregate results are committed.
