# Validation record

Local verification date: 2026-12-07. Environment and source hashes are in `reports/initial/provenance.json` and `configs/datasets.json`.

## Executed checks

- Installed the project in an isolated Python 3.12 environment with its CLI entrypoint.
- Downloaded all three files into a clean directory using `saliva fetch`; all three SHA-256 values matched.
- Parsed 144 TSST, 81 academic and 371 MAST participants; original spreadsheet dimension and blank-tail issues do not inflate counts.
- Passed 10 tests covering participant separation in both nested-CV levels, training-only imputation/scaling, target/identifier exclusion, nonpositive values, unknown conditions, future-observation isolation, paired subject bootstrap and a complete synthetic nested panel benchmark.
- Executed full 5-outer / 3-inner-fold Elastic Net and XGBoost benchmarks on both real primary datasets with 1,000 bootstrap draws.
- Fitted both TSST mixed-effects models successfully: cortisol 1,005 observed assay rows; sAA 994 observed assay rows; 144 participants each. Both converged without captured warnings.
- Generated and visually inspected four aggregate figures.

The synthetic test validates software behavior; it is never mixed with real data or reported as biological evidence. CI repeats software tests on Ubuntu and verifies the optional XGBoost backend. Real-data downloads are intentionally not required for each CI run.

## Interpretation of the first run

TSST Elastic Net: cortisol AUROC 0.6311 versus cortisol+sAA 0.6560. The paired gain is 0.0249 with conditional 95% interval [-0.0055, 0.0579]. This is a modest exploratory signal, not a confirmed incremental effect.

Academic Elastic Net: the four-marker panel MAE is 9.666 SISCO percentage points and out-of-fold R² is -0.0069. Adding markers did not establish useful generalization in this small dataset. Some regularized models give identical predictions across panels; selected membership is not proof of a nonzero contribution.

## Boundaries

- No independent clinical validation, prospective prediction, personal calibration, universal stress score or cost estimate has been established.
- MAST transfer testing remains pending source-label/version reconciliation and pre-specified endpoint alignment.
- Exact per-sample circadian timing, assay-batch sensitivity, subjective-score time alignment and repeated nested-CV uncertainty are documented follow-up tasks.
- No participant-level source data, split membership or predictions are included in the Git commit.
- GitHub run status should be checked on the exact pushed commit; a local test pass is not evidence that a remote run passed.
