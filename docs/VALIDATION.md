# Validation record

Local verification date: 2026-12-07. Environment and source hashes are in `reports/initial/provenance.json` and `configs/datasets.json`.

## Round 2: executed checks

All three public-data analyses were completed on 2026-12-07 (America/Los_Angeles). Reports, 10 inspected PNG figures, aggregate metrics and source/software provenance are in [reports/round2](../reports/round2/README.md).

- The complete local suite passed: **25 tests**, including the original 10 and 15 new safeguards for nested person/date separation, permutation labels, held-person predictions, midnight alignment, unknown event masks, source-table pairing, statistical reproduction and parallel-run failure isolation.
- Saliva: executed five seeds of nested validation under both subject and date splits, feature/missingness sensitivity analyses, 99 complete-pipeline permutations for each primary dataset, and frozen source-only TSST-to-MAST transfer. Checked the raw/recode label agreement and numerical rounding; the article's one-person allocation discrepancy remains unresolved. Final complete analysis ran without convergence warnings.
- Sleep: all 75 files for the complete 25-person UCDDB cohort matched the fixed official SHA-256 manifest; decoded 173.36 hours. Executed two 25-fold leave-one-person-out models, 1,000 person-bootstrap draws and 20 full refits after shifting both labels and unknown masks together. Verified that omitted trailing seconds contain no confirmed events.
- Skin: downloaded and hashed the original workbook; extracted 61 paired participants / 244 measurements, reproduced its cached delta and paired-test results, and executed 20,000 person-bootstrap draws plus 100,000 sign flips. Audited inconsistent sample-count and treatment-allocation descriptions rather than silently resolving them.
- Ran the shared orchestration command on the complete skin analysis; its independent-failure behavior is covered by a real subprocess test. The three complete analyses were run concurrently through their separate track commands.
- Confirmed final analysis-script hashes against each report's provenance. Sleep provenance separately records its full-analysis version and final display-only rendering update. Raw data, participant-level features and predictions stay in ignored directories.

CI installs the sleep decoder as well as the optional XGBoost backend and repeats the complete software suite. CI does not download or rerun the large scientific analyses; real-data results and software-test status are distinct evidence.

## Round 1: executed checks (archive)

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

## Current boundaries

- No independent clinical validation, prospective prediction, personal calibration, universal stress score or cost estimate has been established.
- Exploratory MAST transfer is complete; paper/source allocation reconciliation and exact protocol/time alignment remain unresolved. It validates neither sAA nor the full panel.
- Repeated nested validation and missingness sensitivity are complete. Exact per-sample circadian timing, true assay-batch sensitivity and subjective-score time alignment require additional metadata.
- Sleep event-window prediction does not establish real HSAT quality-detection accuracy or reduced repeat testing. Skin paired readings do not establish facial-mask sensor accuracy or treatment superiority.
- No participant-level source data, split membership or predictions are included in the Git commit.
- GitHub run status should be checked on the exact pushed commit; a local test pass is not evidence that a remote run passed.
