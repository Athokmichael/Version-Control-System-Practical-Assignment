# Project completion audit

Audit date: 7 December 2026.

## Scope and source evidence

The published [assignment README](https://github.com/Peter26JumaOchieng/Version-Control-System-Practical-Assignment/blob/472ec5337c37b4a3acd955210750b2ba9e03f84d/README.md) requires nine named classical classifiers, seven named classical regressors, comparison with neural networks, fraud and late-delivery classification, sales and quantity regression, the stated evaluation metrics, version-control concepts, and documented findings. Its accompanying notebook also demonstrates exploratory analysis and RFM customer segmentation. These documents were treated as project evidence, separately from the user's instruction to audit, complete, run and publish this repository. No additional instructor rubric was supplied.

This is a machine-learning practical managed using Git; it is not an implementation of a new version-control engine.

## Compatibility preserved

The existing `src/run_assignment.py`, `requirements.txt`, `results/` files and `docs/findings.md` are retained byte-for-byte from the previous repository version. The enhanced workflow is opt-in through `src/run_evaluation.py`, `requirements-evaluation.txt`, a separate virtual environment, and `evaluation-results/`. Existing commands and results are preserved. The preserved entrypoint was rerun successfully on 30,000 real rows after separating the enhanced application; see [compatibility run log](evidence/preserved-entrypoint-run.log). Compatibility was tested here; the creator’s own environment must still be checked after pulling.

## What was missing or incorrect

| Area | Prior state | Completed change |
| --- | --- | --- |
| Required models and targets | All named classical families and MLP neural networks were already present in the submitted script | Retained all models on all four tasks, with baselines added |
| Outcome leakage | Actual shipping duration was available to the late predictor; regression inputs contained algebraically related target totals | Explicit feature allowlists exclude observed shipping duration, statuses, risk labels, IDs, personal names, profits and target-derived totals; sales and quantity are both excluded from regression inputs |
| Repeated order lines | Random row splits could put the same order in training and test | One shared order-group holdout; group-separated CV |
| Preprocessing | Label encoders fitted on the entire file; CV received data already scaled on all training rows | Imputation, encoding and scaling fitted within training partitions and each CV fold; unseen categories handled |
| Cross-validation | Only the test-selected fraud model was cross-validated, with accuracy | Every model and task is cross-validated; selection uses training CV F1 or RMSE |
| Rare fraud | Most models predicted no fraud; accuracy obscured this | Majority baseline, balanced weights for supported classifiers, precision, average precision, confusion counts and positive support |
| Exploratory analysis | A few totals were exported; most notebook analysis was absent | Missing values, correlations, market/region/category sales, quarterly and calendar trends, payment patterns, losses, fraud and late-delivery breakdowns, shipping rates, and plots |
| Customer segmentation | Absent in submitted script | RFM aggregates with distinct-order frequency, single-count line totals and consistent higher-is-better scores |
| Reproducibility | Unpinned packages, manual dataset preparation, static findings | Pinned dependencies, environment snapshot, checksum-verified downloader, CLI paths, generated findings, tests and execution evidence |
| Reporting | 180,519 rows called orders; high scores overstated predictive value | Distinguishes 180,519 order-item rows from 65,752 orders; documents task definition, baselines, warnings and limits |
| Git documentation | Basic concepts present | Added concrete branch/commit/push/review workflow and corrected offline Subversion wording |

The source notebook's name contains “rnn”, but its networks are Sequential/Dense feed-forward networks. The published brief asks for neural networks, not a recurrent architecture. MLPs satisfy that stated requirement; recurrent/time-series forecasting is not claimed.

## Original application check

Two original artifacts were checked, to avoid confusing the assignment reference with the submitted solution:

1. **Reference notebook**, upstream commit `472ec5337c37b4a3acd955210750b2ba9e03f84d`: executed its unchanged code cells in order in the isolated environment. It stopped in cell 6 with `ModuleNotFoundError: No module named 'keras'`. It has no dependency manifest. Source inspection also found `tensorflow_core.estimator`, the removed pandas `weekday_name` API, and a Kaggle-specific input path. It did not complete an end-to-end run. See [execution log](evidence/original-notebook-run.log). Its stored historical outputs are not presented as a fresh run.
2. **Submitted application**, target commit `7cc985b24e2591e7e99af30634c6e44787f1e690`: ran its unchanged `src/run_assignment.py --rows 30000` against the real full DataCo file. It reached `TRAINING_COMPLETE` and reproduced the earlier headline results. See [baseline execution log](evidence/baseline-run.log), [classification outputs](evidence/classification_metrics.csv), [regression outputs](evidence/regression_metrics.csv) and [summary](evidence/baseline-summary.json). Matrix-multiplication runtime warnings and one neural-network convergence warning were emitted; they remain in the log.

## Completed application check

Command: `python src/run_evaluation.py --rows 30000` with the pinned packages and a project-local ARM OpenMP library on macOS.

The completed application reached `TRAINING_COMPLETE` using the real dataset. It generated scores for 22 classification combinations and 18 regression combinations, including baselines; all 40 combinations have three-fold training CV. No order overlaps the holdout partitions. The deterministic sample yields 23,924 training rows and 6,076 test rows. Descriptive analysis uses all 180,519 rows, and RFM covers 20,652 customer IDs.

Five automated tests passed: unseen categories with training-only preprocessing, exclusion of leaked outcomes and target proxies, order separation, correct RFM aggregation, and required model coverage. The CLI also rejects negative row counts. Plots were rendered and visually inspected. Dataset download verification was exercised on the real CSV; publisher download requests returned HTTP 403, so a public mirror was used. Its LF checksum is `994b3c8d24049cc46bf20e8161fedece9a9b95376cc0dc929921d76cf6b9bc0d`; converting line endings back to CRLF exactly matches the publisher's SHA-256 `fa6d022ed437155e1a2f0378710602848703c8a7f203f7ff5d77805bf8480aa6`.

See [new execution log](evidence/completed-run.log), [test log](evidence/tests.log), [measured findings](../evaluation-results/findings.md), [CV outputs](../evaluation-results/cross_validation.csv) and [run provenance](../evaluation-results/summary.json). Numerical runtime warning messages and counts are retained per model; predictions and CV scores are checked for finite values. These warnings warrant independent numerical-environment verification before relying on fine score differences.

## Remaining limitations and unperformed work

- The unchanged reference notebook has not completed a fresh end-to-end run. The portable enhanced application provides that workflow; the audit does not claim to have repaired and rerun the legacy notebook itself.
- The full 180,519-row model-training run was not performed. Models were evaluated on 30,000 deterministic real rows, and `--rows 0` supports the full run. Full-data descriptive analysis was performed.
- Fraud performance remains weak: the selected model's holdout F1 is approximately 16.24%, with many false alarms. This is a measured result, not an omitted model. Most other fraud models, including the MLP, detect few or no positives.
- The best trained late-delivery models do not beat the majority baseline on positive-class F1 in this holdout, although their accuracy and precision differ. Baselines remain visible rather than treating a trained model's score as proof of improvement.
- This is a same-population comparison, not a future-period demand forecast, new-customer benchmark, or production-ready detector. Hyperparameter optimization, deployment and recurrent networks were not requirements in the supplied brief and are not claimed.
- Real teammate participation and a fresh external review cannot be manufactured by an automated implementation. Workflow instructions and Git history support review; a team must supply actual collaboration evidence if an instructor requires it.
