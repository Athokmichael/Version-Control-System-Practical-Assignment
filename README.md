# Version control practical: supply-chain models

This project compares nine traditional classifiers and seven traditional regressors with feed-forward neural networks on four DataCo tasks: suspected fraud, late delivery, sales, and order quantity. Dummy baselines help interpret the scores. It includes full-data exploratory analysis and RFM customer segmentation.

The [source assignment and notebook](https://github.com/Peter26JumaOchieng/Version-Control-System-Practical-Assignment) provide the brief and reference workflow. This repository contains a portable implementation. Despite the source notebook's filename, its neural networks use Dense layers, not recurrent layers; this implementation uses scikit-learn multilayer perceptrons.

## Existing application (preserved)

The original working command and its dependencies are retained unchanged:

```bash
python -m pip install -r requirements.txt
python src/run_assignment.py --rows 30000
```

Its original checked-in outputs remain in `results/`, and its report remains in `docs/findings.md`. You can continue using your existing environment. The enhanced evaluation is an additional command with separate dependencies and outputs.

## Enhanced evaluation setup and run

Use Python 3.10–3.13 in a separate virtual environment:

```bash
python3 -m venv .venv-evaluation
# macOS/Linux:
source .venv-evaluation/bin/activate
# Windows PowerShell instead: .venv-evaluation\Scripts\Activate.ps1
python -m pip install -r requirements-evaluation.txt
python src/download_data.py
python src/run_evaluation.py --rows 30000
python -m unittest discover -s tests -v
```

On macOS, LightGBM and XGBoost need an OpenMP runtime (`brew install libomp`). Install the native dependencies for your Python architecture. Python packages are pinned in requirements-evaluation.txt; the exact environment used for results is recorded in evaluation-results/summary.json and requirements-evaluation-lock.txt.

If the automated dataset download fails, download `DataCoSupplyChainDataset.csv` from the publisher and place it in `data/`. The downloader validates SHA-256 and offers an explicitly selected mirror fallback. The CSV is excluded from Git.

```bash
python src/download_data.py --mirror
python src/run_evaluation.py --rows 5000 --output results-small
python src/run_evaluation.py --rows 0 --folds 3 --data /path/to/DataCoSupplyChainDataset.csv --output /path/to/results
```

`--rows 0` uses all rows and can take much longer. Descriptive analysis always uses the full CSV. Models use a deterministic row sample, then an 80/20 split that keeps each Order Id in one partition. All four tasks share that split. Three-fold CV uses training data only and also keeps orders separate. These are recorded order-item rows, not 180,519 distinct orders.

## Outputs and interpretation

- [Measured findings](evaluation-results/findings.md): generated model comparisons and limitations.
- `evaluation-results/classification_metrics.csv`: accuracy, precision, recall, F1, average precision and confusion counts for both classification tasks.
- `evaluation-results/regression_metrics.csv`: MAE and RMSE for sales and quantity.
- `evaluation-results/cross_validation.csv`: fold means, standard deviations and convergence warning counts for every model and task.
- `evaluation-results/analysis/`: missing values, correlations, sales trends, payment patterns, losses, fraud and delivery breakdowns, and aggregate RFM segments.
- `evaluation-results/analysis.png` and `evaluation-results/model_comparison.png`: plots.
- `evaluation-results/summary.json`: input checksum, package versions, features, split sizes and CV-selected models.
- [Completion audit](docs/completion-audit.md): original gaps, changes and execution evidence.
- [Version control notes](docs/version-control.md): concepts and practical workflow.

Only explicit pre-shipment features are used. Actual shipping days, statuses, risk labels, identifiers, personal names and outcome-derived monetary fields are excluded. Categorical encoders, imputers and scalers fit inside each CV fold. Regression excludes both quantity and sales as predictors, preventing reconstruction from price × quantity or line totals. Neural regression also scales its target within each training fold.

Class imbalance makes fraud accuracy misleading. Select classifiers by training CV F1 and inspect holdout precision, recall and confusion counts. Select regressors by training CV RMSE. The test set is reserved for reporting. This is a same-population experiment, not a future-demand forecast or production fraud detector. Convergence warnings and limitations are retained in the generated report.

RFM uses the day after the last recorded order as its reference, distinct Order Id counts for frequency, and the sum of Order Item Total for monetary value. Names and individual customer records are not exported. Higher scores mean more recent, frequent and valuable purchasing. Aggregate segment labels are descriptive rules.

## Dataset attribution

Constante, F., Silva, F., & Pereira, A. (2019). *DataCo SMART SUPPLY CHAIN FOR BIG DATA ANALYSIS*, Version 5. Mendeley Data. [DOI: 10.17632/8gx2fvg2k6.5](https://data.mendeley.com/datasets/8gx2fvg2k6/5). Licensed CC BY 4.0. The raw dataset is not committed. Analyses and derived tables here are based on that dataset.
