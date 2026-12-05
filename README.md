# Version control practical: supply-chain models

This project compares nine classifiers and seven regressors with neural networks on the DataCo Global supply-chain dataset. The same rows are used for fraud detection, late-delivery prediction, sales prediction, and order-quantity prediction.

## Dataset

Constante, F., Silva, F., & Pereira, A. (2019). *DataCo SMART SUPPLY CHAIN FOR BIG DATA ANALYSIS* (Version 5). Mendeley Data. https://doi.org/10.17632/8gx2fvg2k6.5

The file `DataCoSupplyChainDataset.csv` is licensed CC BY 4.0. Download it from Mendeley and place it at `data/DataCoSupplyChainDataset.csv`. It is not stored in Git.

## How to run

```powershell
python -m pip install -r requirements.txt
python src/run_assignment.py --rows 30000
```

`--rows 0` trains on every transaction. The checked-in metrics use 30,000 rows drawn with `random_state=42`, because training all nine classifiers and seven regressors on all 180,519 rows is too slow for a practical session. Descriptive counts in `results/summary.json` still use the full file.

## Troubleshooting

**`FileNotFoundError: data/DataCoSupplyChainDataset.csv`**
The dataset is not stored in Git. Download it from Mendeley (https://doi.org/10.17632/8gx2fvg2k6.5) and place it at `data/DataCoSupplyChainDataset.csv`. Run the script from the project root folder, because the path is relative.

**`UnicodeDecodeError` when reading the CSV**
The file is commonly not UTF-8. If you load it in your own code or notebook, use `pd.read_csv(path, encoding="latin-1")`.

**`ModuleNotFoundError` (for example `xgboost` or `lightgbm`)**
Install the requirements in the same Python you use to run the script:
```
python -m pip install -r requirements.txt
```
If you use a virtual environment, activate it first.

**`python` is not recognised**
Try `python3` (macOS/Linux) or `py` (Windows).

**LightGBM or XGBoost fails to install or import on macOS**
Install the OpenMP library with `brew install libomp`, then reinstall the package.

**Training is very slow or runs out of memory**
Use fewer rows, for example `python src/run_assignment.py --rows 10000`. The checked-in metrics use 30,000 rows. Using `--rows 0` trains on all 180,519 rows and can take a long time.

**My metrics differ from the ones in `results/`**
Check that you used the same `--rows` value (30000) and that `random_state=42` has not been changed. Different library versions can also shift results slightly, so install from `requirements.txt` without upgrading packages.

**Git: the CSV shows up in `git status`**
Make sure `.gitignore` contains `data/`. If the file is already staged, run `git restore --staged data/DataCoSupplyChainDataset.csv`.

**Git: push rejected because a file is too large**
GitHub rejects files over 100 MB. Do not commit the dataset. If it was already committed, remove it from history before pushing (ask a teammate or the instructor for help).

**Git: merge conflict in `results/` or `docs/findings.md`**
Resolve conflicts in the code first, then rerun `python src/run_assignment.py --rows 30000` and commit the regenerated results. Do not merge metric numbers by hand.

## What is compared

Classifiers, scored with accuracy, recall, and F1 on the fraud class and on late delivery:

- Logistic Regression
- Linear Discriminant Analysis
- Gaussian Naive Bayes
- Support Vector Machine
- k-Nearest Neighbors
- Random Forest
- Extra Trees
- Extreme Gradient Boosting
- Decision Tree
- Neural Network (multilayer perceptron)

Regressors, scored with mean absolute error and root mean square error for sales and for order quantity:

- Lasso
- Ridge
- Light Gradient Boosting
- Random Forest
- Extreme Gradient Boosting
- Decision Tree
- Linear Regression
- Neural Network (multilayer perceptron)

Label columns that would give the answer away are removed before training: delivery status, late-delivery risk, and order status. Fraud and late delivery are also kept out of each other's feature sets.

## Version control

See `docs/version-control.md` for the difference between local, centralized, and distributed version control, and `docs/findings.md` for the measured results.

## Source brief

The practical brief is the public repository [Version-Control-System-Practical-Assignment](https://github.com/Peter26JumaOchieng/Version-Control-System-Practical-Assignment). The training code in this repository was written for that brief.
