# Version control practical: supply-chain models

Author: Athok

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
