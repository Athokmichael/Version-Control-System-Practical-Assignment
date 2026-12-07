# Measured findings

Full dataset: 180,519 order-item rows, 65,752 unique orders and 53 columns. Models use 30,000 sampled rows (seed 42). Counts below use the full file.

Suspected fraud: 4,062 rows (2.25%); late delivery: 98,977 rows (54.83%). Negative benefit totals -3,883,547.35; this is recorded negative profit, not a causal estimate of lost revenue.

RFM analysis covers 20,652 customer IDs. Frequency counts distinct orders; monetary value sums Order Item Total once per line. Recency is measured from the day after the dataset's latest date. Larger RFM scores indicate stronger engagement. Segment names are descriptive rules, not learned or validated customer classes.

![Full-data analysis](analysis.png)

The final quarter is incomplete: the dataset stops in January 2018. Its lower total does not establish a full-quarter sales decline. Shipping-mode rates are descriptive and do not establish that changing shipping mode causes a change in lateness.

## Evaluation protocol

All four tasks share an 80/20 order-group split. No Order Id occurs in both training and test sets. Cross-validation uses training rows only, with order groups separated and preprocessing fitted again within each fold. Models are selected by training CV F1 for classifiers and CV RMSE for regressors; the holdout is reserved for reporting. Classification metrics are percentages; AP is a fraction, and regression errors use original target units.

Only the explicit pre-shipment inputs in summary.json are used. Actual shipping days, statuses, risk labels, identifiers, names, profits and monetary totals derived from the regression targets are excluded. Both regression tasks exclude quantity and sales as predictors. Categorical inputs use training-fitted ordinal encoding; this imposes an ordering and is a limitation for linear/distance models. Several classifiers use balanced class weights to address rare fraud. Neural networks are feed-forward MLPs, matching the Dense architecture in the source notebook; they are not recurrent models.

The split measures new orders drawn from the same recorded population. Customers and products may recur; this is not a future-period, new-customer, or operational deployment validation. Suspected-fraud labels are not proof of actual fraud.

## Fraud

Selected by training cross-validation: **Gaussian Naive Bayes**.

| model | accuracy | precision | recall | f1 | tn | fp | fn | tp | average_precision | positive_test_rows |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Majority baseline | 97.5971 | 0.0000 | 0.0000 | 0.0000 | 5930 | 0 | 146 | 0 | 0.0240 | 146 |
| Logistic Regression | 75.1975 | 8.8324 | 100.0000 | 16.2312 | 4423 | 1507 | 0 | 146 | 0.0998 | 146 |
| Linear Discriminant Analysis | 97.5971 | 0.0000 | 0.0000 | 0.0000 | 5930 | 0 | 146 | 0 | 0.0989 | 146 |
| Gaussian Naive Bayes | 75.2140 | 8.8378 | 100.0000 | 16.2403 | 4424 | 1506 | 0 | 146 | 0.0931 | 146 |
| Support Vector Machine | 75.1975 | 8.8324 | 100.0000 | 16.2312 | 4423 | 1507 | 0 | 146 | 0.0993 | 146 |
| k-Nearest Neighbors | 97.5477 | 0.0000 | 0.0000 | 0.0000 | 5927 | 3 | 146 | 0 | 0.0313 | 146 |
| Random Forest | 95.1448 | 9.2896 | 11.6438 | 10.3343 | 5764 | 166 | 129 | 17 | 0.0915 | 146 |
| Extra Trees | 96.4615 | 9.4118 | 5.4795 | 6.9264 | 5853 | 77 | 138 | 8 | 0.0978 | 146 |
| Extreme Gradient Boosting | 97.5971 | 0.0000 | 0.0000 | 0.0000 | 5930 | 0 | 146 | 0 | 0.0953 | 146 |
| Decision Tree | 96.1488 | 13.9344 | 11.6438 | 12.6866 | 5825 | 105 | 129 | 17 | 0.0375 | 146 |
| Neural Network | 97.5971 | 0.0000 | 0.0000 | 0.0000 | 5930 | 0 | 146 | 0 | 0.0656 | 146 |

Holdout F1: selected model 16.24%; neural network 0.00%. Inspect recall, precision and false positives before drawing conclusions from accuracy.

## Late

Selected by training cross-validation: **Extreme Gradient Boosting**.

| model | accuracy | precision | recall | f1 | tn | fp | fn | tp | average_precision | positive_test_rows |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Majority baseline | 55.6616 | 55.6616 | 100.0000 | 71.5162 | 0 | 2694 | 0 | 3382 | 0.5566 | 3382 |
| Logistic Regression | 67.0836 | 80.2010 | 54.2578 | 64.7266 | 2241 | 453 | 1547 | 1835 | 0.7957 | 3382 |
| Linear Discriminant Analysis | 68.0711 | 78.7251 | 58.4270 | 67.0740 | 2160 | 534 | 1406 | 1976 | 0.7957 | 3382 |
| Gaussian Naive Bayes | 68.1863 | 79.1549 | 58.1609 | 67.0530 | 2176 | 518 | 1415 | 1967 | 0.7966 | 3382 |
| Support Vector Machine | 67.2482 | 79.9742 | 54.9083 | 65.1122 | 2229 | 465 | 1525 | 1857 | 0.7957 | 3382 |
| k-Nearest Neighbors | 61.3068 | 65.9548 | 63.0101 | 64.4488 | 1594 | 1100 | 1251 | 2131 | 0.6920 | 3382 |
| Random Forest | 70.3752 | 83.0409 | 58.7818 | 68.8366 | 2288 | 406 | 1394 | 1988 | 0.8325 | 3382 |
| Extra Trees | 70.5892 | 83.8354 | 58.4270 | 68.8622 | 2313 | 381 | 1406 | 1976 | 0.8300 | 3382 |
| Extreme Gradient Boosting | 70.4246 | 82.3337 | 59.6688 | 69.1925 | 2261 | 433 | 1364 | 2018 | 0.8328 | 3382 |
| Decision Tree | 62.3930 | 66.5261 | 65.2868 | 65.9006 | 1583 | 1111 | 1174 | 2208 | 0.6275 | 3382 |
| Neural Network | 70.3259 | 81.3917 | 60.5263 | 69.4251 | 2226 | 468 | 1335 | 2047 | 0.8295 | 3382 |

Holdout F1: selected model 69.19%; neural network 69.43%. Inspect recall, precision and false positives before drawing conclusions from accuracy.

## Sales

Selected by training cross-validation: **Random Forest**.

| model | mae | rmse |
| --- | --- | --- |
| Mean baseline | 95.9616 | 130.9282 |
| Lasso | 54.2253 | 74.8461 |
| Ridge | 54.2005 | 74.8538 |
| Light Gradient Boosting | 38.5321 | 63.1162 |
| Random Forest | 38.0791 | 62.7257 |
| Extreme Gradient Boosting | 41.4820 | 63.7876 |
| Decision Tree | 48.3975 | 86.8635 |
| Linear Regression | 54.2000 | 74.8539 |
| Neural Network | 45.2487 | 66.1377 |

Holdout RMSE: selected model 62.7257; neural network 66.1377. Lower error is better.

## Quantity

Selected by training cross-validation: **Random Forest**.

| model | mae | rmse |
| --- | --- | --- |
| Mean baseline | 1.2656 | 1.4534 |
| Lasso | 0.9688 | 1.2095 |
| Ridge | 0.9330 | 1.1875 |
| Light Gradient Boosting | 0.6880 | 1.0608 |
| Random Forest | 0.6779 | 1.0582 |
| Extreme Gradient Boosting | 0.7399 | 1.0951 |
| Decision Tree | 0.8995 | 1.5182 |
| Linear Regression | 0.9330 | 1.1875 |
| Neural Network | 0.7568 | 1.0867 |

Holdout RMSE: selected model 1.0582; neural network 1.0867. Lower error is better.

## Limitations

0 convergence warnings and 1443 numerical runtime warnings were recorded across fits; see cross_validation.csv for counts and messages by model. Runtime warnings about matrix multiplication occurred in this macOS numerical environment; predictions and CV metrics were checked for finite values, but an independent environment rerun is advisable before relying on numerical precision. No hyperparameter search, future-period backtest, or production deployment is claimed. Baselines and CV dispersion accompany scores to make weak performance visible. Earlier checked-in scores used outcome-derived inputs and are not comparable to these stricter experiments.
