# Findings

Author: Athok

The DataCo file has 180,519 orders and 53 columns. Models were trained on 30,000 of those orders, drawn with random seed 42. Counts below use the full file. Scores use the held-out portion of the 30,000-row sample.

## What the orders show

Europe has the highest sales per customer (9,769,198), then LATAM (9,235,762), Pacific Asia (7,434,263), USCA (4,553,500), and Africa (2,061,679).

Orders with a negative benefit per order add up to a loss of 3,883,547.35.

4,062 orders are marked suspected fraud, which is 2.25% of the file. Every one of those orders was paid by TRANSFER. No suspected fraud order used cash, debit, or payment.

98,977 orders were delivered late, which is 54.83%. The categories with the most late deliveries are Cleats (13,496), Men's Footwear (12,121), Women's Apparel (11,476), Indoor/Outdoor Games (10,565), and Fishing (9,516).

## Classification

Fraud and late delivery were predicted after the original status columns were removed, so a model cannot copy the label. Accuracy, recall, and F1 are percentages. Recall and F1 use the positive class.

| Model | Fraud accuracy | Fraud recall | Fraud F1 | Late accuracy | Late recall | Late F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 97.67 | 0.00 | 0.00 | 97.48 | 100.00 | 97.76 |
| Linear Discriminant Analysis | 97.67 | 0.00 | 0.00 | 96.58 | 98.12 | 96.92 |
| Gaussian Naive Bayes | 74.68 | 100.00 | 15.56 | 85.22 | 84.63 | 86.27 |
| Support Vector Machine | 97.67 | 0.00 | 0.00 | 97.48 | 100.00 | 97.76 |
| k-Nearest Neighbors | 97.63 | 0.00 | 0.00 | 77.22 | 78.22 | 79.02 |
| Random Forest | 97.67 | 0.00 | 0.00 | 97.48 | 99.97 | 97.76 |
| Extra Trees | 97.67 | 0.00 | 0.00 | 97.48 | 100.00 | 97.76 |
| Extreme Gradient Boosting | 97.68 | 0.71 | 1.42 | 97.50 | 99.97 | 97.77 |
| Decision Tree | 95.27 | 14.29 | 12.35 | 95.80 | 95.81 | 96.16 |
| Neural Network | 97.67 | 0.00 | 0.00 | 97.40 | 99.70 | 97.68 |

Fraud is rare, so a model that never raises an alert still scores 97.67% accuracy. That is the share of genuine orders, not evidence of detection. On F1, Gaussian Naive Bayes is the best of the nine classifiers at 15.56, because it recalls every fraud order and also flags many genuine ones. The decision tree is next at 12.35. The neural network matches the majority-class accuracy and detects no fraud. Accuracy is the wrong way to rank these fraud models.

Late delivery is close to an even split, and the scores are meaningful. Extreme Gradient Boosting is the best classifier, with late-delivery F1 of 97.77. Logistic regression, the support vector machine, random forest, and extra trees are within a fraction of a point. The neural network reaches 97.68 and does not beat the gradient-boosted trees. k-nearest neighbors is the weakest of the group that still learns the task, at 79.02 F1.

Three-fold cross-validation of Gaussian Naive Bayes on the fraud training rows gives 74.20% accuracy, with a spread of 0.37 points. That matches its test accuracy, so the low fraud F1 is not a one-split accident.

## Regression

Lower error is better. Mean absolute error and root mean square error are in the units of the target.

| Model | Sales MAE | Sales RMSE | Quantity MAE | Quantity RMSE |
| --- | ---: | ---: | ---: | ---: |
| Lasso | 1.2708 | 2.0760 | 1.2468 | 1.4302 |
| Ridge | 1.1739 | 2.0884 | 0.3476 | 0.5282 |
| Light Gradient Boosting | 0.7335 | 7.5660 | 0.0025 | 0.0167 |
| Random Forest | 0.2190 | 2.9233 | 0.0014 | 0.0141 |
| Extreme Gradient Boosting | 0.4618 | 1.6289 | 0.0022 | 0.0077 |
| Decision Tree | 0.2106 | 10.6155 | 0.0009 | 0.0298 |
| Linear Regression | 0.0006 | 0.0015 | 0.3387 | 0.5268 |
| Neural Network | 1.6473 | 3.0282 | 0.0374 | 0.0780 |

Linear regression is the best sales model. Its MAE is 0.0006 and its RMSE is 0.0015. Sales in this table moves almost in step with product price, order-item total, and sales per customer, so a straight line can reconstruct sales. That is a property of the columns, not a forecast of demand the company has not seen yet. The neural network is worse on sales, with MAE 1.6473, and it had not finished converging after 120 iterations.

Order quantity is a different result. Extreme Gradient Boosting has the lowest RMSE at 0.0077. The decision tree has a slightly lower MAE (0.0009) but a higher RMSE (0.0298), so the boosted model is the more stable choice. The neural network MAE is 0.0374, which is better than lasso, ridge, and linear regression, and worse than the tree models.

## Conclusion

For late delivery, Extreme Gradient Boosting is the strongest model and the neural network is close behind. For fraud, high accuracy is misleading: after the status column is removed, none of the models, including the neural network, is reliable, and F1 is the score that shows it. For sales, linear regression fits the recorded amounts almost exactly. For quantity, Extreme Gradient Boosting beats the neural network.

The pattern matches the practical brief. Tree and boosting models are strong where the label is common and the columns describe the operation, such as shipping mode and scheduled days. A neural network does not automatically win. On fraud, the useful next step is a model that is penalised for ignoring the rare class, not a higher accuracy target.
