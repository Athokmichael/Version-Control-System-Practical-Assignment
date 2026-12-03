"""Compare supply-chain classifiers, regressors, and neural networks.

Author: Athok

The DataCo Global supply-chain file is read from data/DataCoSupplyChainDataset.csv.
Descriptive figures use every row. Model comparison uses a fixed random sample so
the nine classifiers, seven regressors, and neural networks can be trained on the
same rows.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    recall_score,
)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from xgboost import XGBClassifier, XGBRegressor

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "DataCoSupplyChainDataset.csv"
RESULTS = ROOT / "results"

DROP_COLUMNS = [
    "Customer Email",
    "Product Status",
    "Customer Password",
    "Customer Street",
    "Customer Fname",
    "Customer Lname",
    "Latitude",
    "Longitude",
    "Product Description",
    "Product Image",
    "Order Zipcode",
    "shipping date (DateOrders)",
]


def load_dataset() -> pd.DataFrame:
    data = pd.read_csv(DATA_PATH, encoding="unicode_escape")
    data["Customer Full Name"] = (
        data["Customer Fname"].astype(str) + data["Customer Lname"].astype(str)
    )
    data = data.drop(columns=DROP_COLUMNS)
    data["Customer Zipcode"] = data["Customer Zipcode"].fillna(0)

    order_dates = pd.to_datetime(data["order date (DateOrders)"])
    data["order_year"] = order_dates.dt.year
    data["order_month"] = order_dates.dt.month
    data["order_week_day"] = order_dates.dt.day_name()
    data["order_hour"] = order_dates.dt.hour

    data["fraud"] = np.where(data["Order Status"] == "SUSPECTED_FRAUD", 1, 0)
    data["late_delivery"] = np.where(data["Delivery Status"] == "Late delivery", 1, 0)
    data = data.drop(
        columns=[
            "Delivery Status",
            "Late_delivery_risk",
            "Order Status",
            "order date (DateOrders)",
        ]
    )

    for column in data.columns:
        if not pd.api.types.is_numeric_dtype(data[column]):
            data[column] = LabelEncoder().fit_transform(data[column].astype(str))
    return data.apply(pd.to_numeric, errors="coerce").fillna(0)


def summarise(data: pd.DataFrame) -> dict:
    raw = pd.read_csv(DATA_PATH, encoding="unicode_escape")
    loss = raw.loc[raw["Benefit per order"] < 0, "Benefit per order"].sum()
    fraud_orders = raw[raw["Order Status"] == "SUSPECTED_FRAUD"]
    summary = {
        "author": "Athok",
        "records": int(len(raw)),
        "columns": int(raw.shape[1]),
        "fraud_orders": int(len(fraud_orders)),
        "fraud_rate": round(len(fraud_orders) / len(raw), 4),
        "late_deliveries": int((raw["Delivery Status"] == "Late delivery").sum()),
        "late_rate": round((raw["Delivery Status"] == "Late delivery").mean(), 4),
        "revenue_lost": round(float(loss), 2),
        "sales_by_market": raw.groupby("Market")["Sales per customer"].sum().sort_values(ascending=False).round(2).to_dict(),
        "fraud_by_payment": fraud_orders["Type"].value_counts().to_dict(),
        "late_by_category": raw.loc[raw["Delivery Status"] == "Late delivery", "Category Name"].value_counts().head(5).to_dict(),
        "model_rows": int(len(data)),
    }
    return summary


def split_classification(frame: pd.DataFrame, target: str):
    features = frame.drop(columns=["fraud", "late_delivery"])
    values = frame[target]
    x_train, x_test, y_train, y_test = train_test_split(
        features, values, test_size=0.2, random_state=42, stratify=values
    )
    scaler = StandardScaler()
    return (
        scaler.fit_transform(x_train),
        scaler.transform(x_test),
        y_train,
        y_test,
        features.columns,
    )


def split_regression(frame: pd.DataFrame, target: str):
    features = frame.drop(columns=[target, "fraud", "late_delivery"])
    values = frame[target]
    x_train, x_test, y_train, y_test = train_test_split(
        features, values, test_size=0.3, random_state=42
    )
    scaler = MinMaxScaler()
    return scaler.fit_transform(x_train), scaler.transform(x_test), y_train, y_test


def classification_scores(model, x_train, x_test, y_train, y_test) -> dict:
    model.fit(x_train, y_train)
    predicted = model.predict(x_test)
    return {
        "accuracy": round(float(accuracy_score(y_test, predicted) * 100), 2),
        "recall": round(float(recall_score(y_test, predicted, zero_division=0) * 100), 2),
        "f1": round(float(f1_score(y_test, predicted, zero_division=0) * 100), 2),
    }


def regression_scores(model, x_train, x_test, y_train, y_test) -> dict:
    model.fit(x_train, y_train)
    predicted = model.predict(x_test)
    return {
        "mae": round(float(mean_absolute_error(y_test, predicted)), 4),
        "rmse": round(float(np.sqrt(mean_squared_error(y_test, predicted))), 4),
    }


def classifiers():
    return [
        ("Logistic Regression", LogisticRegression(max_iter=500, random_state=42)),
        ("Linear Discriminant Analysis", LinearDiscriminantAnalysis()),
        ("Gaussian Naive Bayes", GaussianNB()),
        ("Support Vector Machine", LinearSVC(dual=False, max_iter=2000, random_state=42)),
        ("k-Nearest Neighbors", KNeighborsClassifier(n_neighbors=5, n_jobs=-1)),
        ("Random Forest", RandomForestClassifier(n_estimators=80, max_depth=16, n_jobs=-1, random_state=42)),
        ("Extra Trees", ExtraTreesClassifier(n_estimators=80, max_depth=16, n_jobs=-1, random_state=42)),
        ("Extreme Gradient Boosting", XGBClassifier(
            n_estimators=80, max_depth=6, learning_rate=0.1, n_jobs=-1,
            random_state=42, eval_metric="logloss",
        )),
        ("Decision Tree", DecisionTreeClassifier(random_state=42)),
        ("Neural Network", MLPClassifier(
            hidden_layer_sizes=(64, 32), max_iter=120, early_stopping=True, random_state=42,
        )),
    ]


def regressors():
    return [
        ("Lasso", Lasso(alpha=0.1, random_state=42)),
        ("Ridge", Ridge(alpha=1.0, random_state=42)),
        ("Light Gradient Boosting", LGBMRegressor(n_estimators=80, learning_rate=0.1, verbose=-1, random_state=42)),
        ("Random Forest", RandomForestRegressor(n_estimators=80, max_depth=16, n_jobs=-1, random_state=42)),
        ("Extreme Gradient Boosting", XGBRegressor(
            n_estimators=80, max_depth=6, learning_rate=0.1, n_jobs=-1, random_state=42,
        )),
        ("Decision Tree", DecisionTreeRegressor(random_state=42)),
        ("Linear Regression", LinearRegression()),
        ("Neural Network", MLPRegressor(
            hidden_layer_sizes=(64, 32), max_iter=120, early_stopping=True, random_state=42,
        )),
    ]


def fresh(builder, name):
    for model_name, model in builder():
        if model_name == name:
            return model
    raise KeyError(name)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=30000, help="Rows used to train and test. Use 0 for every row.")
    args = parser.parse_args()

    print("Loading dataset", flush=True)
    data = load_dataset()
    summary = summarise(data)
    if args.rows and args.rows < len(data):
        data = data.sample(args.rows, random_state=42)
        summary["model_rows"] = int(len(data))
    print(f"Records in file: {summary['records']}. Rows used for models: {summary['model_rows']}", flush=True)

    print("Preparing fraud and late-delivery splits", flush=True)
    fraud = split_classification(data, "fraud")
    late = split_classification(data, "late_delivery")
    sales = split_regression(data, "Sales")
    quantity = split_regression(data, "Order Item Quantity")

    classification_rows = []
    for name, _model in classifiers():
        print(f"Classification: {name}", flush=True)
        fraud_model = fresh(classifiers, name)
        late_model = fresh(classifiers, name)
        fraud_scores = classification_scores(fraud_model, *fraud[:4])
        late_scores = classification_scores(late_model, *late[:4])
        classification_rows.append({
            "model": name,
            "fraud_accuracy": fraud_scores["accuracy"],
            "fraud_recall": fraud_scores["recall"],
            "fraud_f1": fraud_scores["f1"],
            "late_accuracy": late_scores["accuracy"],
            "late_recall": late_scores["recall"],
            "late_f1": late_scores["f1"],
        })

    regression_rows = []
    for name, _model in regressors():
        print(f"Regression: {name}", flush=True)
        sales_scores = regression_scores(fresh(regressors, name), *sales)
        quantity_scores = regression_scores(fresh(regressors, name), *quantity)
        regression_rows.append({
            "model": name,
            "sales_mae": sales_scores["mae"],
            "sales_rmse": sales_scores["rmse"],
            "quantity_mae": quantity_scores["mae"],
            "quantity_rmse": quantity_scores["rmse"],
        })

    classification = pd.DataFrame(classification_rows)
    regression = pd.DataFrame(regression_rows)
    classical = classification[classification["model"] != "Neural Network"]
    best_fraud = classical.sort_values("fraud_f1", ascending=False).iloc[0]
    best_late = classical.sort_values("late_f1", ascending=False).iloc[0]

    print(f"Cross-validating {best_fraud['model']} for fraud", flush=True)
    fraud_estimator = fresh(classifiers, best_fraud["model"])
    fraud_cv = cross_val_score(fraud_estimator, fraud[0], fraud[2], cv=3, n_jobs=-1)

    RESULTS.mkdir(exist_ok=True)
    classification.to_csv(RESULTS / "classification_metrics.csv", index=False)
    regression.to_csv(RESULTS / "regression_metrics.csv", index=False)
    summary["fraud_cv_model"] = str(best_fraud["model"])
    summary["fraud_cv_accuracy"] = round(float(fraud_cv.mean() * 100), 2)
    summary["fraud_cv_spread"] = round(float(fraud_cv.std() * 2 * 100), 2)
    summary["best_fraud_model"] = str(best_fraud["model"])
    summary["best_late_model"] = str(best_late["model"])
    summary["best_sales_model"] = str(regression.sort_values("sales_rmse").iloc[0]["model"])
    summary["best_quantity_model"] = str(regression.sort_values("quantity_rmse").iloc[0]["model"])
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Saved results", flush=True)
    print("TRAINING_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
