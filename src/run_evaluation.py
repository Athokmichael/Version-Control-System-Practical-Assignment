"""Reproducible DataCo comparison with order-group holdouts and fold-local preprocessing."""
from __future__ import annotations
import argparse
import hashlib
import importlib.metadata
import json
import platform
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, recall_score, f1_score, precision_score, confusion_matrix, mean_absolute_error, mean_squared_error, average_precision_score
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold, GroupKFold, cross_validate
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from xgboost import XGBClassifier, XGBRegressor
from analysis import analyse, write_report

ROOT = Path(__file__).resolve().parents[1]
# Explicit inputs available before shipment. Identifiers, personal information,
# delivery outcomes, profits and target-derived monetary totals are excluded.
BASE_FEATURES = [
    'Type', 'Days for shipment (scheduled)', 'Category Name', 'Customer City',
    'Customer Country', 'Customer Segment', 'Customer State', 'Department Name',
    'Market', 'Order City', 'Order Country', 'Order Region', 'Order State',
    'Order Item Discount Rate', 'Product Name', 'Product Price', 'Shipping Mode',
    'order_year', 'order_month', 'order_week_day', 'order_hour',
]
TARGETS = {'fraud': 'fraud', 'late': 'late_delivery', 'sales': 'Sales', 'quantity': 'Order Item Quantity'}


def load_dataset(path):
    raw = pd.read_csv(path, encoding='latin-1')
    required = set(BASE_FEATURES[:-4]) | {'order date (DateOrders)', 'Order Id', 'Order Customer Id',
        'Delivery Status', 'Order Status', 'Sales', 'Order Item Quantity', 'Benefit per order',
        'Sales per customer', 'Order Item Total', 'Late_delivery_risk'}
    missing = required - set(raw.columns)
    if missing:
        raise ValueError('Missing required columns: ' + ', '.join(sorted(missing)))
    if raw.empty:
        raise ValueError('Dataset is empty')
    if raw['Order Id'].isna().any():
        raise ValueError('Order Id must be present for group-separated evaluation')
    frame = raw.copy()
    dates = pd.to_datetime(frame['order date (DateOrders)'], errors='raise')
    for name, values in [('year', dates.dt.year), ('month', dates.dt.month),
                         ('week_day', dates.dt.dayofweek), ('hour', dates.dt.hour)]:
        frame['order_' + name] = values
    frame['fraud'] = (frame['Order Status'] == 'SUSPECTED_FRAUD').astype(int)
    frame['late_delivery'] = (frame['Delivery Status'] == 'Late delivery').astype(int)
    return raw, frame


def feature_columns(task):
    # Quantity is already known when checking out an order, but is deliberately
    # excluded for both regression tasks to avoid reconstructing Sales = price * quantity.
    return BASE_FEATURES + (['Order Item Quantity', 'Sales'] if task in ('fraud', 'late') else [])


def preprocessing(features):
    categorical = features.select_dtypes(exclude='number').columns.tolist()
    numeric = features.select_dtypes(include='number').columns.tolist()
    return ColumnTransformer([
        ('numeric', Pipeline([('impute', SimpleImputer(strategy='median')), ('scale', StandardScaler())]), numeric),
        ('categorical', Pipeline([('impute', SimpleImputer(strategy='most_frequent')),
            ('encode', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)),
            ('scale', StandardScaler())]), categorical),
    ])


def classifiers():
    return [
        ('Majority baseline', DummyClassifier(strategy='most_frequent')),
        ('Logistic Regression', LogisticRegression(max_iter=1500, class_weight='balanced', random_state=42)),
        ('Linear Discriminant Analysis', LinearDiscriminantAnalysis()),
        ('Gaussian Naive Bayes', GaussianNB()),
        ('Support Vector Machine', LinearSVC(dual=False, max_iter=3000, class_weight='balanced', random_state=42)),
        ('k-Nearest Neighbors', KNeighborsClassifier(n_neighbors=5, n_jobs=1)),
        ('Random Forest', RandomForestClassifier(n_estimators=80, max_depth=16, class_weight='balanced', n_jobs=1, random_state=42)),
        ('Extra Trees', ExtraTreesClassifier(n_estimators=80, max_depth=16, class_weight='balanced', n_jobs=1, random_state=42)),
        ('Extreme Gradient Boosting', XGBClassifier(n_estimators=80, max_depth=6, learning_rate=.1, n_jobs=1, random_state=42, eval_metric='logloss')),
        ('Decision Tree', DecisionTreeClassifier(class_weight='balanced', random_state=42)),
        ('Neural Network', MLPClassifier(hidden_layer_sizes=(64,32), max_iter=200, early_stopping=True, random_state=42)),
    ]


def regressors():
    return [
        ('Mean baseline', DummyRegressor()),
        ('Lasso', Lasso(alpha=.1, max_iter=3000, random_state=42)),
        ('Ridge', Ridge()),
        ('Light Gradient Boosting', LGBMRegressor(n_estimators=80, verbosity=-1, n_jobs=1, random_state=42)),
        ('Random Forest', RandomForestRegressor(n_estimators=80, max_depth=16, n_jobs=1, random_state=42)),
        ('Extreme Gradient Boosting', XGBRegressor(n_estimators=80, max_depth=6, n_jobs=1, random_state=42)),
        ('Decision Tree', DecisionTreeRegressor(random_state=42)),
        ('Linear Regression', LinearRegression()),
        ('Neural Network', TransformedTargetRegressor(regressor=MLPRegressor(hidden_layer_sizes=(64,32), max_iter=200, early_stopping=True, random_state=42), transformer=StandardScaler())),
    ]


def evaluate(frame, folds):
    groups = frame['Order Id']
    train, test = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=42).split(frame, groups=groups))
    classification, regression, cv_rows = [], [], []
    protocol = {'seed': 42, 'train_rows': len(train), 'test_rows': len(test),
        'train_orders': int(groups.iloc[train].nunique()), 'test_orders': int(groups.iloc[test].nunique()),
        'overlapping_orders': len(set(groups.iloc[train]) & set(groups.iloc[test])), 'folds': folds, 'features': {}}
    for task, target in TARGETS.items():
        is_class = task in ('fraud', 'late')
        x = frame[feature_columns(task)]
        y = frame[target]
        if y.isna().any():
            raise ValueError(f'{target} has missing target values')
        x_train, x_test, y_train, y_test = x.iloc[train], x.iloc[test], y.iloc[train], y.iloc[test]
        protocol['features'][task] = list(x.columns)
        if is_class and (y_train.nunique() != 2 or y_test.nunique() != 2):
            raise ValueError(f'{task} needs both classes in train and test; use more rows')
        if is_class:
            class_groups = frame.iloc[train].groupby(target)['Order Id'].nunique()
            if class_groups.min() < folds:
                raise ValueError(f'{task} needs at least {folds} order groups per class; use more rows')
        cv = (StratifiedGroupKFold(folds, shuffle=True, random_state=42) if is_class else GroupKFold(folds))
        scoring = {'accuracy': 'accuracy', 'recall': 'recall', 'f1': 'f1'} if is_class else {'mae':'neg_mean_absolute_error', 'rmse':'neg_root_mean_squared_error'}
        for name, model in (classifiers() if is_class else regressors()):
            print(f'{task}: {name}', flush=True)
            pipeline = Pipeline([('preprocess', preprocessing(x_train)), ('model', model)])
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always', ConvergenceWarning)
                scores = cross_validate(pipeline, x_train, y_train, groups=groups.iloc[train], cv=cv, scoring=scoring, n_jobs=1, error_score='raise')
                pipeline.fit(x_train, y_train)
                prediction = pipeline.predict(x_test)
            if not np.isfinite(prediction).all():
                raise ValueError(f'{task}/{name} produced non-finite predictions')
            cv_row = {'task':task, 'model':name, 'convergence_warnings':sum(issubclass(w.category, ConvergenceWarning) for w in caught),
                'runtime_warnings':sum(issubclass(w.category, RuntimeWarning) for w in caught),
                'warning_messages':json.dumps(sorted(set(str(w.message) for w in caught)))}
            for metric in scoring:
                values = scores['test_' + metric] * (100 if is_class else -1)
                if not np.isfinite(values).all():
                    raise ValueError(f'{task}/{name} has non-finite CV {metric}')
                cv_row[metric + '_mean'] = float(values.mean())
                cv_row[metric + '_std'] = float(values.std())
            cv_rows.append(cv_row)
            if is_class:
                row = {'task':task, 'model':name, 'accuracy':accuracy_score(y_test,prediction)*100,
                    'precision':precision_score(y_test,prediction,zero_division=0)*100,
                    'recall':recall_score(y_test,prediction,zero_division=0)*100,
                    'f1':f1_score(y_test,prediction,zero_division=0)*100}
                tn,fp,fn,tp = confusion_matrix(y_test,prediction,labels=[0,1]).ravel()
                row.update(dict(zip(['tn','fp','fn','tp'], map(int,[tn,fp,fn,tp]))))
                score = pipeline.predict_proba(x_test)[:,1] if hasattr(pipeline,'predict_proba') else pipeline.decision_function(x_test)
                row['average_precision'] = average_precision_score(y_test,score)
                row['positive_test_rows'] = int(y_test.sum())
                classification.append(row)
            else:
                regression.append({'task':task, 'model':name, 'mae':mean_absolute_error(y_test,prediction),
                    'rmse':float(np.sqrt(mean_squared_error(y_test,prediction)))})
    return pd.DataFrame(classification), pd.DataFrame(regression), pd.DataFrame(cv_rows), protocol


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT/'data/DataCoSupplyChainDataset.csv')
    parser.add_argument('--output', type=Path, default=ROOT/'evaluation-results')
    parser.add_argument('--rows', type=int, default=30000, help='Random sample size; 0 uses every row')
    parser.add_argument('--folds', type=int, default=3)
    args = parser.parse_args()
    if args.rows < 0 or args.folds < 2:
        parser.error('--rows must be nonnegative and --folds must be at least 2')
    if not args.data.is_file():
        parser.error(f'Dataset not found: {args.data}. See README.md for the DataCo download.')
    raw, frame = load_dataset(args.data)
    if args.rows and args.rows < len(frame):
        frame = frame.sample(args.rows,random_state=42)
    if frame['Order Id'].nunique() <= args.folds:
        parser.error('Too few order groups; increase --rows')
    print(f'Loaded {len(raw)} records; modelling {len(frame)} rows', flush=True)
    args.output.mkdir(parents=True,exist_ok=True)
    summary = analyse(raw, args.output)
    classification, regression, cv, protocol = evaluate(frame,args.folds)
    for name, table in [('classification_metrics',classification),('regression_metrics',regression),('cross_validation',cv)]:
        table.to_csv(args.output/(name+'.csv'),index=False)
    summary['model_rows'] = len(frame)
    summary['protocol'] = protocol
    summary['selected_models'] = {}
    for task in TARGETS:
        candidates = cv[(cv.task==task) & ~cv.model.str.contains('baseline')]
        metric = 'f1_mean' if task in ('fraud','late') else 'rmse_mean'
        summary['selected_models'][task] = candidates.sort_values(metric,ascending=task not in ('fraud','late')).iloc[0]['model']
    summary['provenance'] = {'data_sha256':hashlib.sha256(args.data.read_bytes()).hexdigest(),
        'data_doi':'10.17632/8gx2fvg2k6.5', 'python':platform.python_version(),
        'packages':{p:importlib.metadata.version(p) for p in ['pandas','numpy','scikit-learn','xgboost','lightgbm','matplotlib']}}
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    write_report(summary,classification,regression,cv,args.output)
    print('TRAINING_COMPLETE',flush=True)

if __name__ == '__main__':
    main()
