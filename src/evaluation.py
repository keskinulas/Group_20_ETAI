"""Score repeat purchases and spending in the model selection and categorical notebooks."""

import numpy as np
import pandas as pd
from .modeling import make_categorical_pipeline
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.base import clone
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
    mean_absolute_error, precision_score, r2_score, recall_score, roc_auc_score,
    root_mean_squared_error)


def score_predictions(actual, prediction, task, metrics, *, threshold=.41, rmse_method="numpy"):
    """Return the requested metrics for one set of predictions.

    ROC AUC and average precision use probabilities to rank purchases.
    Accuracy, F1, precision and recall use the cutoff to decide who returns.
    We score spending in euros so MAE and RMSE reflect the size of the errors.
    """
    if task == "Classification":
        decisions = prediction >= threshold
        scorers = {
            "roc_auc": lambda: roc_auc_score(actual, prediction),
            "average_precision": lambda: average_precision_score(actual, prediction),
            "accuracy": lambda: accuracy_score(actual, decisions),
            "f1": lambda: f1_score(actual, decisions, zero_division=0),
            "precision": lambda: precision_score(actual, decisions, zero_division=0),
            "recall": lambda: recall_score(actual, decisions, zero_division=0),
        }
    else:
        scorers = {
            "mae": lambda: mean_absolute_error(actual, prediction),
            "r2": lambda: r2_score(actual, prediction),
            # Both notebooks request scikit-learn RMSE. NumPy is the fallback.
            "rmse": lambda: (root_mean_squared_error(actual, prediction) if rmse_method == "sklearn"
                             else float(np.sqrt(np.mean((actual.to_numpy() - prediction) ** 2)))),
        }
    return {metric: scorers[metric]() for metric in metrics}


def cross_validate_pipeline(pipeline, inputs, target, splits, task, *, metrics,
                            threshold=.41, log_target=False, rmse_method="numpy",
                            require_both_classes=False):
    """Return scores and pairs of actual values and predictions for each fold.

    The caller selects eligible rows and splits them by date or customer.
    Keeping predictions separate lets us compare periods and customer groups
    without fitting the models again.

    Both notebooks fit spending in euros. The optional log_target path fits
    log1p amounts, reverses the transform with expm1 and clips negatives to zero.
    """
    rows, outputs = [], []
    for number, (a, b) in enumerate(splits, 1):
        actual_train, actual = target.iloc[a], target.iloc[b]
        if require_both_classes and (actual_train.nunique() != 2 or actual.nunique() != 2):
            raise ValueError(f"Fold {number} needs both classes in train and validation.")
        fit_target = np.log1p(actual_train) if log_target else actual_train
        # Start fresh so each fold learns preprocessing and model parameters
        # from its own training rows alone.
        model = clone(pipeline).fit(inputs.iloc[a], fit_target)
        prediction = (model.predict_proba(inputs.iloc[b])[:, 1] if task == "Classification"
                      else model.predict(inputs.iloc[b]))
        if log_target:
            prediction = np.clip(np.expm1(prediction), 0, None)
        scores = score_predictions(actual, prediction, task, metrics,
                                   threshold=threshold, rmse_method=rmse_method)
        row = dict(fold=number, train_rows=len(a), validation_rows=len(b), rows=len(b), **scores)
        rows.append(row)
        outputs.append((actual, prediction))
    return rows, outputs


def evaluate_categorical_variants(inputs, repeat, spend, has_spend, variants, forest_params,
                                  numeric_features, fitting, validating):
    """Compare Random Forest feature sets on the same purchases for each task.

    Classification uses all purchases in the split. For spending, has_spend
    selects customers who returned and whose spending we observed, regardless
    of the classifier's prediction.
    """
    results = {}
    for task, estimator, target, mask, metrics in (
        ("Classification", RandomForestClassifier, repeat, pd.Series(True, index=inputs.index),
         {"roc_auc": "ROC AUC", "average_precision": "Average precision", "accuracy": "Accuracy", "f1": "F1"}),
        ("Regression", RandomForestRegressor, spend, has_spend,
         {"mae": "MAE (EUR)", "rmse": "RMSE (EUR)", "r2": "R2"}),
    ):
        splits = [(np.flatnonzero(fitting & mask), np.flatnonzero(validating & mask))]
        rows = {}
        for name, categorical in variants.items():
            pipeline = make_categorical_pipeline(estimator(**forest_params), numeric_features, categorical)
            scores, _ = cross_validate_pipeline(pipeline, inputs, target, splits, task,
                                                metrics=tuple(metrics), threshold=.41, rmse_method="sklearn")
            rows[name] = {label: scores[0][key] for key, label in metrics.items()}
        results[task] = pd.DataFrame.from_dict(rows, orient="index")
    return results["Classification"].join(results["Regression"])
