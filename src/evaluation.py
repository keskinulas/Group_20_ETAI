"""Shared evaluation mechanics; experiment-specific protocols remain explicit."""

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
    mean_absolute_error, precision_score, r2_score, recall_score, roc_auc_score,
    root_mean_squared_error)


def score_predictions(actual, prediction, task, metrics, *, threshold=.5, rmse_method="numpy"):
    """Score original-scale predictions without implicitly clipping or pooling folds."""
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
            "rmse": lambda: (root_mean_squared_error(actual, prediction) if rmse_method == "sklearn"
                             else float(np.sqrt(np.mean((actual.to_numpy() - prediction) ** 2)))),
        }
    return {metric: scorers[metric]() for metric in metrics}


def cross_validate_pipeline(pipeline, inputs, target, splits, task, *, metrics,
                            threshold=.5, log_target=False, rmse_method="numpy",
                            groups=None, separate_groups=False, require_both_classes=False):
    """Fit a fresh pipeline per explicit split; return fold scores and unpooled predictions.

    Eligibility and split boundaries belong to the caller. Only the historical log
    protocol applies expm1 followed by clipping; direct predictions stay unchanged.
    """
    rows, outputs = [], []
    for number, (a, b) in enumerate(splits, 1):
        if separate_groups:
            _assert_group_separation(groups, a, b, number)
        actual_train, actual = target.iloc[a], target.iloc[b]
        if require_both_classes and (actual_train.nunique() != 2 or actual.nunique() != 2):
            raise ValueError(f"Fold {number} needs both classes in train and validation.")
        fit_target = np.log1p(actual_train) if log_target else actual_train
        model = clone(pipeline).fit(inputs.iloc[a], fit_target)
        prediction = (model.predict_proba(inputs.iloc[b])[:, 1] if task == "Classification"
                      else model.predict(inputs.iloc[b]))
        if log_target:
            prediction = np.clip(np.expm1(prediction), 0, None)
        scores = score_predictions(actual, prediction, task, metrics,
                                   threshold=threshold, rmse_method=rmse_method)
        row = dict(fold=number, train_rows=len(a), validation_rows=len(b), rows=len(b), **scores)
        if groups is not None:
            row["groups"] = groups.iloc[b].nunique()
        rows.append(row)
        outputs.append((actual, prediction))
    return rows, outputs


def make_development_folds(dates, has_spend, settings):
    """The notebook's original date-percentile blocks, with a STRICT 90-day boundary."""
    ordered = dates.sort_values()
    starts = [ordered.iloc[int(len(dates) * fraction)] for fraction in settings["period_starts"]]
    ends = [*starts[1:], dates.max() + pd.Timedelta(days=1)]
    folds, sizes = {}, []
    for start, end in zip(starts, ends):
        fitting = dates + pd.Timedelta(days=settings["gap_days"]) < start
        validating = dates.ge(start) & dates.lt(end)
        period = str(start.date())
        folds[period] = fitting, validating
        sizes.append({"Start": period, "End (exclusive)": str(end.date()),
                      "Train": fitting.sum(), "Validation": validating.sum(),
                      "Validation spend": (validating & has_spend).sum()})
    return folds, sizes


def _assert_group_separation(
    groups: pd.Series,
    training_indices: np.ndarray,
    validation_indices: np.ndarray,
    fold_number: int,
) -> None:
    training_groups = set(groups.iloc[training_indices])
    validation_groups = set(groups.iloc[validation_indices])
    overlap = training_groups & validation_groups
    if overlap:
        raise RuntimeError(
            f"Group leakage in fold {fold_number}: {len(overlap)} customer IDs overlap."
        )


def _regression_fold_diagnostic(
    groups: pd.Series,
    actual: pd.Series,
    validation_indices: np.ndarray,
    fold_number: int,
) -> dict[str, float | int]:
    fold_groups = groups.iloc[validation_indices]
    fold_actual = actual.iloc[validation_indices]
    customer_target_sums = fold_actual.groupby(fold_groups, sort=False).sum()
    total_target = float(fold_actual.sum())
    largest_customer_share = (
        float(customer_target_sums.max() / total_target * 100)
        if total_target > 0
        else 0.0
    )
    return {
        "fold": fold_number,
        "rows": len(validation_indices),
        "groups": fold_groups.nunique(),
        "target_sum": total_target,
        "target_mean": float(fold_actual.mean()),
        "largest_customer_share_pct": largest_customer_share,
    }
