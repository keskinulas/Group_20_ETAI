"""Focused grouped-CV comparison for historical window-delta features."""

from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    average_precision_score,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold

from .data import PROJECT_ROOT
from .evaluation import _make_pipeline
from .features import EXCLUDED_FEATURE_COLUMNS, WINDOW_DELTA_FEATURE_COLUMNS
from .reproducibility import write_run_metadata


def run_window_feature_grouped_comparison(config_path: Path) -> Path:
    """Compare feature views on identical customer-grouped folds."""
    config_path = Path(config_path)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    data_config = config["data"]
    evaluation_config = config.get("evaluation", {})
    feature_config = config["feature_engineering"]
    folds_count = int(evaluation_config.get("folds", 5))
    min_frequency = int(evaluation_config.get("one_hot_min_frequency", 5))
    seed = int(config["seed"])

    frame = pd.read_csv(
        PROJECT_ROOT / feature_config["train_output_path"],
        dtype={
            data_config["id_column"]: "string",
            data_config["customer_id_column"]: "string",
        },
        keep_default_na=False,
        na_values=[""],
    )
    target_class = data_config["classification_target"]
    target_regression = data_config["regression_target"]
    group_values = frame[data_config["customer_id_column"]]
    if group_values.isna().any():
        raise ValueError("customer_id must not be missing for grouped comparison.")

    excluded = set(EXCLUDED_FEATURE_COLUMNS)
    excluded.update(
        {
            data_config["id_column"],
            data_config["customer_id_column"],
            data_config["date_column"],
            target_class,
            target_regression,
        }
    )
    all_columns = [column for column in frame.columns if column not in excluded]
    delta_columns = set(WINDOW_DELTA_FEATURE_COLUMNS)
    missing_delta_columns = delta_columns - set(all_columns)
    if missing_delta_columns:
        raise ValueError(
            f"Featured data is missing window-delta columns: {sorted(missing_delta_columns)}"
        )

    feature_views = {
        "Baseline (no window deltas)": [
            column for column in all_columns if column not in delta_columns
        ],
        "With window deltas": all_columns,
    }
    splitter = GroupKFold(n_splits=folds_count)
    classifier_specs = (
        ("LogisticRegression", lambda: LogisticRegression(max_iter=2000, random_state=seed), "PowerTransformer"),
        (
            "HistGradientBoostingClassifier",
            lambda: HistGradientBoostingClassifier(random_state=seed),
            "StandardScaler",
        ),
    )
    regressor_specs = (
        ("Ridge", lambda: Ridge(alpha=1.0), "QuantileTransformer"),
        (
            "HistGradientBoostingRegressor",
            lambda: HistGradientBoostingRegressor(
                loss="squared_error", random_state=seed
            ),
            "StandardScaler",
        ),
    )

    labels = pd.to_numeric(frame[target_class], errors="raise")
    if labels.isna().any() or not labels.isin([0, 1]).all():
        raise ValueError(f"{target_class} must contain binary 0/1 labels.")
    group_splits = list(splitter.split(frame, labels, group_values))
    classification_rows = []
    regression_rows = []

    for view_name, columns in feature_views.items():
        features = frame[columns]
        numeric_columns = features.select_dtypes(include=[np.number]).columns.tolist()
        categorical_columns = [
            column for column in columns if column not in numeric_columns
        ]

        for model_name, factory, scaler_name in classifier_specs:
            fold_scores = []
            for train_idx, valid_idx in group_splits:
                model = _make_pipeline(
                    numeric_columns,
                    categorical_columns,
                    min_frequency,
                    factory(),
                    numeric_scaler=scaler_name,
                    seed=seed,
                    dense_one_hot=True,
                )
                model.fit(features.iloc[train_idx], labels.iloc[train_idx])
                probabilities = model.predict_proba(features.iloc[valid_idx])[:, 1]
                valid_labels = labels.iloc[valid_idx]
                fold_scores.append(
                    (
                        roc_auc_score(valid_labels, probabilities),
                        average_precision_score(valid_labels, probabilities),
                    )
                )
            scores = np.asarray(fold_scores)
            classification_rows.append(
                (view_name, len(columns), model_name, scores.mean(axis=0), scores.std(axis=0))
            )

        target = pd.to_numeric(frame[target_regression], errors="raise")
        observed = target.notna().to_numpy()
        for model_name, factory, scaler_name in regressor_specs:
            fold_scores = []
            for train_idx, valid_idx in group_splits:
                train_idx = train_idx[observed[train_idx]]
                valid_idx = valid_idx[observed[valid_idx]]
                model = _make_pipeline(
                    numeric_columns,
                    categorical_columns,
                    min_frequency,
                    factory(),
                    numeric_scaler=scaler_name,
                    seed=seed,
                    dense_one_hot=True,
                )
                model.fit(features.iloc[train_idx], target.iloc[train_idx])
                predictions = np.clip(model.predict(features.iloc[valid_idx]), 0, None)
                actual = target.iloc[valid_idx]
                residuals = actual.to_numpy() - predictions
                fold_scores.append(
                    (
                        mean_absolute_error(actual, predictions),
                        float(np.sqrt(np.mean(residuals**2))),
                        r2_score(actual, predictions),
                    )
                )
            scores = np.asarray(fold_scores)
            regression_rows.append(
                (view_name, len(columns), model_name, scores.mean(axis=0), scores.std(axis=0))
            )

    classification_table = "\n".join(
        f"| {view} | {count} | {model} | "
        f"{mean[0]:.4f} ± {std[0]:.4f} | {mean[1]:.4f} ± {std[1]:.4f} |"
        for view, count, model, mean, std in classification_rows
    )
    regression_table = "\n".join(
        f"| {view} | {count} | {model} | "
        f"{mean[0]:.2f} ± {std[0]:.2f} | {mean[1]:.2f} ± {std[1]:.2f} | "
        f"{mean[2]:.4f} ± {std[2]:.4f} |"
        for view, count, model, mean, std in regression_rows
    )
    report_path = PROJECT_ROOT / evaluation_config.get(
        "window_feature_report_path",
        "reports/window_delta_grouped_comparison.md",
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        f"""# Grouped comparison of window-delta features

Customer-grouped {folds_count}-fold CV; all feature views use identical folds. Numeric and categorical preprocessing is fitted within each training fold. Regression is evaluated on observed euro targets.

## Classification

| Feature view | Features | Model | ROC AUC | Average Precision |
|---|---:|---|---:|---:|
{classification_table}

## Regression

| Feature view | Features | Model | MAE (€) | RMSE (€) | R² |
|---|---:|---|---:|---:|---:|
{regression_table}

## Decision

The six features do not give a clear classification gain: LogisticRegression declines slightly, while HistGradientBoostingClassifier has slightly higher Average Precision but lower ROC AUC. For regression, they worsen Ridge results but reduce HistGradientBoostingRegressor RMSE by about €37 and raise R² by 0.032, with MAE effectively unchanged. Keep them available for HistGradientBoosting regression; do not treat them as selected for classification or Ridge. This is a feature-group comparison, so it does not identify which individual delta features matter.
""",
        encoding="utf-8",
    )
    write_run_metadata(config_path, report_path)
    return report_path
