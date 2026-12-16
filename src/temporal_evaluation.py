from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)

from .data import PROJECT_ROOT
from .evaluation import _make_pipeline
from .features import EXCLUDED_FEATURE_COLUMNS
from .reproducibility import write_run_metadata


@dataclass(frozen=True)
class TemporalFold:
    number: int
    training_indices: np.ndarray
    validation_indices: np.ndarray
    validation_start: pd.Timestamp
    training_cutoff: pd.Timestamp


def make_temporal_folds(
    frame: pd.DataFrame,
    *,
    date_column: str,
    id_column: str,
    folds: int = 5,
    gap_days: int = 90,
    validation_fraction: float = 0.5,
) -> tuple[pd.DataFrame, list[TemporalFold]]:
    """Sort rows and create expanding-window folds over the final time segment."""
    if folds < 2:
        raise ValueError("Temporal evaluation requires at least two folds.")
    if gap_days < 0:
        raise ValueError("gap_days must be non-negative.")
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between zero and one.")
    missing_columns = {date_column, id_column} - set(frame.columns)
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing_columns)}")

    ordered = frame.copy()
    ordered[date_column] = pd.to_datetime(ordered[date_column], errors="raise")
    if ordered[date_column].isna().any():
        raise ValueError(f"'{date_column}' must not contain missing dates.")
    if ordered[id_column].isna().any():
        raise ValueError(f"'{id_column}' must not contain missing IDs.")
    ordered = ordered.sort_values(
        [date_column, id_column],
        kind="mergesort",
    ).reset_index(drop=True)

    first_validation_index = int(len(ordered) * (1 - validation_fraction))
    validation_positions = np.arange(first_validation_index, len(ordered))
    if len(validation_positions) < folds:
        raise ValueError(
            "The validation segment must contain at least one row per fold."
        )

    dates = ordered[date_column]
    blocks = np.array_split(validation_positions, folds)
    temporal_folds = []
    for fold_number, validation_indices in enumerate(blocks, start=1):
        validation_start = dates.iloc[validation_indices[0]]
        training_cutoff = validation_start - pd.Timedelta(days=gap_days)
        preceding_rows = np.arange(len(ordered)) < validation_indices[0]
        training_indices = np.flatnonzero(
            preceding_rows & dates.le(training_cutoff).to_numpy()
        )
        if len(training_indices) == 0:
            raise ValueError(
                f"Fold {fold_number} has no training rows at least "
                f"{gap_days} days before validation."
            )
        if dates.iloc[training_indices].max() > training_cutoff:
            raise RuntimeError(f"Temporal gap violated in fold {fold_number}.")
        temporal_folds.append(
            TemporalFold(
                number=fold_number,
                training_indices=training_indices,
                validation_indices=validation_indices,
                validation_start=validation_start,
                training_cutoff=training_cutoff,
            )
        )
    return ordered, temporal_folds


def _observed_target_indices(
    target: pd.Series,
    indices: np.ndarray,
) -> np.ndarray:
    """Keep only indexed rows with an observed regression target."""
    return indices[target.iloc[indices].notna().to_numpy()]


def _numeric_summary(
    folds: list[dict[str, float | int]],
    metric: str,
) -> tuple[float, float]:
    scores = np.asarray([fold[metric] for fold in folds], dtype=float)
    return float(scores.mean()), float(scores.std(ddof=0))


def _fmt_metric(value: float, digits: int = 4) -> str:
    return f"{value:.{digits}f}"


def _fold_rows(
    experiments: list[dict],
    metrics: tuple[tuple[str, str, int], ...],
    *,
    include_counts: bool,
) -> str:
    rows = []
    for experiment in experiments:
        for fold in experiment["folds"]:
            metric_values = [
                _fmt_metric(float(fold[name]), digits)
                for name, _, digits in metrics
            ]
            transform = (
                f" {experiment['target_transform']} |"
                if "target_transform" in experiment
                else ""
            )
            counts = (
                f" {fold['train_rows']} | {fold['validation_rows']} |"
                if include_counts
                else ""
            )
            rows.append(
                f"| {fold['fold']} | {experiment['model']} | "
                f"{transform}{counts} {' | '.join(metric_values)} |"
            )
    return "\n".join(rows)


def _summary_rows(
    experiments: list[dict],
    metrics: tuple[tuple[str, str, int], ...],
) -> str:
    rows = []
    for experiment in experiments:
        metric_values = []
        for name, _, digits in metrics:
            mean, standard_deviation = _numeric_summary(
                experiment["folds"],
                name,
            )
            metric_values.append(
                f"{_fmt_metric(mean, digits)} ± "
                f"{_fmt_metric(standard_deviation, digits)}"
            )
        transform = (
            f" {experiment['target_transform']} |"
            if "target_transform" in experiment
            else ""
        )
        rows.append(
            f"| {experiment['model']} |{transform} "
            f"{' | '.join(metric_values)} |"
        )
    return "\n".join(rows)


def _target_comparisons(regression_results: list[dict]) -> str:
    rows = []
    models = dict.fromkeys(result["model"] for result in regression_results)
    for model_name in models:
        experiments = {
            result["target_transform"]: result
            for result in regression_results
            if result["model"] == model_name
        }
        logged = experiments["log1p + expm1"]
        direct = experiments["direct euro"]
        log_rmse, log_rmse_std = _numeric_summary(logged["folds"], "rmse")
        direct_rmse, direct_rmse_std = _numeric_summary(direct["folds"], "rmse")
        log_r2, log_r2_std = _numeric_summary(logged["folds"], "r2")
        direct_r2, direct_r2_std = _numeric_summary(direct["folds"], "r2")

        if direct_rmse < log_rmse and direct_r2 > log_r2:
            performance = "improves both mean RMSE and mean R²"
        elif direct_rmse > log_rmse and direct_r2 < log_r2:
            performance = "worsens both mean RMSE and mean R²"
        elif np.isclose(direct_rmse, log_rmse) and np.isclose(direct_r2, log_r2):
            performance = "mean results are unchanged"
        else:
            performance = "trade-off between mean RMSE and mean R²"

        rmse_stability = direct_rmse_std < log_rmse_std
        r2_stability = direct_r2_std < log_r2_std
        if rmse_stability and r2_stability:
            stability = "lower standard deviation for both RMSE and R²"
        elif rmse_stability:
            stability = "lower standard deviation for RMSE only"
        elif r2_stability:
            stability = "lower standard deviation for R² only"
        else:
            stability = "no lower standard deviation for both metrics"
        rows.append(
            f"| {model_name} | {performance}; {stability} "
            f"(Δ RMSE={direct_rmse - log_rmse:+.2f} €, "
            f"Δ R²={direct_r2 - log_r2:+.4f}; "
            f"σ RMSE {log_rmse_std:.2f}→{direct_rmse_std:.2f} €, "
            f"σ R² {log_r2_std:.4f}→{direct_r2_std:.4f}) |"
        )
    return "\n".join(rows)


def _format_temporal_report(
    *,
    frame: pd.DataFrame,
    date_column: str,
    id_column: str,
    classification_target: str,
    regression_target: str,
    folds: list[TemporalFold],
    gap_days: int,
    validation_fraction: float,
    threshold: float,
    min_frequency: int,
    classification_results: list[dict],
    regression_results: list[dict],
    lightgbm_available: bool,
) -> str:
    classification_metrics = (
        ("roc_auc", "ROC AUC", 4),
        ("average_precision", "Average Precision", 4),
        ("precision", "Precision", 4),
        ("recall", "Recall", 4),
        ("f1", "F1", 4),
    )
    regression_metrics = (
        ("mae", "MAE (€)", 2),
        ("rmse", "RMSE (€)", 2),
        ("r2", "R²", 4),
    )
    classification_fold_rows = _fold_rows(
        classification_results,
        classification_metrics,
        include_counts=True,
    )
    classification_summary_rows = _summary_rows(
        classification_results,
        classification_metrics,
    )
    regression_fold_rows = _fold_rows(
        regression_results,
        regression_metrics,
        include_counts=True,
    )
    regression_summary_rows = _summary_rows(
        regression_results,
        regression_metrics,
    )
    comparison_rows = _target_comparisons(regression_results)
    optional_models = (
        "RandomForestRegressor included; LightGBM available."
        if lightgbm_available
        else "RandomForestRegressor included; LightGBM is not installed in the environment."
    )

    return f"""# ETAI 2026/27 temporal validation

## Protocol

- Rows: {len(frame):,}; dates: {frame[date_column].min().date()} – {frame[date_column].max().date()}.
- Data sorted by ascending `{date_column}`, then ascending `{id_column}` for matching dates.
- Validation: the final {validation_fraction:.0%} of rows, divided into {len(folds)} chronological blocks. Each training fold uses only rows before its validation block and with a date no later than {gap_days} days before validation starts.
- Pipelines are created and refitted for every fold. Median numeric imputation, `most_frequent` categorical imputation, `OneHotEncoder(handle_unknown="ignore", min_frequency={min_frequency})`, and scaling are all part of the pipeline's `ColumnTransformer`.
- Classification: `LogisticRegression` + `PowerTransformer`; `HistGradientBoostingClassifier` + `StandardScaler`. Explicit threshold: {threshold:.2f}.
- Regression: `Ridge` + `QuantileTransformer`, `HistGradientBoostingRegressor`, and `RandomForestRegressor` + `StandardScaler`; squared-error loss is used for both tree models. {optional_models}
- For each regression fold, only rows with observed `{regression_target}` targets are selected in both training and validation. Missing values are not converted to zero. The `log1p` transformation is applied only to the training target; evaluation is in euros after `expm1` and clipping predictions at zero.
- Standard deviations are reported as population standard deviations (`ddof=0`).

## Classification: `{classification_target}`

Results by fold.

| Fold | Model | Training rows | Validation rows | ROC AUC | Average Precision | Precision | Recall | F1 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
{classification_fold_rows}

Mean ± standard deviation over the {len(folds)} folds.

| Model | ROC AUC | Average Precision | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
{classification_summary_rows}

## Regression: `{regression_target}`

Results by fold. `Training rows` and `Validation rows` count only rows with observed targets.

| Fold | Model | Target transformation | Training rows | Validation rows | MAE (€) | RMSE (€) | R² |
|---:|---|---|---:|---:|---:|---:|---:|
{regression_fold_rows}

Mean ± standard deviation over the {len(folds)} folds.

| Model | Target transformation | MAE (€) | RMSE (€) | R² |
|---|---|---:|---:|---:|
{regression_summary_rows}

### Direct target versus `log1p` + `expm1`

The comparison uses the same folds, predictors, and models. A lower standard deviation across folds is used as an indicator of greater stability.

| Model | Outcome with direct euro target |
|---|---|
{comparison_rows}

This table determines whether the direct target improves (or worsens) the mean RMSE and R² and reduces fold-to-fold variability. This experiment does not include a no-gap baseline or a shuffled split, so it does not quantify the gap's improvement relative to those protocols.

## Leakage checks

- Features exclude ID, customer ID, the raw date, random noise, and the targets.
- For each fold, the training cutoff is calculated only from the validation start date; no observation later than the cutoff is included in training.
- Imputers, encoders, and scalers learn their parameters only when `fit` is called on the training fold.
- For regression, the observed-target mask is applied separately to the training and validation sets after the temporal split.
"""


def run_temporal_evaluation(config_path: Path) -> Path:
    """Run temporal classification/regression CV and write a Markdown report."""
    with config_path.open(encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)

    data_config = config["data"]
    evaluation_config = config.get("evaluation", {})
    temporal_config = config.get("temporal_evaluation", {})
    folds_count = int(temporal_config.get("folds", 5))
    gap_days = int(temporal_config.get("gap_days", 90))
    validation_fraction = float(
        temporal_config.get("validation_fraction", 0.5)
    )
    threshold = float(temporal_config.get("classification_threshold", 0.5))
    min_frequency = int(evaluation_config.get("one_hot_min_frequency", 5))
    seed = int(config["seed"])
    if not 0 <= threshold <= 1:
        raise ValueError("classification_threshold must be between zero and one.")
    if min_frequency < 1:
        raise ValueError("one_hot_min_frequency must be at least one.")

    feature_config = config["feature_engineering"]
    train_path = PROJECT_ROOT / feature_config["train_output_path"]
    dtype = {
        data_config["id_column"]: "string",
        data_config["customer_id_column"]: "string",
    }
    frame = pd.read_csv(
        train_path,
        dtype=dtype,
        keep_default_na=False,
        na_values=[""],
    )
    classification_target = data_config["classification_target"]
    regression_target = data_config["regression_target"]
    required_targets = {classification_target, regression_target}
    missing_targets = required_targets - set(frame.columns)
    if missing_targets:
        raise ValueError(f"Training data is missing targets: {sorted(missing_targets)}")

    ordered, folds = make_temporal_folds(
        frame,
        date_column=data_config["date_column"],
        id_column=data_config["id_column"],
        folds=folds_count,
        gap_days=gap_days,
        validation_fraction=validation_fraction,
    )
    excluded = set(EXCLUDED_FEATURE_COLUMNS)
    excluded.update(
        {
            data_config["id_column"],
            data_config["customer_id_column"],
            data_config["date_column"],
            classification_target,
            regression_target,
        }
    )
    feature_columns = [column for column in ordered.columns if column not in excluded]
    if not feature_columns:
        raise ValueError("No predictor columns remain after excluding IDs and targets.")
    features = ordered[feature_columns]
    numeric_columns = features.select_dtypes(include=[np.number]).columns.tolist()
    categorical_columns = [
        column for column in feature_columns if column not in numeric_columns
    ]

    labels = pd.to_numeric(ordered[classification_target], errors="raise")
    if labels.isna().any() or not labels.isin([0, 1]).all():
        raise ValueError(
            f"'{classification_target}' must contain only observed binary labels 0/1."
        )
    classifier_specs = (
        (
            "LogisticRegression",
            lambda: LogisticRegression(max_iter=2000, random_state=seed),
            "PowerTransformer",
        ),
        (
            "HistGradientBoostingClassifier",
            lambda: HistGradientBoostingClassifier(random_state=seed),
            "StandardScaler",
        ),
    )
    classification_results = []
    for model_name, estimator_factory, scaler_name in classifier_specs:
        fold_results = []
        for fold in folds:
            train_indices = fold.training_indices
            validation_indices = fold.validation_indices
            train_labels = labels.iloc[train_indices]
            validation_labels = labels.iloc[validation_indices]
            if train_labels.nunique() != 2 or validation_labels.nunique() != 2:
                raise ValueError(
                    f"Fold {fold.number} needs both classes in train and validation."
                )
            model = _make_pipeline(
                numeric_columns,
                categorical_columns,
                min_frequency,
                estimator_factory(),
                numeric_scaler=scaler_name,
                seed=seed,
                dense_one_hot=True,
            )
            model.fit(features.iloc[train_indices], train_labels)
            probabilities = model.predict_proba(
                features.iloc[validation_indices]
            )[:, 1]
            predictions = probabilities >= threshold
            fold_results.append(
                {
                    "fold": fold.number,
                    "train_rows": len(train_indices),
                    "validation_rows": len(validation_indices),
                    "roc_auc": roc_auc_score(validation_labels, probabilities),
                    "average_precision": average_precision_score(
                        validation_labels,
                        probabilities,
                    ),
                    "precision": precision_score(
                        validation_labels,
                        predictions,
                        zero_division=0,
                    ),
                    "recall": recall_score(
                        validation_labels,
                        predictions,
                        zero_division=0,
                    ),
                    "f1": f1_score(
                        validation_labels,
                        predictions,
                        zero_division=0,
                    ),
                }
            )
        classification_results.append(
            {
                "model": model_name,
                "folds": fold_results,
            }
        )

    regression_values = pd.to_numeric(
        ordered[regression_target],
        errors="raise",
    )
    observed_values = regression_values.dropna()
    if (observed_values < 0).any():
        raise ValueError(f"'{regression_target}' contains negative spending values.")
    regressor_specs = [
        ("Ridge", lambda: Ridge(alpha=1.0), "QuantileTransformer"),
        (
            "HistGradientBoostingRegressor",
            lambda: HistGradientBoostingRegressor(
                loss="squared_error",
                random_state=seed,
            ),
            "StandardScaler",
        ),
        (
            "RandomForestRegressor",
            lambda: RandomForestRegressor(
                n_estimators=300,
                min_samples_leaf=2,
                n_jobs=-1,
                random_state=seed,
                criterion="squared_error",
            ),
            "StandardScaler",
        ),
    ]
    lightgbm_available = find_spec("lightgbm") is not None
    if lightgbm_available:
        from lightgbm import LGBMRegressor

        regressor_specs.append(
            (
                "LGBMRegressor",
                lambda: LGBMRegressor(
                    objective="regression",
                    n_estimators=300,
                    random_state=seed,
                    n_jobs=-1,
                    verbosity=-1,
                ),
                "StandardScaler",
            )
        )
    target_transforms = (
        ("log1p + expm1", True),
        ("direct euro", False),
    )
    regression_results = []
    for model_name, estimator_factory, scaler_name in regressor_specs:
        for transform_name, use_log_target in target_transforms:
            fold_results = []
            for fold in folds:
                train_indices = _observed_target_indices(
                    regression_values,
                    fold.training_indices,
                )
                validation_indices = _observed_target_indices(
                    regression_values,
                    fold.validation_indices,
                )
                if len(train_indices) == 0 or len(validation_indices) == 0:
                    raise ValueError(
                        f"Fold {fold.number} has no observed regression targets "
                        "in train or validation."
                    )
                actual_train = regression_values.iloc[train_indices].astype(float)
                actual_validation = (
                    regression_values.iloc[validation_indices].astype(float)
                )
                training_target = (
                    np.log1p(actual_train) if use_log_target else actual_train
                )
                model = _make_pipeline(
                    numeric_columns,
                    categorical_columns,
                    min_frequency,
                    estimator_factory(),
                    numeric_scaler=scaler_name,
                    seed=seed,
                    dense_one_hot=True,
                )
                model.fit(features.iloc[train_indices], training_target)
                predictions = model.predict(features.iloc[validation_indices])
                if use_log_target:
                    predictions = np.clip(np.expm1(predictions), 0, None)
                residuals = actual_validation.to_numpy() - predictions
                fold_results.append(
                    {
                        "fold": fold.number,
                        "train_rows": len(train_indices),
                        "validation_rows": len(validation_indices),
                        "mae": mean_absolute_error(
                            actual_validation,
                            predictions,
                        ),
                        "rmse": float(np.sqrt(np.mean(residuals**2))),
                        "r2": r2_score(actual_validation, predictions),
                    }
                )
            regression_results.append(
                {
                    "model": model_name,
                    "target_transform": transform_name,
                    "folds": fold_results,
                }
            )

    report_path = PROJECT_ROOT / temporal_config.get(
        "report_path",
        "reports/temporal_cv_results.md",
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report = _format_temporal_report(
        frame=ordered,
        date_column=data_config["date_column"],
        id_column=data_config["id_column"],
        classification_target=classification_target,
        regression_target=regression_target,
        folds=folds,
        gap_days=gap_days,
        validation_fraction=validation_fraction,
        threshold=threshold,
        min_frequency=min_frequency,
        classification_results=classification_results,
        regression_results=regression_results,
        lightgbm_available=lightgbm_available,
    )
    report_path.write_text(report, encoding="utf-8")
    write_run_metadata(config_path, report_path)
    return report_path
