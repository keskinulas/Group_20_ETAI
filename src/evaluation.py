from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    PowerTransformer,
    QuantileTransformer,
    RobustScaler,
    StandardScaler,
)

from .data import PROJECT_ROOT
from .features import (
    EXCLUDED_FEATURE_COLUMNS,
    RATIO_FEATURE_COLUMNS,
    WINDOW_DELTA_FEATURE_COLUMNS,
)
from .reproducibility import write_run_metadata

NUMERIC_SCALERS = (
    "RobustScaler",
    "PowerTransformer",
    "QuantileTransformer",
    "Arcsinh + StandardScaler",
    "StandardScaler",
)


def _make_numeric_scaler(name: str, seed: int) -> TransformerMixin:
    if name == "RobustScaler":
        return RobustScaler(quantile_range=(25.0, 75.0))
    if name == "PowerTransformer":
        return PowerTransformer(method="yeo-johnson", standardize=True)
    if name == "QuantileTransformer":
        return QuantileTransformer(
            n_quantiles=500,
            output_distribution="normal",
            random_state=seed,
        )
    if name == "Arcsinh + StandardScaler":
        return Pipeline(
            [
                ("arcsinh", FunctionTransformer(np.arcsinh)),
                ("standard_scaler", StandardScaler()),
            ]
        )
    if name == "StandardScaler":
        return StandardScaler()
    raise ValueError(f"Unknown numeric scaler: {name}")


def _make_pipeline(
    numeric_columns: list[str],
    categorical_columns: list[str],
    min_frequency: int,
    estimator: BaseEstimator,
    *,
    numeric_scaler: str,
    seed: int,
    dense_one_hot: bool = True,
) -> Pipeline:
    transformers = []
    if numeric_columns:
        numeric_transformer = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", _make_numeric_scaler(numeric_scaler, seed)),
            ]
        )
        transformers.append(
            ("num", numeric_transformer, numeric_columns)
        )
    if categorical_columns:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "encoder",
                            OneHotEncoder(
                                handle_unknown="ignore",
                                min_frequency=min_frequency,
                                sparse_output=not dense_one_hot,
                            ),
                        ),
                    ]
                ),
                categorical_columns,
            )
        )
    if not transformers:
        raise ValueError("No numeric or categorical predictors were found.")

    return Pipeline(
        [
            ("preprocessor", ColumnTransformer(transformers=transformers)),
            ("model", estimator),
        ]
    )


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


def run_grouped_evaluation(config_path: Path) -> Path:
    with config_path.open(encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)

    data_config = config["data"]
    evaluation_config = config.get("evaluation", {})
    folds = int(evaluation_config.get("folds", 5))
    min_frequency = int(evaluation_config.get("one_hot_min_frequency", 5))
    seed = int(config["seed"])
    if folds < 2:
        raise ValueError("Grouped evaluation requires at least two folds.")
    if min_frequency < 1:
        raise ValueError("one_hot_min_frequency must be at least one.")

    feature_config = config["feature_engineering"]
    train_path = PROJECT_ROOT / feature_config["train_output_path"]
    test_path = PROJECT_ROOT / feature_config["test_output_path"]
    dtype = {
        data_config["id_column"]: "string",
        data_config["customer_id_column"]: "string",
    }
    read_options = {"dtype": dtype, "keep_default_na": False, "na_values": [""]}
    train = pd.read_csv(train_path, **read_options)
    test = pd.read_csv(test_path, **read_options)

    customer_column = data_config["customer_id_column"]
    if customer_column not in train or train[customer_column].isna().any():
        raise ValueError("Training data must have a customer_id for every row.")
    groups = train[customer_column]
    if groups.nunique() < folds:
        raise ValueError(
            f"GroupKFold requires at least {folds} distinct customer IDs."
        )

    targets = {
        data_config["classification_target"],
        data_config["regression_target"],
    }
    missing_targets = targets - set(train.columns)
    if missing_targets:
        raise ValueError(f"Training data is missing target columns: {sorted(missing_targets)}")

    excluded = set(EXCLUDED_FEATURE_COLUMNS)
    excluded.update(
        {
            data_config["id_column"],
            customer_column,
            data_config["date_column"],
            *targets,
        }
    )
    feature_columns = [column for column in train.columns if column not in excluded]
    missing_ratio_columns = set(RATIO_FEATURE_COLUMNS) - set(feature_columns)
    if missing_ratio_columns:
        raise ValueError(
            "Training features are missing ratio columns: "
            f"{sorted(missing_ratio_columns)}"
        )
    ratio_column_set = set(RATIO_FEATURE_COLUMNS)
    window_delta_column_set = set(WINDOW_DELTA_FEATURE_COLUMNS)
    feature_views = {
        "Full": feature_columns,
        "Full (no window deltas)": [
            column
            for column in feature_columns
            if column not in window_delta_column_set
        ],
        "Base (no ratios)": [
            column for column in feature_columns if column not in ratio_column_set
        ],
        "Ratios only": [
            column for column in feature_columns if column in ratio_column_set
        ],
    }
    missing_test_columns = [
        column for column in feature_columns if column not in test.columns
    ]
    if missing_test_columns:
        raise ValueError(
            f"Test data is missing predictors: {missing_test_columns}"
        )

    features = train[feature_columns]
    test_features = test[feature_columns]
    numeric_columns = features.select_dtypes(include=[np.number]).columns.tolist()
    categorical_columns = [
        column for column in feature_columns if column not in numeric_columns
    ]

    classification_target = data_config["classification_target"]
    labels = train[classification_target].astype(int)
    if labels.nunique() != 2:
        raise ValueError("Classification target must contain exactly two classes.")
    classification_splits = {
        "KFold": list(
            KFold(n_splits=folds, shuffle=True, random_state=seed).split(
                features,
                labels,
            )
        ),
        "GroupKFold": list(
            GroupKFold(n_splits=folds).split(features, labels, groups)
        ),
    }
    classifier_specs = [
        (
            "LogisticRegression",
            lambda: LogisticRegression(max_iter=2000, random_state=seed),
            False,
        ),
        (
            "HistGradientBoostingClassifier",
            lambda: HistGradientBoostingClassifier(random_state=seed),
            True,
        ),
    ]
    classification_results = []
    for split_name, splits in classification_splits.items():
        for model_name, estimator_factory, dense_one_hot in classifier_specs:
            for scaler_name in NUMERIC_SCALERS:
                fold_results = []
                for fold_number, (training_indices, validation_indices) in enumerate(
                    splits,
                    start=1,
                ):
                    if split_name == "GroupKFold":
                        _assert_group_separation(
                            groups,
                            training_indices,
                            validation_indices,
                            fold_number,
                        )
                    model = _make_pipeline(
                        numeric_columns,
                        categorical_columns,
                        min_frequency,
                        estimator_factory(),
                        numeric_scaler=scaler_name,
                        seed=seed,
                        dense_one_hot=dense_one_hot,
                    )
                    model.fit(
                        features.iloc[training_indices],
                        labels.iloc[training_indices],
                    )
                    probabilities = model.predict_proba(
                        features.iloc[validation_indices]
                    )[:, 1]
                    validation_labels = labels.iloc[validation_indices]
                    fold_results.append(
                        {
                            "fold": fold_number,
                            "rows": len(validation_indices),
                            "groups": groups.iloc[validation_indices].nunique(),
                            "roc_auc": roc_auc_score(
                                validation_labels,
                                probabilities,
                            ),
                            "average_precision": average_precision_score(
                                validation_labels,
                                probabilities,
                            ),
                        }
                    )
                classification_results.append(
                    {
                        "split": split_name,
                        "model": model_name,
                        "scaler": scaler_name,
                        "folds": fold_results,
                    }
                )

    regression_target = data_config["regression_target"]
    regression_mask = train[regression_target].notna()
    regression_values = pd.to_numeric(
        train.loc[regression_mask, regression_target],
        errors="raise",
    ).astype(float)
    if (regression_values < 0).any():
        raise ValueError("Regression target contains negative spending values.")
    regression_features = features.loc[regression_mask]
    regression_groups = groups.loc[regression_mask]
    if regression_groups.nunique() < folds:
        raise ValueError(
            f"Regression requires at least {folds} customers with observed targets."
        )
    logged_regression_values = np.log1p(regression_values)
    regression_splits = {
        "KFold": list(
            KFold(n_splits=folds, shuffle=True, random_state=seed).split(
                regression_features,
                logged_regression_values,
            )
        ),
        "GroupKFold": list(
            GroupKFold(n_splits=folds).split(
                regression_features,
                logged_regression_values,
                regression_groups,
            )
        ),
    }
    regression_fold_diagnostics = []
    for split_name, splits in regression_splits.items():
        for fold_number, (_, validation_indices) in enumerate(splits, start=1):
            regression_fold_diagnostics.append(
                {
                    "split": split_name,
                    **_regression_fold_diagnostic(
                        regression_groups,
                        regression_values,
                        validation_indices,
                        fold_number,
                    ),
                }
            )
    regressor_specs = [
        ("Ridge", lambda: Ridge(alpha=1.0), False),
        (
            "HistGradientBoostingRegressor",
            lambda: HistGradientBoostingRegressor(random_state=seed),
            True,
        ),
    ]
    regression_results = []
    for split_name, splits in regression_splits.items():
        for model_name, estimator_factory, dense_one_hot in regressor_specs:
            for scaler_name in NUMERIC_SCALERS:
                fold_results = []
                for fold_number, (training_indices, validation_indices) in enumerate(
                    splits,
                    start=1,
                ):
                    if split_name == "GroupKFold":
                        _assert_group_separation(
                            regression_groups,
                            training_indices,
                            validation_indices,
                            fold_number,
                        )
                    model = _make_pipeline(
                        numeric_columns,
                        categorical_columns,
                        min_frequency,
                        estimator_factory(),
                        numeric_scaler=scaler_name,
                        seed=seed,
                        dense_one_hot=dense_one_hot,
                    )
                    model.fit(
                        regression_features.iloc[training_indices],
                        logged_regression_values.iloc[training_indices],
                    )
                    predictions = np.clip(
                        np.expm1(
                            model.predict(
                                regression_features.iloc[validation_indices]
                            )
                        ),
                        0,
                        None,
                    )
                    actual = regression_values.iloc[validation_indices]
                    residuals = actual.to_numpy() - predictions
                    fold_results.append(
                        {
                            "fold": fold_number,
                            "rows": len(validation_indices),
                            "groups": regression_groups.iloc[
                                validation_indices
                            ].nunique(),
                            "mae": mean_absolute_error(actual, predictions),
                            "rmse": float(np.sqrt(np.mean(residuals**2))),
                            "r2": r2_score(actual, predictions),
                        }
                    )
                regression_results.append(
                    {
                        "split": split_name,
                        "model": model_name,
                        "scaler": scaler_name,
                        "folds": fold_results,
                    }
                )

    ablation_classifier_scalers = {
        "LogisticRegression": "PowerTransformer",
        "HistGradientBoostingClassifier": "StandardScaler",
    }
    ablation_regressor_scalers = {
        "Ridge": "QuantileTransformer",
        "HistGradientBoostingRegressor": "StandardScaler",
    }
    classification_ablation_results = []
    for split_name, splits in classification_splits.items():
        for view_name, view_columns in feature_views.items():
            view_features = features[view_columns]
            view_numeric_columns = view_features.select_dtypes(
                include=[np.number]
            ).columns.tolist()
            view_categorical_columns = [
                column
                for column in view_columns
                if column not in view_numeric_columns
            ]
            for model_name, estimator_factory, dense_one_hot in classifier_specs:
                scaler_name = ablation_classifier_scalers[model_name]
                fold_results = []
                for fold_number, (training_indices, validation_indices) in enumerate(
                    splits,
                    start=1,
                ):
                    if split_name == "GroupKFold":
                        _assert_group_separation(
                            groups,
                            training_indices,
                            validation_indices,
                            fold_number,
                        )
                    model = _make_pipeline(
                        view_numeric_columns,
                        view_categorical_columns,
                        min_frequency,
                        estimator_factory(),
                        numeric_scaler=scaler_name,
                        seed=seed,
                        dense_one_hot=dense_one_hot,
                    )
                    model.fit(
                        view_features.iloc[training_indices],
                        labels.iloc[training_indices],
                    )
                    probabilities = model.predict_proba(
                        view_features.iloc[validation_indices]
                    )[:, 1]
                    validation_labels = labels.iloc[validation_indices]
                    fold_results.append(
                        {
                            "fold": fold_number,
                            "rows": len(validation_indices),
                            "roc_auc": roc_auc_score(
                                validation_labels,
                                probabilities,
                            ),
                            "average_precision": average_precision_score(
                                validation_labels,
                                probabilities,
                            ),
                        }
                    )
                classification_ablation_results.append(
                    {
                        "split": split_name,
                        "feature_view": view_name,
                        "feature_count": len(view_columns),
                        "model": model_name,
                        "scaler": scaler_name,
                        "folds": fold_results,
                    }
                )

    regression_ablation_results = []
    for split_name, splits in regression_splits.items():
        for view_name, view_columns in feature_views.items():
            view_features = features.loc[regression_mask, view_columns]
            view_numeric_columns = view_features.select_dtypes(
                include=[np.number]
            ).columns.tolist()
            view_categorical_columns = [
                column
                for column in view_columns
                if column not in view_numeric_columns
            ]
            for model_name, estimator_factory, dense_one_hot in regressor_specs:
                scaler_name = ablation_regressor_scalers[model_name]
                fold_results = []
                for fold_number, (training_indices, validation_indices) in enumerate(
                    splits,
                    start=1,
                ):
                    if split_name == "GroupKFold":
                        _assert_group_separation(
                            regression_groups,
                            training_indices,
                            validation_indices,
                            fold_number,
                        )
                    model = _make_pipeline(
                        view_numeric_columns,
                        view_categorical_columns,
                        min_frequency,
                        estimator_factory(),
                        numeric_scaler=scaler_name,
                        seed=seed,
                        dense_one_hot=dense_one_hot,
                    )
                    model.fit(
                        view_features.iloc[training_indices],
                        logged_regression_values.iloc[training_indices],
                    )
                    predictions = np.clip(
                        np.expm1(
                            model.predict(
                                view_features.iloc[validation_indices]
                            )
                        ),
                        0,
                        None,
                    )
                    actual = regression_values.iloc[validation_indices]
                    fold_results.append(
                        {
                            "fold": fold_number,
                            "rows": len(validation_indices),
                            "mae": mean_absolute_error(actual, predictions),
                            "rmse": float(
                                np.sqrt(np.mean((actual.to_numpy() - predictions) ** 2))
                            ),
                            "r2": r2_score(actual, predictions),
                        }
                    )
                regression_ablation_results.append(
                    {
                        "split": split_name,
                        "feature_view": view_name,
                        "feature_count": len(view_columns),
                        "model": model_name,
                        "scaler": scaler_name,
                        "folds": fold_results,
                    }
                )

    compatibility_models = []
    for model_specs, target_features, target_values, is_classifier in (
        (classifier_specs, features, labels, True),
        (regressor_specs, regression_features, logged_regression_values, False),
    ):
        for model_name, estimator_factory, dense_one_hot in model_specs:
            for scaler_name in NUMERIC_SCALERS:
                model = _make_pipeline(
                    numeric_columns,
                    categorical_columns,
                    min_frequency,
                    estimator_factory(),
                    numeric_scaler=scaler_name,
                    seed=seed,
                    dense_one_hot=dense_one_hot,
                )
                model.fit(target_features, target_values)
                predictions = (
                    model.predict_proba(test_features)[:, 1]
                    if is_classifier
                    else np.clip(np.expm1(model.predict(test_features)), 0, None)
                )
                if len(predictions) != len(test) or not np.isfinite(predictions).all():
                    raise RuntimeError(
                        f"{model_name} with {scaler_name} failed the test-data "
                        "compatibility check."
                    )
                compatibility_models.append(f"{model_name} + {scaler_name}")

    unknown_categories = {}
    for column in categorical_columns:
        known = set(train[column].dropna().astype(str))
        unseen = set(test[column].dropna().astype(str)) - known
        if unseen:
            unknown_categories[column] = len(unseen)

    report_path = PROJECT_ROOT / evaluation_config.get(
        "report_path",
        "reports/grouped_cv_results.md",
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        _format_report(
            train=train,
            test=test,
            feature_columns=feature_columns,
            groups=groups,
            regression_mask=regression_mask,
            folds=folds,
            seed=seed,
            min_frequency=min_frequency,
            classification_results=classification_results,
            regression_results=regression_results,
            classification_ablation_results=classification_ablation_results,
            regression_ablation_results=regression_ablation_results,
            feature_view_counts={
                view_name: len(view_columns)
                for view_name, view_columns in feature_views.items()
            },
            regression_fold_diagnostics=regression_fold_diagnostics,
            unknown_categories=unknown_categories,
            compatibility_models=compatibility_models,
            regression_target=regression_target,
            report_date=date.today().isoformat(),
        ),
        encoding="utf-8",
    )
    write_run_metadata(config_path, report_path)
    return report_path


def _format_report(
    *,
    train: pd.DataFrame,
    test: pd.DataFrame,
    feature_columns: list[str],
    groups: pd.Series,
    regression_mask: pd.Series,
    folds: int,
    seed: int,
    min_frequency: int,
    classification_results: list[dict],
    regression_results: list[dict],
    classification_ablation_results: list[dict],
    regression_ablation_results: list[dict],
    feature_view_counts: dict[str, int],
    regression_fold_diagnostics: list[dict[str, float | int]],
    unknown_categories: dict[str, int],
    compatibility_models: list[str],
    regression_target: str,
    report_date: str,
) -> str:
    def fmt(value: float, digits: int = 4) -> str:
        return f"{value:.{digits}f}"

    def experiment_rows(
        experiments: list[dict],
        metrics: tuple[tuple[str, str, int], ...],
    ) -> str:
        rows = []
        for experiment in experiments:
            folds_result = experiment["folds"]
            values = []
            for metric, _, digits in metrics:
                scores = np.asarray(
                    [fold_result[metric] for fold_result in folds_result],
                    dtype=float,
                )
                values.append(
                    f"{fmt(float(scores.mean()), digits)} ± "
                    f"{fmt(float(scores.std()), digits)}"
                )
            rows.append(
                f"| {experiment['split']} | {experiment['model']} | "
                f"{experiment['scaler']} | {' | '.join(values)} |"
            )
        return "\n".join(rows)

    def ablation_rows(
        experiments: list[dict],
        metrics: tuple[tuple[str, str, int], ...],
    ) -> str:
        rows = []
        for experiment in experiments:
            folds_result = experiment["folds"]
            values = []
            for metric, _, digits in metrics:
                scores = np.asarray(
                    [fold_result[metric] for fold_result in folds_result],
                    dtype=float,
                )
                values.append(
                    f"{fmt(float(scores.mean()), digits)} ± "
                    f"{fmt(float(scores.std()), digits)}"
                )
            rows.append(
                f"| {experiment['feature_view']} | "
                f"{experiment['feature_count']} | {experiment['split']} | "
                f"{experiment['model']} | {experiment['scaler']} | "
                f"{' | '.join(values)} |"
            )
        return "\n".join(rows)

    classification_metrics = (
        ("roc_auc", "ROC AUC", 4),
        ("average_precision", "Average Precision", 4),
    )
    regression_metrics = (
        ("mae", "MAE (€)", 2),
        ("rmse", "RMSE (€)", 2),
        ("r2", "R²", 4),
    )
    classification_rows = experiment_rows(
        classification_results,
        classification_metrics,
    )
    regression_rows = experiment_rows(regression_results, regression_metrics)
    classification_ablation_rows = ablation_rows(
        classification_ablation_results,
        classification_metrics,
    )
    regression_ablation_rows = ablation_rows(
        regression_ablation_results,
        regression_metrics,
    )
    diagnostic_rows = "\n".join(
        f"| {row['split']} | {row['fold']} | {row['rows']} | {row['groups']} | "
        f"{fmt(float(row['target_sum']), 2)} | "
        f"{fmt(float(row['target_mean']), 2)} | "
        f"{fmt(float(row['largest_customer_share_pct']), 2)}% |"
        for row in regression_fold_diagnostics
    )
    unseen_summary = (
        ", ".join(f"`{column}`: {count}" for column, count in unknown_categories.items())
        if unknown_categories
        else "Nessuna categoria non vista."
    )
    observed_regression_targets = int(regression_mask.sum())
    regression_target_missing = len(train) - observed_regression_targets

    return f"""# CV and scaler comparison results

Generato il: {report_date}

## Dataset e protocollo

- Train: {len(train):,} righe; test: {len(test):,} righe.
- Predittori: {len(feature_columns)}; righe valide classificazione: {len(train):,}; righe valide regressione: {observed_regression_targets:,}; clienti: {groups.nunique():,}.
- Regimi confrontati: `KFold(n_splits={folds}, shuffle=True, random_state={seed})` e `GroupKFold(n_splits={folds})`.
- `KFold` mescola le righe e può collocare transazioni dello stesso cliente in training e validation. Con `GroupKFold`, ogni cliente rimane in un solo fold; la separazione è verificata per ogni fold.
- Per la regressione si usano solo righe con `{regression_target}` osservato. Il target viene trasformato con `log1p` per il fit e le predizioni sono riportate in euro con `expm1` e clipping a zero.
- Seed dei modelli e di `QuantileTransformer`: {seed}. Deviazioni standard riportate come popolazione (`ddof=0`).
- Imputazione numerica (`median`), scaler numerico e imputazione/codifica categorica (`most_frequent`, `OneHotEncoder(handle_unknown="ignore", min_frequency={min_frequency})`) sono dentro la pipeline e rifittati nel training fold.
- Tutti i cinque scaler sono confrontati con entrambi i modelli di ogni task, inclusi i modelli HistGradientBoosting, come richiesto.
- Da `X` sono esclusi ID, `customer_id`, data, `random_noise` e i due target.
- La verifica sul test è stata eseguita per tutte le {len(compatibility_models)} combinazioni modello-scaler; tutte le predizioni sono finite.

## Classificazione: `repeat_purchase_90d`

Media ± deviazione standard sui {folds} fold. Metrica: ROC AUC e Average Precision.

| CV | Modello | Scaler numerico | ROC AUC | Average Precision |
|---|---|---|---:|---:|
{classification_rows}

## Regressione: `{regression_target}`

Il target è mancante in {regression_target_missing:,} righe e osservato in {observed_regression_targets:,}. I valori mancanti non vengono convertiti in zero. I risultati riportano media ± deviazione standard sui {folds} fold, dopo `expm1`.

| CV | Modello | Scaler numerico | MAE (€) | RMSE (€) | R² |
|---|---|---|---:|---:|---:|
{regression_rows}

## Ablation delle feature

Le viste sono: tutte le feature ({feature_view_counts['Full']}), tutte senza le sei differenze tra finestre storiche ({feature_view_counts['Full (no window deltas)']}), feature base senza ratio ({feature_view_counts['Base (no ratios)']}) e soli ratio ({feature_view_counts['Ratios only']}). Ogni vista usa gli stessi indici dei fold del regime corrispondente; scaler e modello sono mantenuti fissi tra le viste.

Scelte fisse per modello, sulla base del confronto scaler precedente: LogisticRegression/PowerTransformer, HistGradientBoostingClassifier/StandardScaler, Ridge/QuantileTransformer e HistGradientBoostingRegressor/StandardScaler. Non viene selezionato uno scaler diverso per ciascuna vista.

### Classificazione

| Vista feature | N. feature | CV | Modello | Scaler fissato | ROC AUC | Average Precision |
|---|---:|---|---|---|---:|---:|
{classification_ablation_rows}

### Regressione

La regressione usa le {observed_regression_targets:,} righe con target osservato e valuta gli errori in euro dopo `expm1`.

| Vista feature | N. feature | CV | Modello | Scaler fissato | MAE (€) | RMSE (€) | R² |
|---|---:|---|---|---|---:|---:|---:|
{regression_ablation_rows}

### Composizione dei fold di regressione

La quota maggiore indica la percentuale della spesa osservata nel fold attribuibile al cliente con spesa totale più alta.

| CV | Fold | Righe | Clienti | Somma spesa (€) | Media spesa (€) | Quota cliente maggiore |
|---|---:|---:|---:|---:|---:|---:|
{diagnostic_rows}

## Compatibilità del test

Categorie presenti nel test ma non nel train: {unseen_summary}. `handle_unknown="ignore"` consente la trasformazione senza apprendere categorie dal test.

## Scaler confrontati

Tutti sono applicati alle sole feature numeriche dopo `SimpleImputer(strategy="median")`, all'interno del `ColumnTransformer`:

- `RobustScaler(quantile_range=(25.0, 75.0))`
- `PowerTransformer(method="yeo-johnson", standardize=True)`
- `QuantileTransformer(n_quantiles=500, output_distribution="normal", random_state={seed})`
- `FunctionTransformer(np.arcsinh)` seguito da `StandardScaler()`
- `StandardScaler()` (baseline)

## Interpretazione

La differenza tra i due regimi misura quanto la validazione ottimistica può dipendere dalla presenza di clienti già visti nei fold di training. `GroupKFold` è il confronto anti-leakage a livello di cliente; `KFold` rappresenta lo split casuale per riga richiesto. Le metriche aggregate sono confrontabili all'interno dello stesso regime tra scaler e modelli.
"""
