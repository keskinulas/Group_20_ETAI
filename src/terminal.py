"""Terminal workflows for training, prediction, and model explanations."""

from copy import deepcopy
import json
from pathlib import Path
import platform
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
import sklearn
import yaml

from .data import PROJECT_ROOT, clean_csv_files
from .features import engineer_feature_csvs
from .modeling import build_selected_model
from .preprocessing import (
    clean_dataset,
    merge_with_clientes,
    preprocess_customer_dataset,
)


ARTIFACT_VERSION = 1
LOCAL_EXPLANATION_METHOD = (
    "One-feature-at-a-time replacement with the training median or mode; "
    "the prediction delta is descriptive, not causal or additive."
)
BASELINE_SOURCE_COLUMNS = (
    "prior_purchase_count",
    "prior_total_spend",
    "Total Liquido",
    "Total Bruto",
    "prior_mean_gap_days",
    "prior_std_gap_days",
    "purchase_count_90d",
    "purchase_count_365d",
    "spend_90d",
    "spend_180d",
    "Total a Pagar",
    "N_ Detalhes",
    "customer_tenure_days",
)


def load_config(config_path: Path) -> dict[str, Any]:
    with config_path.open(encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)
    if not isinstance(config, dict):
        raise ValueError(f"Configuration must be a YAML mapping: {config_path}")
    return config


def _configured_path(config: dict[str, Any], key: str, default: str) -> Path:
    return PROJECT_ROOT / config.get("outputs", {}).get(key, default)


def _artifact_path(config: dict[str, Any], task: str) -> Path:
    key = "classification_model" if task == "Classification" else "regression_model"
    filename = "classification.joblib" if task == "Classification" else "regression.joblib"
    return _configured_path(config, key, f"models/{filename}")


def _read_feature_file(path: Path, config: dict[str, Any]) -> pd.DataFrame:
    data = config["data"]
    id_types = {
        column: "string"
        for column in (data["id_column"], data["customer_id_column"])
    }
    return pd.read_csv(
        path,
        dtype=id_types,
        keep_default_na=False,
        na_values=[""],
    )


def _prepare_csvs(config_path: Path, config: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    clean_csv_files(config_path)
    engineer_feature_csvs(config_path)
    feature_paths = config["feature_engineering"]
    train = _read_feature_file(
        PROJECT_ROOT / feature_paths["train_output_path"], config
    )
    test = _read_feature_file(
        PROJECT_ROOT / feature_paths["test_output_path"], config
    )
    return train, test


def _target_values(frame: pd.DataFrame, target_column: str) -> pd.Series:
    if target_column not in frame.columns:
        raise ValueError(f"Training data is missing target column '{target_column}'.")
    return pd.to_numeric(frame[target_column], errors="coerce")


def train_selected_models(config_path: Path) -> dict[str, Path]:
    config = load_config(config_path)
    train, _ = _prepare_csvs(config_path, config)
    data = config["data"]
    selected = config["modeling"]["selected"]
    output_paths: dict[str, Path] = {}

    classification_target = data["classification_target"]
    labels = _target_values(train, classification_target)
    valid_classification = labels.notna()
    if not labels.loc[valid_classification].isin([0, 1]).all():
        raise ValueError(f"'{classification_target}' must contain only binary 0/1 labels.")
    if labels.loc[valid_classification].nunique() != 2:
        raise ValueError("Classification training requires both target classes.")

    for task in ("Classification", "Regression"):
        inputs, model = build_selected_model(train, task, config)
        if task == "Classification":
            fit_rows = valid_classification
            target = labels.loc[fit_rows].astype(int)
            threshold = float(selected[task]["threshold"])
            if not 0 <= threshold <= 1:
                raise ValueError("Classification threshold must be between zero and one.")
        else:
            target_column = data["regression_target"]
            spending = _target_values(train, target_column)
            fit_rows = valid_classification & labels.eq(1) & spending.notna()
            target = spending.loc[fit_rows]
            if target.lt(0).any():
                raise ValueError(f"'{target_column}' cannot contain negative spending.")
            threshold = None

        if not fit_rows.any():
            raise ValueError(f"No valid training rows for the {task.lower()} model.")

        model.fit(inputs.loc[fit_rows], target)
        artifact = {
            "artifact_version": ARTIFACT_VERSION,
            "task": task,
            "pipeline": model,
            "input_columns": list(inputs.columns),
            "numeric_columns": inputs.select_dtypes(include="number").columns.tolist(),
            "categorical_columns": [
                column
                for column in inputs.columns
                if column not in inputs.select_dtypes(include="number").columns
            ],
            "target_column": (
                classification_target
                if task == "Classification"
                else data["regression_target"]
            ),
            "threshold": threshold,
            "selected_model": deepcopy(selected[task]),
            "project_config": deepcopy(config),
            "training_rows": int(fit_rows.sum()),
            "runtime": {
                "python": platform.python_version(),
                "scikit_learn": sklearn.__version__,
                "pandas": pd.__version__,
                "numpy": np.__version__,
            },
        }
        path = _artifact_path(config, task)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(artifact, path)
        output_paths[task] = path
        print(f"{task}: fitted on {int(fit_rows.sum())} rows; saved {path}")
    return output_paths


def _load_artifact(config: dict[str, Any], task: str) -> dict[str, Any]:
    path = _artifact_path(config, task)
    if not path.is_file():
        raise FileNotFoundError(f"Saved {task.lower()} model not found: {path}")
    artifact = joblib.load(path)
    if (
        not isinstance(artifact, dict)
        or artifact.get("artifact_version") != ARTIFACT_VERSION
        or artifact.get("task") != task
        or "pipeline" not in artifact
        or "input_columns" not in artifact
        or "numeric_columns" not in artifact
        or "categorical_columns" not in artifact
        or "project_config" not in artifact
    ):
        raise ValueError(f"Invalid or incompatible {task.lower()} model artifact: {path}")
    saved_config = artifact["project_config"]
    for section, keys in (
        ("data", ("id_column", "customer_id_column", "classification_target", "regression_target")),
        ("cleaning", None),
        ("modeling", ("selected",)),
    ):
        expected = saved_config.get(section, {})
        current = config.get(section, {})
        if section == "cleaning":
            output_keys = {
                "train_output_path",
                "test_output_path",
                "customers_output_path",
                "audit_report_path",
            }
            matches = (
                {key: value for key, value in expected.items() if key not in output_keys}
                == {
                    key: value
                    for key, value in current.items()
                    if key not in output_keys
                }
            )
        elif keys is None:
            matches = expected == current
        else:
            matches = all(expected.get(key) == current.get(key) for key in keys)
        if not matches:
            raise ValueError(
                f"The current {section} configuration differs from the saved model. "
                "Retrain the models or restore their training configuration."
            )
    return artifact


def _model_inputs(frame: pd.DataFrame, artifact: dict[str, Any]) -> pd.DataFrame:
    inputs, _ = build_selected_model(
        frame,
        artifact["task"],
        artifact["project_config"],
    )
    inputs = inputs.reindex(columns=artifact["input_columns"])
    for column in artifact["numeric_columns"]:
        inputs[column] = pd.to_numeric(inputs[column], errors="coerce")
    for column in artifact["categorical_columns"]:
        inputs[column] = inputs[column].astype(object)
    return inputs


def _probabilities(model: Any, inputs: pd.DataFrame) -> np.ndarray:
    probabilities = np.asarray(model.predict_proba(inputs))[:, 1]
    if not np.isfinite(probabilities).all():
        raise ValueError("Classification produced non-finite probabilities.")
    return probabilities


def _spending_predictions(model: Any, inputs: pd.DataFrame) -> np.ndarray:
    predictions = np.asarray(model.predict(inputs), dtype=float).reshape(-1)
    if not np.isfinite(predictions).all():
        raise ValueError("Regression produced non-finite spending predictions.")
    return np.clip(predictions, 0, None)


def make_batch_outputs(
    test: pd.DataFrame,
    probabilities: np.ndarray,
    threshold: float,
    expected_spending: np.ndarray,
    *,
    id_column: str,
    classification_target: str,
    regression_target: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if id_column not in test.columns:
        raise ValueError(f"Test data is missing ID column '{id_column}'.")
    if test[id_column].isna().any():
        raise ValueError(f"Test data contains missing values in '{id_column}'.")
    if len(test) != len(probabilities):
        raise ValueError("Classification output row count does not match test data.")

    decisions = probabilities >= threshold
    submission = test[[id_column]].copy()
    submission[classification_target] = decisions.astype("int8")

    returning = test.loc[decisions, [id_column]].copy()
    if len(returning) != len(expected_spending):
        raise ValueError("Spending predictions do not match predicted returners.")
    returning[classification_target] = 1
    returning[regression_target] = expected_spending
    return submission, returning


def predict_batch(config_path: Path) -> tuple[Path, Path]:
    config = load_config(config_path)
    classifier = _load_artifact(config, "Classification")
    regressor = _load_artifact(config, "Regression")
    _, test = _prepare_csvs(config_path, config)
    classifier_inputs = _model_inputs(test, classifier)
    probabilities = _probabilities(classifier["pipeline"], classifier_inputs)
    threshold = float(classifier["threshold"])
    predicted_returners = probabilities >= threshold

    if predicted_returners.any():
        regressor_inputs = _model_inputs(test, regressor).loc[predicted_returners]
        spending = _spending_predictions(regressor["pipeline"], regressor_inputs)
    else:
        spending = np.empty(0, dtype=float)
    data = config["data"]
    submission, spending_frame = make_batch_outputs(
        test,
        probabilities,
        threshold,
        spending,
        id_column=data["id_column"],
        classification_target=data["classification_target"],
        regression_target=data["regression_target"],
    )
    sample_path = PROJECT_ROOT / data["sample_submission_path"]
    sample = pd.read_csv(sample_path, nrows=0)
    if list(sample.columns) != list(submission.columns):
        raise ValueError(
            "Kaggle submission columns do not match sample_submission.csv: "
            f"{list(submission.columns)} != {list(sample.columns)}"
        )
    if len(submission) != len(test):
        raise ValueError("Kaggle submission does not contain every test row.")

    submission_path = _configured_path(
        config, "kaggle_csv", "outputs/kaggle_submission.csv"
    )
    spending_path = _configured_path(
        config, "spending_csv", "outputs/spending_predictions.csv"
    )
    for path, frame in (
        (submission_path, submission),
        (spending_path, spending_frame),
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path, index=False)
    print(f"Kaggle submission ({len(submission)} rows): {submission_path}")
    print(f"Predicted returners ({len(spending_frame)} rows): {spending_path}")
    return submission_path, spending_path


def _read_single_purchase(input_path: Path, config: dict[str, Any]) -> pd.DataFrame:
    purchase = json.loads(input_path.read_text(encoding="utf-8"))
    if not isinstance(purchase, dict) or not purchase:
        raise ValueError("Single-purchase input must be a non-empty JSON object.")
    data = config["data"]
    target_columns = {
        data["classification_target"],
        data["regression_target"],
    }
    supplied_targets = target_columns & purchase.keys()
    if supplied_targets:
        raise ValueError(
            "Prediction input must not contain target columns: "
            f"{sorted(supplied_targets)}"
        )
    if "Total a Pagar" not in purchase or pd.isna(purchase["Total a Pagar"]):
        raise ValueError("Single-purchase input must include 'Total a Pagar'.")

    frame = pd.DataFrame([purchase])
    required_sources = set(config["modeling"]["baseline_features"])
    required_sources.update(BASELINE_SOURCE_COLUMNS)
    for column in required_sources - set(frame.columns):
        frame[column] = pd.NA
    cleaning = config["cleaning"]
    frame = clean_dataset(frame, cleaning)

    customers_path = (
        PROJECT_ROOT / data["customers_path"]
        if data.get("customers_path")
        else None
    )
    customer_id_column = data["customer_id_column"]
    if (
        customers_path is not None
        and customers_path.exists()
        and customer_id_column in frame.columns
    ):
        customer_config = {
            **cleaning,
            "customer_id_column": customer_id_column,
        }
        customers = pd.read_csv(customers_path, dtype={customer_id_column: "string"})
        cleaned_customers = preprocess_customer_dataset(customers, customer_config)
        frame = merge_with_clientes(
            frame,
            cleaned_customers,
            customer_id_column=customer_id_column,
            duplicate_policy=cleaning.get("customer_duplicate_policy", "error"),
            drop_exact_duplicate_rows=cleaning.get(
                "drop_exact_duplicate_customer_rows", True
            ),
        )
    elif (
        customers_path is not None
        and config["data"].get("use_customers", False)
        and not customers_path.exists()
    ):
        raise FileNotFoundError(f"Customer dataset is required: {customers_path}")
    return frame


def predict_one(config_path: Path, input_path: Path) -> dict[str, Any]:
    config = load_config(config_path)
    classifier = _load_artifact(config, "Classification")
    regressor = _load_artifact(config, "Regression")
    purchase = _read_single_purchase(input_path, config)
    classification_inputs = _model_inputs(purchase, classifier)
    probability = float(_probabilities(classifier["pipeline"], classification_inputs)[0])
    threshold = float(classifier["threshold"])
    returns = probability >= threshold
    regression_inputs = _model_inputs(purchase, regressor)
    conditional_spending = float(
        _spending_predictions(regressor["pipeline"], regression_inputs)[0]
    )
    result = {
        "ID": purchase.iloc[0].get(config["data"]["id_column"]),
        "repeat_purchase_probability": probability,
        "threshold": threshold,
        "repeat_purchase_90d": int(returns),
        "spend_next_90d_if_returning": conditional_spending,
        "spend_next_90d": conditional_spending if returns else None,
    }
    print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
    return result


def _reference_row(inputs: pd.DataFrame) -> pd.DataFrame:
    reference = {}
    for column in inputs.columns:
        values = inputs[column].dropna()
        if pd.api.types.is_numeric_dtype(inputs[column]):
            reference[column] = values.median() if not values.empty else np.nan
        else:
            modes = values.mode()
            reference[column] = modes.iloc[0] if not modes.empty else np.nan
    return pd.DataFrame([reference], columns=inputs.columns)


def _model_output(model: Any, task: str, inputs: pd.DataFrame) -> float:
    if task == "Classification":
        return float(_probabilities(model, inputs)[0])
    return float(_spending_predictions(model, inputs)[0])


def local_perturbation_explanation(
    model: Any,
    task: str,
    inputs: pd.DataFrame,
    reference: pd.DataFrame,
) -> tuple[float, list[dict[str, Any]]]:
    original = _model_output(model, task, inputs)
    rows = []
    for column in inputs.columns:
        perturbed = inputs.copy()
        perturbed.loc[:, column] = reference.iloc[0][column]
        changed_output = _model_output(model, task, perturbed)
        rows.append(
            {
                "feature": column,
                "current_value": inputs.iloc[0][column],
                "reference_value": reference.iloc[0][column],
                "output_when_replaced": changed_output,
                "output_delta": original - changed_output,
            }
        )
    rows.sort(key=lambda row: abs(row["output_delta"]), reverse=True)
    return original, rows


def explain_models(config_path: Path, input_path: Path) -> tuple[Path, Path]:
    config = load_config(config_path)
    classifier = _load_artifact(config, "Classification")
    regressor = _load_artifact(config, "Regression")
    train_path = (
        PROJECT_ROOT
        / config["feature_engineering"]["train_output_path"]
    )
    train = _read_feature_file(train_path, config)
    purchase = _read_single_purchase(input_path, config)
    output_dir = _configured_path(
        config, "explanations_dir", "outputs/explanations"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    global_rows = []
    local_explanations: dict[str, Any] = {
        "method": LOCAL_EXPLANATION_METHOD,
        "ID": purchase.iloc[0].get(config["data"]["id_column"]),
        "models": {},
    }
    for task, artifact in (
        ("Classification", classifier),
        ("Regression", regressor),
    ):
        inputs = _model_inputs(train, artifact)
        if task == "Classification":
            target = _target_values(
                train, config["data"]["classification_target"]
            )
            valid = target.notna()
            y = target.loc[valid].astype(int)
        else:
            labels = _target_values(
                train, config["data"]["classification_target"]
            )
            target = _target_values(train, config["data"]["regression_target"])
            valid = labels.eq(1) & target.notna()
            y = target.loc[valid]
        inputs = inputs.loc[valid]
        importance = permutation_importance(
            artifact["pipeline"],
            inputs,
            y,
            scoring="roc_auc" if task == "Classification" else "neg_mean_absolute_error",
            n_repeats=5,
            random_state=int(config["seed"]),
            n_jobs=1,
        )
        metric = "roc_auc" if task == "Classification" else "negative_mae"
        global_rows.extend(
            {
                "task": task,
                "feature": feature,
                "importance_mean": float(mean),
                "importance_std": float(std),
                "importance_metric": metric,
            }
            for feature, mean, std in zip(
                inputs.columns,
                importance.importances_mean,
                importance.importances_std,
            )
        )

        local_inputs = _model_inputs(purchase, artifact)
        reference = _reference_row(inputs)
        output, contributions = local_perturbation_explanation(
            artifact["pipeline"],
            task,
            local_inputs,
            reference,
        )
        local_explanations["models"][task] = {
            "prediction": output,
            "top_features": contributions[:20],
            "all_features": contributions,
        }

    global_path = output_dir / "global_permutation_importance.csv"
    local_path = output_dir / "local_explanations.json"
    pd.DataFrame(global_rows).to_csv(global_path, index=False)
    local_path.write_text(
        json.dumps(local_explanations, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )
    print(f"Global feature importance: {global_path}")
    print(f"Individual explanations: {local_path}")
    return global_path, local_path
