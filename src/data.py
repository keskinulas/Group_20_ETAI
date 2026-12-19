import json
import logging
from pathlib import Path
import pandas as pd
import yaml

from .features import engineer_features

from .preprocessing import (
    clean_dataset,
    merge_with_clientes,
    preprocess_customer_dataset,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
logger = logging.getLogger(__name__)


def clean_csv_files(config_path: Path) -> dict[Path, int]:
    config = load_config(config_path)

    data = config["data"]
    cleaning = config["cleaning"]
    id_column = data["id_column"]
    protected = {
        id_column,
        data["customer_id_column"],
        data["classification_target"],
        data["regression_target"],
    }
    configured_columns = set(cleaning["numeric_text_columns"])
    configured_columns.update(cleaning["categorical_columns"])
    configured_columns.update(cleaning["canonical_categories"])
    configured_columns.update(cleaning["validity_rules"])
    configured_columns.update(
        cleaning.get("diagnostics", {}).get("numeric_ranges", {})
    )
    for rule in cleaning.get("diagnostics", {}).get("cross_column_rules", []):
        configured_columns.update(
            value
            for key, value in rule.items()
            if key.endswith("_column") and isinstance(value, str)
        )
    configured_columns.update(cleaning["redundant_columns"])
    if protected & configured_columns:
        raise ValueError(f"Cleaning rules target protected columns: {sorted(protected & configured_columns)}")

    train_path = PROJECT_ROOT / data["train_path"]
    test_path = PROJECT_ROOT / data["batch_path"]
    train_output = PROJECT_ROOT / cleaning["train_output_path"]
    test_output = PROJECT_ROOT / cleaning["test_output_path"]
    customers_path = (
        PROJECT_ROOT / data["customers_path"]
        if data.get("customers_path")
        else None
    )
    customers_output = (
        PROJECT_ROOT / cleaning["customers_output_path"]
        if customers_path is not None
        else None
    )
    outputs = {train_output.resolve(), test_output.resolve()}
    if customers_output is not None:
        outputs.add(customers_output.resolve())
    expected_output_count = 3 if customers_output is not None else 2
    raw_directory = (PROJECT_ROOT / "data/raw").resolve()
    if len(outputs) != expected_output_count or any(
        path.is_relative_to(raw_directory) for path in outputs
    ):
        raise ValueError("Cleaning requires distinct output paths outside data/raw.")
    input_paths = {train_path.resolve(), test_path.resolve()}
    if customers_path is not None:
        input_paths.add(customers_path.resolve())
    if outputs & input_paths:
        raise ValueError("Cleaning output paths overlap with input paths.")

    train = read_purchase_csv(train_path, config)
    test = read_purchase_csv(test_path, config)
    if cleaning["drop_exact_train_duplicates"]:
        train = train.drop_duplicates()

    required_purchase_fields = cleaning.get("train_drop_if_all_missing", [])
    if required_purchase_fields:
        train = train.dropna(subset=required_purchase_fields, how="all")

    cleaned_clients = load_customers(config)

    train_audit = {}
    test_audit = {}

    cleaned_files = {
        train_output: prepare_purchases(train, config, cleaned_clients, audit=train_audit),
        test_output: prepare_purchases(test, config, cleaned_clients, audit=test_audit),
    }
    if cleaned_clients is not None:
        cleaned_files[customers_output] = cleaned_clients

    for path, frame in cleaned_files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path, index=False)

    audit_report = {
        "train": train_audit,
        "test": test_audit,
    }
    audit_path = PROJECT_ROOT / cleaning.get(
        "audit_report_path",
        "reports/cleaning_audit.json",
    )
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(
        json.dumps(audit_report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    return {path: len(frame) for path, frame in cleaned_files.items()}


def load_config(config_path: Path) -> dict:
    """Load the unchanged project YAML format."""
    config = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"Configuration must be a YAML mapping: {config_path}")
    return config


def engineer_feature_csvs(config_path: Path) -> dict[Path, int]:
    config = load_config(config_path)

    data = config["data"]
    cleaning = config["cleaning"]
    feature_config = config.get("feature_engineering", {})
    train_input = PROJECT_ROOT / cleaning["train_output_path"]
    test_input = PROJECT_ROOT / cleaning["test_output_path"]
    train_output = (
        PROJECT_ROOT
        / feature_config.get("train_output_path", "data/processed/train_featured.csv")
    )
    test_output = (
        PROJECT_ROOT
        / feature_config.get("test_output_path", "data/processed/test_featured.csv")
    )

    train = read_purchase_csv(train_input, config)
    test = read_purchase_csv(test_input, config)

    output_frames = {
        train_output: engineer_features(train),
        test_output: engineer_features(test),
    }
    for path, frame in output_frames.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path, index=False)

    return {path: len(frame) for path, frame in output_frames.items()}


def read_purchase_csv(path, config):
    """Keep the existing string-ID and empty-token policy, including CSV round trips."""
    fields = config["data"]
    return pd.read_csv(path, dtype={fields["id_column"]: "string", fields["customer_id_column"]: "string"},
                       keep_default_na=False, na_values=[""])


def load_customers(config):
    """The customer file remains optional unless use_customers requires it."""
    data, cleaning = config["data"], config["cleaning"]
    path = PROJECT_ROOT / data["customers_path"] if data.get("customers_path") else None
    if path is not None and path.exists():
        column = data["customer_id_column"]
        customers = pd.read_csv(path, dtype={column: "string"})
        return preprocess_customer_dataset(customers, {**cleaning, "customer_id_column": column})
    if path is not None and data.get("use_customers", False):
        raise FileNotFoundError(f"Customer dataset is required but was not found: {path}")
    if path is not None:
        logger.info("Customer dataset not found; skipping optional input: %s", path)
    return None


def prepare_purchases(frame, config, customers, *, audit=None, join_before_cleaning=True):
    """Share cleaning/joining while preserving the original batch and single-row order."""
    cleaning = config["cleaning"]
    def join(rows):
        if customers is None:
            return rows
        return merge_with_clientes(rows, customers, customer_id_column=config["data"]["customer_id_column"],
                                   duplicate_policy=cleaning.get("customer_duplicate_policy", "error"),
                                   drop_exact_duplicate_rows=cleaning.get("drop_exact_duplicate_customer_rows", True))
    if join_before_cleaning:
        return clean_dataset(join(frame), cleaning, audit=audit)
    return join(clean_dataset(frame, cleaning, audit=audit))
