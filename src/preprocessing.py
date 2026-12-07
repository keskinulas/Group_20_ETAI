import logging

import pandas as pd


logger = logging.getLogger(__name__)


def prepare_clientes(
    clientes: pd.DataFrame,
    ref_columns: list[str],
    customer_id_column: str = "customer_id",
) -> pd.DataFrame:
    """Deduplicate customers and avoid overlapping column-name collisions."""
    prepared = clientes.copy()
    if int(prepared[customer_id_column].duplicated().sum()) > 0:
        prepared = prepared.drop_duplicates(
            subset=[customer_id_column],
            keep="first",
        )

    overlap = [
        column
        for column in prepared.columns
        if column in ref_columns and column != customer_id_column
    ]
    if overlap:
        prepared = prepared.rename(
            columns={column: f"{column}_cli" for column in overlap}
        )
    return prepared


def merge_with_clientes(
    frame: pd.DataFrame,
    clientes: pd.DataFrame,
    customer_id_column: str = "customer_id",
) -> pd.DataFrame:
    """Left-join one split to deduplicated customer data."""
    prepared = prepare_clientes(
        clientes,
        ref_columns=list(frame.columns),
        customer_id_column=customer_id_column,
    )
    if customer_id_column not in frame or customer_id_column not in prepared:
        raise ValueError(
            f"Merge requires '{customer_id_column}' in both datasets"
        )
    return frame.merge(
        prepared,
        on=customer_id_column,
        how="left",
        validate="many_to_one",
    )


def clean_dataset(frame: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Apply row-local cleaning rules to either input split."""
    cleaned = frame.copy()

    # Deterministic historical-value repairs specified in the cleaning protocol.
    if "prior_mean_purchase_value" in cleaned:
        cleaned.loc[
            cleaned["prior_mean_purchase_value"] < 0,
            "prior_mean_purchase_value",
        ] = cleaned.loc[
            cleaned["prior_mean_purchase_value"] < 0,
            "prior_mean_purchase_value",
        ].abs()

    for column in ("prior_mean_purchase_value", "spend_365d"):
        if column in cleaned:
            cleaned.loc[cleaned[column] >= 1e8, column] = pd.NA

    if {
        "prior_mean_purchase_value",
        "prior_total_spend",
        "prior_purchase_count",
    }.issubset(cleaned.columns):
        valid_count = cleaned["prior_purchase_count"] > 0
        expected_mean = (
            cleaned["prior_total_spend"].where(valid_count)
            / cleaned["prior_purchase_count"].where(valid_count)
        )

        mean_gt_max = pd.Series(False, index=cleaned.index)
        if "prior_max_purchase_value" in cleaned:
            mean_gt_max = (
                cleaned["prior_mean_purchase_value"].notna()
                & cleaned["prior_max_purchase_value"].notna()
                & (
                    cleaned["prior_mean_purchase_value"]
                    > cleaned["prior_max_purchase_value"] + 0.01
                )
                & valid_count
            )
        mean_differs = (
            cleaned["prior_mean_purchase_value"].notna()
            & expected_mean.notna()
            & ((cleaned["prior_mean_purchase_value"] - expected_mean).abs() > 0.05)
            & valid_count
        )
        cleaned.loc[mean_gt_max | mean_differs, "prior_mean_purchase_value"] = (
            expected_mean.loc[mean_gt_max | mean_differs]
        )

    if "prior_max_purchase_value" in cleaned:
        invalid_max = pd.Series(False, index=cleaned.index)
        if "prior_total_spend" in cleaned:
            invalid_max = (
                cleaned["prior_max_purchase_value"].notna()
                & cleaned["prior_total_spend"].notna()
                & (
                    cleaned["prior_max_purchase_value"]
                    > cleaned["prior_total_spend"] + 1
                )
            )
        if "prior_mean_purchase_value" in cleaned:
            invalid_max |= (
                cleaned["prior_max_purchase_value"].notna()
                & cleaned["prior_mean_purchase_value"].notna()
                & (
                    cleaned["prior_max_purchase_value"]
                    < cleaned["prior_mean_purchase_value"] - 0.01
                )
            )
        cleaned.loc[invalid_max, "prior_max_purchase_value"] = pd.NA

    if "spend_365d" in cleaned:
        invalid_spend_365d = cleaned["spend_365d"] < 0
        if "prior_total_spend" in cleaned:
            invalid_spend_365d |= (
                cleaned["spend_365d"].notna()
                & cleaned["prior_total_spend"].notna()
                & (cleaned["spend_365d"] > cleaned["prior_total_spend"] + 1)
            )
        if "spend_180d" in cleaned:
            invalid_spend_365d |= (
                cleaned["spend_365d"].notna()
                & cleaned["spend_180d"].notna()
                & (cleaned["spend_365d"] < cleaned["spend_180d"] - 1)
            )
        cleaned.loc[invalid_spend_365d, "spend_365d"] = pd.NA

    tokens = {str(token).strip().casefold() for token in config["placeholder_tokens"]}
    bounds_by_column = config["validity_rules"]

    for column in dict.fromkeys([*config["numeric_text_columns"], *bounds_by_column]):
        if column not in cleaned:
            continue
        values = cleaned[column]
        placeholders = values.astype("string").str.strip().str.casefold().isin(tokens)
        numeric = pd.to_numeric(values.mask(placeholders), errors="coerce")
        bounds = bounds_by_column.get(column, {})
        if "min" in bounds:
            numeric = numeric.mask(numeric < bounds["min"])
        if "max" in bounds:
            numeric = numeric.mask(numeric > bounds["max"])
        cleaned[column] = numeric

    for column in (
        "days_since_previous_purchase",
        "prior_mean_gap_days",
        "prior_std_gap_days",
    ):
        if column in cleaned:
            cleaned.loc[cleaned[column] < 0, column] = pd.NA

    categories = config["canonical_categories"]
    for column in dict.fromkeys([*config["categorical_columns"], *categories]):
        if column not in cleaned:
            continue
        values = cleaned[column].astype("string").str.strip()
        keys = values.str.casefold()
        mapping = {
            str(key).strip().casefold(): value
            for key, value in categories.get(column, {}).items()
        }
        cleaned[column] = keys.map(mapping).fillna(values).mask(keys.isin(tokens))

    return cleaned.drop(columns=config["redundant_columns"], errors="ignore")


def preprocess_customer_dataset(frame: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Reconstruct geographic values and retain their codes for downstream models."""
    relationships = [tuple(pair) for pair in config["customer_location_relationships"]]
    columns_to_keep = config["customer_columns_to_keep"]
    geographic_columns = config["customer_geographic_columns"]
    required_columns = set(columns_to_keep)
    required_columns.update(geographic_columns)
    for source, target in relationships:
        required_columns.update((source, target))

    missing_columns = required_columns - set(frame.columns)
    if missing_columns:
        raise ValueError(
            f"Customer dataset is missing required columns: {sorted(missing_columns)}"
        )

    original = frame.copy()
    reconstructed = original.copy()
    lookups = {}

    for source, target in relationships:
        known = original[[source, target]].dropna()
        lookups[(source, target)] = (
            known.groupby(source, dropna=True)[target]
            .agg(set)
            .to_dict()
        )

    for target in dict.fromkeys(target for _, target in relationships):
        for index in original.index[original[target].isna()]:
            candidates = set()
            ambiguous = False

            for source, related_target in relationships:
                if related_target != target:
                    continue

                source_value = original.at[index, source]
                if pd.isna(source_value):
                    continue

                possible = lookups[(source, target)].get(source_value, set())
                if len(possible) > 1:
                    ambiguous = True
                elif len(possible) == 1:
                    candidates.update(possible)

            if not ambiguous and len(candidates) == 1:
                reconstructed.at[index, target] = next(iter(candidates))

    recovered = original.isna().sum() - reconstructed.isna().sum()
    duplicate_rows = int(reconstructed.duplicated().sum())
    duplicate_customer_ids = int(
        reconstructed[config["customer_id_column"]].duplicated().sum()
    )
    recovered_columns = recovered[recovered > 0].to_dict()
    logger.info(
        "Customer geography: recovered %s missing values; duplicate rows: %s; "
        "duplicate customer IDs: %s",
        recovered_columns,
        duplicate_rows,
        duplicate_customer_ids,
    )

    cleaned = reconstructed.loc[:, columns_to_keep].copy()
    cleaned.loc[:, geographic_columns] = cleaned[geographic_columns].fillna(
        config["customer_missing_category"]
    )
    for column in geographic_columns:
        values = cleaned[column].astype("string")
        codes = values.str.extract(r"^\s*.*\b([A-Za-z]+\d+)\s*:")[0]
        cleaned[column] = codes.fillna(values)
    return cleaned
