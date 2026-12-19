import logging

import pandas as pd


logger = logging.getLogger(__name__)


def apply_numeric_rules(
    frame: pd.DataFrame,
    rules: dict,
) -> tuple[pd.DataFrame, dict]:
    """Apply configured numeric rules and return an audit summary."""
    cleaned = frame.copy()
    audit = {}

    for column, rule in rules.items():
        if column not in cleaned.columns:
            continue

        values = pd.to_numeric(cleaned[column], errors="coerce")
        invalid = pd.Series(False, index=cleaned.index)

        if "min" in rule:
            invalid |= values < rule["min"]

        if "max" in rule:
            if rule.get("max_exclusive", False):
                invalid |= values >= rule["max"]
            else:
                invalid |= values > rule["max"]

        action = rule.get("action", "set_missing")
        changed = int(invalid.sum())

        cleaned[column] = values

        if action == "set_missing":
            cleaned.loc[invalid, column] = pd.NA
        elif action == "clip":
            if "min" in rule:
                cleaned[column] = cleaned[column].clip(lower=rule["min"])
            if "max" in rule:
                cleaned[column] = cleaned[column].clip(upper=rule["max"])
        elif action == "flag":
            cleaned[f"{column}_is_suspicious"] = invalid.astype("int8")
        else:
            raise ValueError(f"Unknown action for {column}: {action}")

        audit[column] = {
            "invalid_rows": changed,
            "action": action,
            "reason": rule.get("reason", ""),
        }

    return cleaned, audit


def apply_cross_column_rules(
    frame: pd.DataFrame,
    rules: list[dict],
) -> tuple[pd.DataFrame, dict]:
    """Apply configured consistency checks between columns."""
    cleaned = frame.copy()
    audit = {}

    for rule in rules:
        column = rule["column"]
        name = rule["name"]
        if column not in cleaned.columns:
            continue

        values = pd.to_numeric(cleaned[column], errors="coerce")
        comparison = rule["comparison"]
        tolerance = float(rule.get("tolerance", 0))
        action = rule.get("action", "set_missing")
        replacement = None

        if comparison in {"greater_than", "less_than"}:
            other_column = rule["other_column"]
            if other_column not in cleaned.columns:
                continue
            other = pd.to_numeric(cleaned[other_column], errors="coerce")
            comparable = values.notna() & other.notna()
            if comparison == "greater_than":
                if action == "replace_with_ratio":
                    numerator = pd.to_numeric(
                        cleaned[rule["numerator_column"]], errors="coerce"
                    )
                    denominator = pd.to_numeric(
                        cleaned[rule["denominator_column"]], errors="coerce"
                    )
                    replacement = numerator / denominator.where(denominator > 0)
                    comparable &= replacement.notna()
                invalid = comparable & (values > other + tolerance)
            else:
                invalid = comparable & (values < other - tolerance)
        elif comparison == "differs_from_ratio":
            numerator_column = rule["numerator_column"]
            denominator_column = rule["denominator_column"]
            if numerator_column not in cleaned or denominator_column not in cleaned:
                continue
            numerator = pd.to_numeric(cleaned[numerator_column], errors="coerce")
            denominator = pd.to_numeric(cleaned[denominator_column], errors="coerce")
            replacement = numerator / denominator.where(denominator > 0)
            comparable = values.notna() & replacement.notna()
            invalid = comparable & ((values - replacement).abs() > tolerance)
        else:
            raise ValueError(f"Unknown cross-column comparison: {comparison}")

        changed = int(invalid.sum())
        if action == "set_missing":
            cleaned.loc[invalid, column] = pd.NA
        elif action == "replace_with_ratio":
            if comparison not in {"greater_than", "differs_from_ratio"}:
                raise ValueError(
                    f"replace_with_ratio is incompatible with rule {name}"
                )
            cleaned.loc[invalid, column] = replacement.loc[invalid]
        else:
            raise ValueError(f"Unsupported action for cross-column rule {name}: {action}")

        audit[name] = {
            "invalid_rows": changed,
            "action": action,
            "reason": rule.get("reason", ""),
        }

    return cleaned, audit


def prepare_clientes(
    clientes: pd.DataFrame,
    ref_columns: list[str],
    customer_id_column: str = "customer_id",
    duplicate_policy: str = "error",
    drop_exact_duplicate_rows: bool = True,
) -> pd.DataFrame:
    """Remove exact duplicate rows and reject conflicting customer records."""
    if customer_id_column not in clientes.columns:
        raise ValueError(f"Customer data is missing '{customer_id_column}'.")

    prepared = clientes.copy()
    if drop_exact_duplicate_rows:
        prepared = prepared.drop_duplicates()
    duplicate_ids = prepared[customer_id_column].duplicated(keep=False)
    if duplicate_ids.any() and duplicate_policy == "error":
        conflicting_ids = (
            prepared.loc[duplicate_ids, customer_id_column]
            .drop_duplicates()
            .astype(str)
            .tolist()
        )
        raise ValueError(
            "Conflicting customer records found for customer_id values: "
            f"{conflicting_ids[:20]}"
        )
    if duplicate_ids.any() and duplicate_policy == "keep_first":
        logger.warning(
            "Keeping the first of %s duplicate customer_id records by configuration.",
            int(duplicate_ids.sum()),
        )
        prepared = prepared.drop_duplicates(
            subset=[customer_id_column], keep="first"
        )
    if duplicate_policy not in {"error", "keep_first"}:
        raise ValueError(f"Unknown customer duplicate policy: {duplicate_policy}")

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
    duplicate_policy: str = "error",
    drop_exact_duplicate_rows: bool = True,
) -> pd.DataFrame:
    """Left-join one split to deduplicated customer data."""
    prepared = prepare_clientes(
        clientes,
        ref_columns=list(frame.columns),
        customer_id_column=customer_id_column,
        duplicate_policy=duplicate_policy,
        drop_exact_duplicate_rows=drop_exact_duplicate_rows,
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


def clean_dataset(
    frame: pd.DataFrame,
    config: dict,
    audit: dict | None = None,
) -> pd.DataFrame:
    """Apply configured cleaning rules to a copy of the input dataset."""
    cleaned = frame.copy()

    tokens = {
        str(token).strip().casefold()
        for token in config.get("placeholder_tokens", [])
    }

    # Convert configured numeric columns before applying numeric rules.
    numeric_rules = dict(config.get("validity_rules", {}))
    diagnostic_rules = (
        config.get("diagnostics", {}).get("numeric_ranges", {})
    )

    # Keep both configuration sections working. Diagnostic rules take
    # priority when the same column is configured in both places.
    for column, rule in diagnostic_rules.items():
        numeric_rules[column] = {
            **numeric_rules.get(column, {}),
            **rule,
        }

    # Preserve the nonnegative defaults when callers supply a partial config.
    for column in ("days_since_previous_purchase", "prior_mean_gap_days",
                   "prior_std_gap_days", "spend_365d"):
        numeric_rules.setdefault(column, {"min": 0, "action": "set_missing"})

    numeric_columns = list(
        dict.fromkeys([
            *config.get("numeric_text_columns", []),
            *numeric_rules.keys(),
            "prior_total_spend",
            "prior_purchase_count",
            "spend_180d",
        ])
    )

    for column in numeric_columns:
        if column not in cleaned.columns:
            continue

        values = cleaned[column]
        placeholders = (
            values.astype("string")
            .str.strip()
            .str.casefold()
            .isin(tokens)
        )
        cleaned[column] = pd.to_numeric(
            values.mask(placeholders),
            errors="coerce",
        )

    # Apply configured numeric limits and collect an audit summary.
    cleaned, numeric_audit = apply_numeric_rules(cleaned, numeric_rules)

    if audit is not None:
        audit.update(numeric_audit)

    for column, details in numeric_audit.items():
        logger.info(
            "Cleaning rule: column=%s rows=%s action=%s reason=%s",
            column,
            details["invalid_rows"],
            details["action"],
            details["reason"],
        )

    # Correct known sign inversions in the historical average.
    if "prior_mean_purchase_value" in cleaned.columns:
        negative_mean = cleaned["prior_mean_purchase_value"] < 0
        cleaned.loc[
            negative_mean,
            "prior_mean_purchase_value",
        ] = cleaned.loc[
            negative_mean,
            "prior_mean_purchase_value",
        ].abs()

    # Retain this existing sentinel rule unless it is also moved to YAML.
    if "prior_mean_purchase_value" in cleaned.columns:
        too_large_mean = cleaned["prior_mean_purchase_value"] >= 1e8
        cleaned.loc[too_large_mean, "prior_mean_purchase_value"] = pd.NA

    cross_rules = config.get("diagnostics", {}).get("cross_column_rules", [])
    cleaned, cross_audit = apply_cross_column_rules(cleaned, cross_rules)
    if audit is not None:
        audit.update(cross_audit)
    for name, details in cross_audit.items():
        logger.info(
            "Cleaning rule: rule=%s rows=%s action=%s reason=%s",
            name,
            details["invalid_rows"],
            details["action"],
            details["reason"],
        )

    # Normalize categorical values and apply configured category mappings.
    categories = config.get("canonical_categories", {})

    categorical_columns = list(
        dict.fromkeys([
            *config.get("categorical_columns", []),
            *categories.keys(),
        ])
    )

    for column in categorical_columns:
        if column not in cleaned.columns:
            continue

        values = cleaned[column].astype("string").str.strip()
        keys = values.str.casefold()
        mapping = {
            str(key).strip().casefold(): value
            for key, value in categories.get(column, {}).items()
        }

        cleaned[column] = (
            keys.map(mapping)
            .fillna(values)
            .mask(keys.isin(tokens))
        )

    return cleaned.drop(
        columns=config.get("redundant_columns", []),
        errors="ignore",
    )


def preprocess_customer_dataset(frame: pd.DataFrame, config: dict, audit: dict | None = None) -> pd.DataFrame:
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
    if audit is not None:
        audit.update(recovered=recovered_columns, duplicate_rows=duplicate_rows,
                     duplicate_customer_ids=duplicate_customer_ids)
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
