import numpy as np
import pandas as pd


EXCLUDED_FEATURE_COLUMNS = [
    "ID",
    "customer_id",
    "purchase_date",
    "random_noise",
    "repeat_purchase_90d",
    "spend_next_90d",
]

def _ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """Calculate the true ratio, avoiding division by zero."""
    return numerator / denominator.clip(lower=1)


def _cyclical_pair(
    values: pd.Series,
    period: float,
    index: pd.Index,
) -> tuple[pd.Series, pd.Series]:
    """Encode periodic values as sin/cos while preserving missing values."""
    numeric = pd.to_numeric(values, errors="coerce").astype("Float64")
    angles = 2.0 * np.pi * numeric / period
    sin_vals = pd.Series(np.sin(angles.to_numpy(dtype=float)), index=index)
    cos_vals = pd.Series(np.cos(angles.to_numpy(dtype=float)), index=index)
    missing = numeric.isna().to_numpy()
    sin_vals = sin_vals.mask(missing, np.nan)
    cos_vals = cos_vals.mask(missing, np.nan)
    return sin_vals, cos_vals


def engineer_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Add the 90d/365d and current-order features specified for both splits."""
    featured = frame.copy()

    def series(column: str) -> pd.Series:
        if column not in featured.columns:
            return pd.Series(pd.NA, index=featured.index, dtype="Float64")
        return pd.to_numeric(featured[column], errors="coerce")

    spend_90d = series("spend_90d")
    spend_30d = series("spend_30d")
    spend_365d = series("spend_365d")
    spend_180d = series("spend_180d")
    purchase_count_30d = series("purchase_count_30d")
    purchase_count_90d = series("purchase_count_90d")
    purchase_count_180d = series("purchase_count_180d")
    purchase_count_365d = series("purchase_count_365d")
    prior_total_spend = series("prior_total_spend")
    prior_purchase_count = series("prior_purchase_count")
    days_since_previous_purchase = series("days_since_previous_purchase")
    prior_mean_gap_days = series("prior_mean_gap_days")
    prior_std_gap_days = series("prior_std_gap_days")
    customer_tenure_days = series("customer_tenure_days")
    prior_mean_purchase_value = series("prior_mean_purchase_value")
    prior_max_purchase_value = series("prior_max_purchase_value")
    prior_min_purchase_value = series("prior_min_purchase_value")
    prior_std_purchase_value = series("prior_std_purchase_value")
    total_liquido = series("Total Liquido")
    total_a_pagar = series("Total a Pagar")
    total_bruto = series("Total Bruto")
    total_imp = series("Total Imp_")
    total_portes = series("Total Portes")
    total_desc_global = series("Total Desc_ Global")
    total_desc_linha = series("Total Desc_ Linha")
    custo = series("Custo")
    valid_custo = custo.where(custo > 0)
    n_detalhes = series("N_ Detalhes")
    invoice_count_current_purchase = series("invoice_count_current_purchase")

    featured["spend_90d_share_of_365d"] = _ratio(spend_90d, spend_365d)
    featured["purchase_count_90d_share_of_365d"] = _ratio(
        purchase_count_90d, purchase_count_365d
    )
    featured["spend_365d_share_of_lifetime"] = _ratio(
        spend_365d, prior_total_spend
    )
    featured["purchase_count_365d_share_of_lifetime"] = _ratio(
        purchase_count_365d, prior_purchase_count
    )
    featured["avg_ticket_90d"] = _ratio(spend_90d, purchase_count_90d)
    featured["avg_ticket_365d"] = _ratio(spend_365d, purchase_count_365d)

    # Difference between cumulative historical windows, available at purchase time.
    featured["spend_30_to_90d"] = spend_90d - spend_30d
    featured["spend_90_to_180d"] = spend_180d - spend_90d
    featured["spend_180_to_365d"] = spend_365d - spend_180d
    featured["purchase_count_30_to_90d"] = (
        purchase_count_90d - purchase_count_30d
    )
    featured["purchase_count_90_to_180d"] = (
        purchase_count_180d - purchase_count_90d
    )
    featured["purchase_count_180_to_365d"] = (
        purchase_count_365d - purchase_count_180d
    )

    featured["has_gap_history"] = prior_mean_gap_days.notna().astype("int8")
    featured["relative_recency_ratio"] = _ratio(
        days_since_previous_purchase, prior_mean_gap_days
    )
    featured["reorder_cadence_volatility"] = _ratio(
        prior_std_gap_days, prior_mean_gap_days
    )
    featured["purchase_count_per_tenure_day"] = _ratio(
        prior_purchase_count, customer_tenure_days
    )
    featured["spend_per_tenure_day"] = _ratio(prior_total_spend, customer_tenure_days)

    featured["liquido_vs_historical_mean"] = _ratio(
        total_liquido, prior_mean_purchase_value
    )
    featured["payable_vs_historical_mean"] = _ratio(
        total_a_pagar, prior_mean_purchase_value
    )
    featured["liquido_vs_historical_max"] = _ratio(
        total_liquido, prior_max_purchase_value
    )
    featured["historical_ticket_range"] = (
        prior_max_purchase_value - prior_min_purchase_value
    )
    featured["historical_ticket_dispersion"] = _ratio(
        prior_std_purchase_value, prior_mean_purchase_value
    )

    featured["discount_incidence"] = _ratio(
        total_desc_global + total_desc_linha, total_bruto
    )
    featured["tax_shipping_incidence"] = _ratio(
        total_imp + total_portes, total_liquido
    )
    featured["order_margin"] = _ratio(
        total_liquido - valid_custo, total_liquido
    )
    featured["avg_value_per_line"] = _ratio(total_liquido, n_detalhes)
    featured["line_items_per_invoice"] = _ratio(
        n_detalhes, invoice_count_current_purchase
    )

    if "purchase_date" in featured.columns:
        purchase_date = pd.to_datetime(featured["purchase_date"], errors="coerce")
        month_sin, month_cos = _cyclical_pair(
            purchase_date.dt.month, 12.0, featured.index
        )
        dow_sin, dow_cos = _cyclical_pair(
            purchase_date.dt.day_of_week, 7.0, featured.index
        )
        featured["month_sin"] = month_sin
        featured["month_cos"] = month_cos
        featured["dow_sin"] = dow_sin
        featured["dow_cos"] = dow_cos
    else:
        featured["month_sin"] = np.nan
        featured["month_cos"] = np.nan
        featured["dow_sin"] = np.nan
        featured["dow_cos"] = np.nan

    return featured


def build_feature_matrix(frame: pd.DataFrame) -> pd.DataFrame:
    """Return the engineered matrix without IDs, dates, noise, or targets."""
    featured = engineer_features(frame)
    return featured.drop(
        columns=[column for column in EXCLUDED_FEATURE_COLUMNS if column in featured],
        errors="ignore",
    )


def core_ratio_features(purchases):
    """The row-wise ratios and pace indicators investigated in baseline_models.ipynb."""
    prior_count = purchases["prior_purchase_count"]
    prior_spend = purchases["prior_total_spend"]
    net_total = purchases["Total Liquido"]
    mean_gap = purchases["prior_mean_gap_days"]
    std_gap = purchases["prior_std_gap_days"]
    groups = {
        "Frequency trend": {
            "purchase_count_90d_to_365d": purchases["purchase_count_90d"] / purchases["purchase_count_365d"].clip(lower=1),
            "purchase_count_365d_to_prior": purchases["purchase_count_365d"] / prior_count.clip(lower=1),
        },
        "Spending trend": {
            "spend_90d_to_180d": purchases["spend_90d"] / purchases["spend_180d"].clip(lower=1),
            "spend_180d_to_prior": purchases["spend_180d"] / prior_spend.clip(lower=1),
        },
        "Order value and basket": {
            "prior_spend_per_purchase": prior_spend / prior_count.clip(lower=1),
            "current_total_per_detail": purchases["Total a Pagar"] / purchases["N_ Detalhes"].clip(lower=1),
        },
        "Discounts and tax or fees": {
            "net_to_gross_total": net_total / purchases["Total Bruto"].clip(lower=1),
            "payable_to_net_total": purchases["Total a Pagar"] / net_total.clip(lower=1),
        },
        "Pace and regularity": {
            "relative_gap_variability": std_gap.where(std_gap.ge(0)) / mean_gap.where(mean_gap.ge(0)).clip(lower=1),
            "prior_spend_per_tenure_day": prior_spend / purchases["customer_tenure_days"].clip(lower=1),
            "has_gap_history": mean_gap.notna().astype("int8"),
        },
    }
    return {name: pd.DataFrame(values, index=purchases.index) for name, values in groups.items()}


def make_feature_sets(purchases, config):
    """Build the three notebook feature views without learning from other rows."""
    baseline = purchases[config["modeling"]["baseline_features"]].copy()
    column = "days_since_previous_purchase"
    baseline[column] = baseline[column].where(baseline[column].ge(0))
    groups = core_ratio_features(purchases)
    return {
        "Baseline": baseline,
        "All ratios": pd.concat([baseline, *groups.values()], axis=1),
        "Pace and regularity": pd.concat([baseline, groups["Pace and regularity"]], axis=1),
    }


def build_selected_features(purchases, task, config):
    """Prepare selected inputs without constructing an unused estimator."""
    view = config["modeling"]["selected"][task]["features"]
    inputs = build_feature_matrix(purchases) if view == "All engineered" else make_feature_sets(purchases, config)[view]
    data = config["data"]
    forbidden = {data[key] for key in ("id_column", "customer_id_column", "date_column",
                                       "classification_target", "regression_target")}
    if forbidden.intersection(inputs.columns):
        if view != "All engineered":
            raise ValueError("IDs, dates and targets cannot be configured as model predictors.")
        inputs = inputs.drop(columns=list(forbidden), errors="ignore")
    return inputs
