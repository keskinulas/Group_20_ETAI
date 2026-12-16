"""Purchase features and model candidates shared by the modeling notebook."""

import pandas as pd
from sklearn.ensemble import (
    ExtraTreesClassifier, ExtraTreesRegressor,
    GradientBoostingClassifier, GradientBoostingRegressor,
    HistGradientBoostingClassifier, HistGradientBoostingRegressor,
    RandomForestClassifier, RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PowerTransformer

from .evaluation import _make_pipeline
from .features import engineer_features, EXCLUDED_FEATURE_COLUMNS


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


def make_models(task, config):
    """Build the notebook's five classifiers or four regressors from configuration."""
    settings = config["modeling"]
    classes = {
        "Classification": {
            "Random Forest": RandomForestClassifier,
            "Logistic Regression": LogisticRegression,
            "Extra Trees": ExtraTreesClassifier,
            "Gradient Boosting": GradientBoostingClassifier,
            "Histogram Gradient Boosting": HistGradientBoostingClassifier,
        },
        "Regression": {
            "Random Forest": RandomForestRegressor,
            "Extra Trees": ExtraTreesRegressor,
            "Gradient Boosting": GradientBoostingRegressor,
            "Histogram Gradient Boosting": HistGradientBoostingRegressor,
        },
    }
    models = {}
    for name in settings["candidates"][task]:
        params = dict(settings["parameters"].get(name, {}))
        estimator = classes[task][name](random_state=config["seed"], **params)
        steps = []
        if name != "Histogram Gradient Boosting":
            steps.append(("imputer", SimpleImputer(strategy="median", add_indicator=True)))
        if name == "Logistic Regression":
            steps.append(("scaler", PowerTransformer(method="yeo-johnson")))
        models[name] = Pipeline([*steps, ("model", estimator)])
    return models


def build_selected_model(purchases, task, config):
    """Return the configured feature matrix and unfitted selected pipeline."""
    choice = config["modeling"]["selected"][task]
    if choice["features"] == "All engineered":
        if task != "Classification" or choice["model"] != "Logistic Regression":
            raise ValueError("The engineered selection is configured for Logistic Regression.")
        inputs = engineer_features(purchases).drop(columns=EXCLUDED_FEATURE_COLUMNS, errors="ignore")
        numeric = inputs.select_dtypes(include="number").columns.tolist()
        categorical = [column for column in inputs if column not in numeric]
        model = _make_pipeline(
            numeric,
            categorical,
            choice["one_hot_min_frequency"],
            LogisticRegression(random_state=config["seed"]),
            numeric_scaler=choice["scaler"],
            seed=config["seed"],
        )
    else:
        inputs = make_feature_sets(purchases, config)[choice["features"]]
        model = make_models(task, config)[choice["model"]]
    return inputs, model.set_params(**choice["parameters"])
