"""Diagnostics for the retained logistic and Extra Trees pipelines."""
from typing import Any

import numpy as np
from sklearn.metrics import get_scorer
from sklearn.inspection import permutation_importance


def feature_groups(columns):
    groups = {}
    for col in columns:
        if col.startswith(("spend_30", "spend_90", "spend_180", "spend_365",
                           "purchase_count_3", "purchase_count_9", "purchase_count_180",
                           "avg_ticket_")):
            group = "spending_and_frequency_windows"
        elif col in ("commercial_region_mean", "municipality_mean", "relative_spend",
                      "postal_area", "municipality", "country_or_region", "commercial_region"):
            group = "geography"
        elif col in ("purchase_month", "purchase_dayofweek", "purchase_quarter",
                     "month_sin", "month_cos", "dow_sin", "dow_cos"):
            group = "calendar"
        elif col == "has_gap_history":
            group = "customer_history"
        elif col.startswith(("prior_", "historical_", "days_since_", "customer_tenure",
                             "relative_", "reorder_", "purchase_count_per_", "spend_per_",
                             "liquido_vs_", "payable_vs_")):
            group = "customer_history"
        elif col in ("payment_type", "salesperson", "commercial_zone", "transport_method",
                     "warehouse", "document_series"):
            group = "order_context"
        else:
            group = "current_order"
        groups.setdefault(group, []).append(col)
    return groups


def grouped_importance(model, inputs, y, scoring, seed, repeats=5):
    scorer = get_scorer(scoring)
    baseline = scorer(model, inputs, y)
    rng = np.random.default_rng(seed)
    orders = [rng.permutation(len(inputs)) for _ in range(repeats)]
    for group, cols in feature_groups(inputs.columns).items():
        drops = []
        for order in orders:
            changed = inputs.copy()
            for col in cols:
                changed[col] = inputs[col].iloc[order].to_numpy()
            drops.append(baseline - scorer(model, changed, y))
        yield dict(group=group, features="|".join(cols), importance_mean=np.mean(drops),
                   importance_std=np.std(drops), importance_metric=scoring)


def _linear_inputs(pre, estimator, frame):
    # Keep numeric predictors. Encode each categorical variable as its fitted
    # logit term, avoiding linearly dependent one-hot columns in the covariance.
    matrix = pre.transform(frame)
    coef = estimator.coef_[0]
    numeric = pre.named_transformers_["num"].get_feature_names_out()
    names = list(numeric)
    terms = [matrix[:, :len(names)]]
    encoder = pre.named_transformers_["cat"].named_steps["encoder"]
    start = len(names)
    for i, name in enumerate(pre.named_transformers_["cat"].named_steps["imputer"].get_feature_names_out()):
        width = sum(s.startswith(f"x{i}_") for s in encoder.get_feature_names_out())
        end = start + width
        terms.append(matrix[:, start:end] @ coef[start:end])
        names.append(name)
        start = end
    if start != len(coef):
        raise ValueError("Unexpected one-hot feature layout")
    return names, np.column_stack(terms), np.r_[coef[:len(numeric)], np.ones(len(terms)-1)]


def local_shap(model, task, background, row, seed):
    import shap

    estimator = model.named_steps["model"]
    if task == "Classification":
        if "preprocessor" in model.named_steps:
            pre = model.named_steps["preprocessor"]
            names, history, coef = _linear_inputs(pre, estimator, background)
            _, values, _ = _linear_inputs(pre, estimator, row)
        else:
            pre = model[:-1]
            names = pre.get_feature_names_out()
            history, values = pre.transform(background), pre.transform(row)
            coef = estimator.coef_[0]
        state = np.random.get_state()
        try:
            np.random.seed(seed)
            explainer = shap.LinearExplainer(
                (coef, float(estimator.intercept_[0])), shap.maskers.Impute(history),
                nsamples=1000,
            )
        finally:
            np.random.set_state(state)
        output = float(model.decision_function(row)[0])
        prediction = float(model.predict_proba(row)[0, 1])
        scale = "log_odds"
    else:
        pre = model.named_steps["imputer"]
        names = pre.get_feature_names_out()
        values = pre.transform(row)
        explainer = shap.TreeExplainer(estimator, feature_perturbation="tree_path_dependent")
        prediction = output = float(model.predict(row)[0])
        scale = "EUR"
    base = float(np.asarray(explainer.expected_value).item())
    effects = np.asarray(explainer.shap_values(values)).reshape(-1)
    if not np.isclose(base + effects.sum(), output, atol=1e-6, rtol=1e-6):
        raise ValueError(f"{task} SHAP contributions do not reconstruct model output")
    rows = [dict(feature=str(name), shap_value=float(effect))
            for name, effect in zip(names, effects, strict=True)]
    rows.sort(key=lambda r: abs(r["shap_value"]), reverse=True)
    return dict(method=type(explainer).__name__, prediction=prediction, scale=scale,
                base_value=base, explained_output=output, top_features=rows[:20], all_features=rows)


def permutation_rows(model, inputs, y, task, seed):
    """Use the same scorers and five permutations for training and validation."""
    scoring = "roc_auc" if task == "Classification" else "neg_mean_absolute_error"
    importance = permutation_importance(model, inputs, y, scoring=scoring, n_repeats=5,
                                        random_state=seed, n_jobs=1)
    metric = "roc_auc" if task == "Classification" else "negative_mae"
    individual = [
        dict(task=task, feature=name, importance_mean=float(mean),
             importance_std=float(std), importance_metric=metric)
        for name, mean, std in zip(inputs.columns, importance.importances_mean,
                                   importance.importances_std, strict=True)
    ]
    grouped = [dict(task=task, **row) for row in grouped_importance(model, inputs, y, scoring, seed)]
    return individual, grouped


def explain_fitted_models(classifier, regressor, train, purchase, config, model_inputs, target_values):
    """Calculate the unchanged training-row permutation and local SHAP diagnostics."""
    global_rows = []
    grouped_rows = []
    local_explanations: dict[str, Any] = {
        "method": "SHAP",
        "ID": purchase.iloc[0].get(config["data"]["id_column"]),
        "models": {},
    }
    for task, artifact in (
        ("Classification", classifier),
        ("Regression", regressor),
    ):
        inputs = model_inputs(train, artifact)
        if task == "Classification":
            target = target_values(
                train, config["data"]["classification_target"]
            )
            valid = target.notna()
            y = target.loc[valid].astype(int)
        else:
            labels = target_values(
                train, config["data"]["classification_target"]
            )
            target = target_values(train, config["data"]["regression_target"])
            valid = labels.eq(1) & target.notna()
            y = target.loc[valid]
        inputs = inputs.loc[valid]
        local_inputs = model_inputs(purchase, artifact)
        model = artifact["pipeline"]
        individual, grouped = permutation_rows(model, inputs, y, task, int(config["seed"]))
        global_rows.extend(individual)
        grouped_rows.extend(grouped)
        local_explanations["models"][task] = local_shap(
            model, task, inputs, local_inputs, int(config["seed"])
        )

    return global_rows, grouped_rows, local_explanations
