"""One development workflow and a retained-model customer sensitivity check."""
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import GroupKFold, GridSearchCV
from threadpoolctl import threadpool_limits

from .data import PROJECT_ROOT, load_config, read_purchase_csv
from .evaluation import (cross_validate_pipeline, make_development_folds, score_predictions,
                         _regression_fold_diagnostic)
from .features import make_feature_sets
from .modeling import build_selected_model, make_models, make_model, make_categorical_pipeline
from .reporting import write_results


def development_data(config):
    # Preserve the main notebook's default pandas parsing, distinct from deployment.
    frame = pd.read_csv(PROJECT_ROOT / config["cleaning"]["train_output_path"])
    data = config["data"]
    repeat = pd.to_numeric(frame[data["classification_target"]], errors="raise")
    spend = pd.to_numeric(frame[data["regression_target"]], errors="raise")
    if repeat.isna().any() or not repeat.isin([0, 1]).all():
        raise ValueError("Development requires observed binary labels.")
    has_spend = repeat.eq(1) & spend.notna()
    if spend.loc[has_spend].lt(0).any():
        raise ValueError("Observed returner spending cannot be negative.")
    folds, sizes = make_development_folds(pd.to_datetime(frame[data["date_column"]]),
                                        has_spend, config["modeling"])
    return frame, repeat, spend, has_spend, folds, sizes


def run_development_evaluation(config_path):
    """The notebook's original feature-view, family, grid and threshold procedure."""
    config = load_config(config_path)
    frame, repeat, spend, has_spend, folds, sizes = development_data(config)
    views = make_feature_sets(frame, config)
    model_results, view_results, selected_views, models, retained = {}, {}, {}, {}, {}
    for task, metric in (("Classification", "ROC AUC"), ("Regression", "RMSE")):
        models[task] = make_models(task, config)
        names = ("Baseline", "All ratios") if task == "Classification" else views
        view_results[task] = pd.concat({
            name: evaluate_periods(models[task]["Random Forest"], views[name], task, folds,
                                   repeat, spend, has_spend, config["modeling"]["threshold"])
            for name in names}, names=["Features"])
        means = view_results[task].groupby(level="Features")[metric].mean()
        selected_views[task] = means.idxmax() if task == "Classification" else means.idxmin()
        model_results[task] = pd.concat({
            name: evaluate_periods(model, views[selected_views[task]], task, folds,
                                   repeat, spend, has_spend, config["modeling"]["threshold"])
            for name, model in models[task].items()}, names=["Model"])
        x, model = build_selected_model(frame, task, config)
        table = evaluate_periods(model, x, task, folds, repeat, spend, has_spend,
                                 config["modeling"]["selected"]["Classification"]["threshold"])
        retained[task] = dict(folds=table.reset_index().to_dict("records"), mean=table.mean().to_dict())
    _, selection, thresholds, _ = search_development_models(
        views, model_results, models["Classification"], models["Regression"],
        selected_views["Classification"], selected_views["Regression"], folds,
        repeat, spend, has_spend, config["modeling"])
    report = dict(status="Fixed retained selection; development results, not an independent test.",
                  training_file=str(PROJECT_ROOT / config["cleaning"]["train_output_path"]),
                  periods=sizes, development_search=selection, selected=config["modeling"]["selected"],
                  development_search_threshold_results=thresholds.to_dict("records"),
                  retained_development_metrics=retained,
                  feature_view_results={task: table.reset_index().to_dict("records") for task, table in view_results.items()},
                  model_family_results={task: table.reset_index().to_dict("records") for task, table in model_results.items()})
    write_results(config_path, config["modeling"]["report_path"], report)
    return report


def run_customer_sensitivity(config_path):
    """Five grouped folds, the retained pair only; no scaler or model selection."""
    config = load_config(config_path)
    frame, repeat, spend, has_spend, _, _ = development_data(config)
    groups = frame[config["data"]["customer_id_column"]]
    if groups.isna().any():
        raise ValueError("Customer sensitivity requires a customer ID for every row.")
    count = int(config["evaluation"]["folds"])
    results = {}
    for task in ("Classification", "Regression"):
        mask = pd.Series(True, index=frame.index) if task == "Classification" else has_spend
        selected_groups = groups.loc[mask]
        if selected_groups.nunique() < count:
            raise ValueError(f"{task} requires at least {count} customers.")
        inputs, model = build_selected_model(frame.loc[mask], task, config)
        y = repeat.loc[mask] if task == "Classification" else spend.loc[mask]
        splits = list(GroupKFold(count).split(inputs, y, selected_groups))
        metrics = ("roc_auc", "average_precision", "f1") if task == "Classification" else ("rmse", "mae", "r2")
        scores, _ = cross_validate_pipeline(model, inputs, y, splits, task, metrics=metrics,
            threshold=config["modeling"]["selected"]["Classification"]["threshold"],
            groups=selected_groups, separate_groups=True, rmse_method="sklearn")
        if task == "Regression":
            for number, (row, (_, valid)) in enumerate(zip(scores, splits), 1):
                row.update(_regression_fold_diagnostic(selected_groups, y, valid, number))
        results[task] = dict(model=config["modeling"]["selected"][task], folds=scores,
                             mean=pd.DataFrame(scores)[list(metrics)].mean().to_dict())
    report = dict(protocol="Customer-grouped sensitivity, not chronological assessment or model selection.", results=results)
    write_results(config_path, config["evaluation"]["report_path"], report)
    return report


def classifier_gate(reference, candidate, max_mean_loss=.005, max_period_f1_loss=.02):
    """Apply predeclared margins, including the conservative customer margin."""
    if max_mean_loss < 0 or max_period_f1_loss < 0:
        raise ValueError("Loss margins must be non-negative.")
    if not reference["temporal"]["folds"] or len(reference["temporal"]["folds"]) != len(candidate["temporal"]["folds"]):
        raise ValueError("Classifier comparison requires the same nonempty periods.")
    checks = {}
    for protocol in ("temporal", "customer_grouped"):
        for metric in ("f1", "roc_auc"):
            delta = candidate[protocol]["mean"][metric] - reference[protocol]["mean"][metric]
            checks[f"{protocol}_{metric}"] = dict(delta=delta, minimum=-max_mean_loss, passed=delta >= -max_mean_loss)
    for number, (old, new) in enumerate(zip(reference["temporal"]["folds"], candidate["temporal"]["folds"]), 1):
        delta = new["f1"] - old["f1"]
        checks[f"temporal_period_{number}_f1"] = dict(delta=delta, minimum=-max_period_f1_loss, passed=delta >= -max_period_f1_loss)
    return dict(adopt_numeric=all(row["passed"] for row in checks.values()), checks=checks)


def compare_classifiers(config_path):
    """Reproduce the numeric-classifier trial; never alter YAML or saved models."""
    config = load_config(config_path)
    trial = config["classifier_trial"]
    frame, repeat, _, _, folds, sizes = development_data(config)
    groups = frame[config["data"]["customer_id_column"]]
    splits = {"temporal": [(np.flatnonzero(a), np.flatnonzero(b)) for a, b in folds.values()],
              "customer_grouped": list(GroupKFold(config["evaluation"]["folds"]).split(frame, repeat, groups))}
    results = {}
    for name, choice in (("retained", trial["reference"]), ("numeric", config["modeling"]["selected"]["Classification"])):
        variant = deepcopy(config)
        variant["modeling"]["selected"]["Classification"] = choice
        inputs, model = build_selected_model(frame, "Classification", variant)
        results[name] = dict(features=list(inputs), threshold=choice["threshold"])
        for protocol, cv in splits.items():
            scores, _ = cross_validate_pipeline(model, inputs, repeat, cv, "Classification",
                metrics=("roc_auc", "f1", "precision", "recall"), threshold=choice["threshold"],
                groups=groups if protocol == "customer_grouped" else None, separate_groups=protocol == "customer_grouped")
            results[name][protocol] = dict(folds=scores,
                mean=pd.DataFrame(scores)[["roc_auc", "f1", "precision", "recall"]].mean().to_dict())
    report = dict(periods=sizes, results=results,
                  limitation="Previously inspected development dates; not an independent test.",
                  **classifier_gate(results["retained"], results["numeric"], trial["max_mean_loss"], trial["max_period_f1_loss"]))
    write_results(config_path, trial["report_path"], report)
    return report


def evaluate_business_groups(config_path):
    """Error audit using purchase-time history; no clustering, gate or experts."""
    config = load_config(config_path)
    frame, repeat, spend, has_spend, folds, _ = development_data(config)
    rows = []
    for task in ("Classification", "Regression"):
        inputs, model = build_selected_model(frame, task, config)
        for period, (a, b) in folds.items():
            if task == "Regression":
                a, b = a & has_spend, b & has_spend
            metrics = ("f1", "accuracy") if task == "Classification" else ("rmse", "mae")
            _, outputs = cross_validate_pipeline(model, inputs, repeat if task == "Classification" else spend,
                [(np.flatnonzero(a), np.flatnonzero(b))], task, metrics=metrics,
                threshold=config["modeling"]["selected"]["Classification"]["threshold"], rmse_method="sklearn")
            actual, predicted = outputs[0]
            history = frame.loc[actual.index, "prior_purchase_count"]
            cutoff = frame.loc[a, "spend_90d"].quantile(.9)
            high = frame.loc[actual.index, "spend_90d"].ge(cutoff)
            for name, mask in (("No prior purchases", history.eq(0)), ("Established", history.gt(0)),
                               ("High historical spend", high), ("Other historical spend", ~high)):
                if mask.any():
                    scores = score_predictions(actual.loc[mask], predicted[mask.to_numpy()], task, metrics,
                        threshold=config["modeling"]["selected"]["Classification"]["threshold"], rmse_method="sklearn")
                    rows.append(dict(task=task, period=period, group=name, rows=int(mask.sum()), **scores))
    report = dict(objective="Identify history-defined groups with different prediction errors, without expert models.",
                  limitation="Descriptive development results; not causal effects or independent performance.", results=rows,
                  discussion=["Check sample counts before comparing no-history and established purchases.",
                              "No-history purchases: prefer a low-cost onboarding contact or manual review. There are only 42/40/44 classification cases and 8/3/10 observed spending outcomes per period; do not promise reliable individual spending estimates.",
                              "Established customers: use probability and expected spending to prioritize account review. Predictive scores do not establish that a retention intervention will change behavior, and overlapping 90-day forecasts cannot be added as independent revenue.",
                              "Historically high-spending customers: use human review and a budget buffer for large commitments. Absolute errors can be large because amounts are large; this analysis supplies neither a calibrated interval nor a relative-error comparison.",
                              "Large absolute errors for high-spending customers justify cautious budgeting, not a causal targeting claim.",
                              "The two history partitions overlap with the two spending partitions; do not sum all four groups."])
    write_results(config_path, config["evaluation"]["business_report_path"], report)
    return report


def assess_noise(config_path):
    """Paired raw-noise ablation with fixed numeric Random Forest probes."""
    config = load_config(config_path)
    frame, repeat, spend, has_spend, folds, _ = development_data(config)
    views = make_feature_sets(frame, config)
    rows = []
    for task, view, metric in (("Classification", "All ratios", "ROC AUC"), ("Regression", "Pace and regularity", "RMSE")):
        model = make_model(task, "Random Forest", config)
        for variant in ("Without noise", "With noise"):
            inputs = views[view].copy()
            if variant == "With noise":
                inputs["random_noise"] = pd.to_numeric(frame["random_noise"], errors="raise")
            scores = evaluate_periods(model, inputs, task, folds, repeat, spend, has_spend, config["modeling"]["threshold"])
            rows.extend(dict(task=task, variant=variant, period=period, metric=metric, value=float(value))
                        for period, value in scores[metric].items())
    report = dict(protocol="Fixed probes, identical temporal folds; positive AUC or negative RMSE change favors noise.", results=rows,
                  discussion=["Compare changes in every period. A small average gain does not establish stable signal.",
                              "This ablation assesses fixed Random Forest probes, not every possible model or an independent test."])
    write_results(config_path, config["evaluation"]["noise_report_path"], report)
    return report


def evaluate_periods(model, inputs, task, folds, repeat, spend, has_spend, threshold):
    """The main notebook's original mean-per-period evaluation, with no clipping."""
    splits = []
    for fitting, validating in folds.values():
        if task == "Regression":
            fitting, validating = fitting & has_spend, validating & has_spend
        splits.append((np.flatnonzero(fitting), np.flatnonzero(validating)))
    names = ({"roc_auc": "ROC AUC", "average_precision": "Average precision",
              "accuracy": "Accuracy", "f1": "F1"} if task == "Classification"
             else {"rmse": "RMSE", "mae": "MAE", "r2": "R2"})
    scores, _ = cross_validate_pipeline(model, inputs, repeat if task == "Classification" else spend,
                                        splits, task, metrics=tuple(names), threshold=threshold,
                                        rmse_method="sklearn")
    return pd.DataFrame([{"Period": period, **{label: row[key] for key, label in names.items()}}
                         for period, row in zip(folds, scores)]).set_index("Period")


def evaluate_categorical_variants(inputs, repeat, spend, has_spend, variants, forest_params,
                                  numeric_features, fitting, validating):
    """The categorical notebook's original paired variants, on its supplied masks."""
    results = {}
    for task, estimator, target, mask, metrics in (
        ("Classification", RandomForestClassifier, repeat, pd.Series(True, index=inputs.index),
         {"roc_auc": "ROC AUC", "average_precision": "Average precision", "accuracy": "Accuracy", "f1": "F1"}),
        ("Regression", RandomForestRegressor, spend, has_spend,
         {"mae": "MAE (EUR)", "rmse": "RMSE (EUR)", "r2": "R2"}),
    ):
        splits = [(np.flatnonzero(fitting & mask), np.flatnonzero(validating & mask))]
        rows = {}
        for name, categorical in variants.items():
            pipeline = make_categorical_pipeline(estimator(**forest_params), numeric_features, categorical)
            scores, _ = cross_validate_pipeline(pipeline, inputs, target, splits, task,
                                                metrics=tuple(metrics), threshold=.5, rmse_method="sklearn")
            rows[name] = {label: scores[0][key] for key, label in metrics.items()}
        results[task] = pd.DataFrame.from_dict(rows, orient="index")
    return results["Classification"].join(results["Regression"])


def search_development_models(feature_sets, model_results, classification_models, regression_models,
                              class_features, reg_features, folds, repeat, spend, has_spend, settings):
    """The unchanged GridSearchCV and mean-fold-F1 threshold search from the notebook."""
    threshold = settings["threshold"]
    cv_splits = [(np.flatnonzero(fit), np.flatnonzero(valid)) for fit, valid in folds.values()]
    searches = {}
    selection = {}
    for task, models, feature_name, metric in [
        ("Classification", classification_models, class_features, "ROC AUC"),
        ("Regression", regression_models, reg_features, "RMSE"),
    ]:
        means = model_results[task].groupby(level="Model")[metric].mean()
        name = means.idxmax() if task == "Classification" else means.idxmin()
        inputs = feature_sets[feature_name]
        if task == "Classification":
            y = repeat
            splits = cv_splits
        else:
            y = spend.loc[has_spend]
            inputs = inputs.loc[has_spend]
            splits = [(np.flatnonzero(fit.loc[has_spend]), np.flatnonzero(valid.loc[has_spend]))
                      for fit, valid in folds.values()]
        search = GridSearchCV(models[name], settings["tuning"][name], cv=splits,
                              scoring="roc_auc" if task == "Classification" else "neg_root_mean_squared_error",
                              refit=False, n_jobs=1, error_score="raise")
        search.fit(inputs, y)
        searches[task] = search
        selection[task] = {"model": name, "features": feature_name,
                           "parameters": search.best_params_,
                           "development_score": float(search.best_score_ if task == "Classification" else -search.best_score_)}
        print(task, selection[task])

    chosen = selection["Classification"]
    inputs = feature_sets[chosen["features"]]
    model = clone(classification_models[chosen["model"]]).set_params(**chosen["parameters"])
    oof = []
    for fit, valid in folds.values():
        fitted = clone(model).fit(inputs.loc[fit], repeat.loc[fit])
        oof.append((repeat.loc[valid], fitted.predict_proba(inputs.loc[valid])[:, 1]))
    threshold_rows = []
    for value in sorted(set([threshold, *settings["threshold_candidates"]])):
        scores = [{"F1": f1_score(actual, p >= value, zero_division=0),
                   "Precision": precision_score(actual, p >= value, zero_division=0),
                   "Recall": recall_score(actual, p >= value, zero_division=0)} for actual, p in oof]
        threshold_rows.append({"Threshold": value, **pd.DataFrame(scores).mean().to_dict()})
    threshold_results = pd.DataFrame(threshold_rows)
    ranked = threshold_results.assign(distance=(threshold_results["Threshold"] - threshold).abs())
    selected_threshold = float(ranked.sort_values(["F1", "distance"], ascending=[False, True]).iloc[0]["Threshold"])
    selection["Classification"]["threshold"] = selected_threshold
    print("Selected development threshold:", selected_threshold)

    return searches, selection, threshold_results, selected_threshold


def tune_classifier(config_path):
    """Reproduce tuning of the engineered reference before numeric adoption."""
    config = load_config(config_path)
    settings, data = config["modeling"], config["data"]
    choice = config["classifier_trial"]["reference"]
    settings["selected"]["Classification"] = choice
    if choice["model"] != "Logistic Regression" or choice["features"] != "All engineered":
        raise ValueError("Expected the engineered Logistic Regression pipeline.")
    frame = read_purchase_csv(PROJECT_ROOT / config["feature_engineering"]["train_output_path"], config)
    x, model = build_selected_model(frame, "Classification", config)
    y = frame[data["classification_target"]]
    if not y.isin([0, 1]).all():
        raise ValueError("Expected binary labels.")
    observed = y.eq(1) & frame[data["regression_target"]].notna()
    folds, sizes = make_development_folds(pd.to_datetime(frame[data["date_column"]]), observed, settings)
    values = sorted({choice["parameters"]["model__C"], *settings["tuning"][choice["model"]]["model__C"]})
    thresholds = sorted({choice["threshold"], settings["threshold"], *settings["threshold_candidates"]})
    predictions, rows = [], []
    for c in values:
        for period, (fit, valid) in folds.items():
            fitted = clone(model).set_params(model__C=c).fit(x.loc[fit], y.loc[fit])
            actual = y.loc[valid]
            prob = fitted.predict_proba(x.loc[valid])[:, 1]
            predictions.append(pd.DataFrame(dict(C=c, period=period, ID=frame.loc[valid, data["id_column"]],
                                                 actual=actual, probability=prob)))
            for cutoff in thresholds:
                scores = score_predictions(actual, prob, "Classification",
                                           ["roc_auc", "f1", "precision", "recall"], threshold=cutoff)
                rows.append(dict(C=c, period=period, threshold=cutoff, **scores))
    means = pd.DataFrame(rows).groupby(["C", "threshold"]).mean(numeric_only=True).reset_index()
    best_c = means.groupby("C").roc_auc.first().idxmax()
    candidates = means[means.C == best_c]
    ranked = candidates.assign(distance=(candidates.threshold - settings["threshold"]).abs())
    best = ranked.sort_values(["f1", "distance", "threshold"], ascending=[False, True, True]).iloc[0]
    path = PROJECT_ROOT / "reports/classifier_tuning.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(predictions).to_csv(path.with_name("classifier_tuning_oof.csv"), index=False)
    report = dict(status=f"Development only. {x.shape[1]} input columns. Deployment unchanged.",
                  protocol="Select C by mean ROC AUC, then cutoff by mean F1. Equal period weights. "
                           "Break F1 ties by proximity to the default threshold, then lower cutoff.",
                  periods=sizes, retained=choice, candidate=best.drop("distance").to_dict(),
                  results=means.to_dict("records"), folds=rows,
                  discussion=[f"Selected C={best.C:g}, cutoff={best.threshold:g}. "
                              f"Mean F1={best.f1:.5f}, mean ROC AUC={best.roc_auc:.5f}.",
                              "The same periods informed selection. Scores may be optimistic."])
    write_results(config_path, path, report)
    return report


def compare_regressors(config_path):
    """Pair Extra Trees settings on the same observed returners in each split."""
    config = load_config(config_path)
    frame, _, spend, mask, folds, sizes = development_data(config)
    x, model = build_selected_model(frame.loc[mask], "Regression", config)
    y = spend.loc[mask]
    groups = frame.loc[mask, config["data"]["customer_id_column"]]
    if groups.isna().any():
        raise ValueError("Missing customer IDs in the regression cohort.")
    splits = {
        "temporal": [(np.flatnonzero(a.loc[mask]), np.flatnonzero(b.loc[mask])) for a, b in folds.values()],
        "customer_grouped": list(GroupKFold(config["evaluation"]["folds"]).split(x, y, groups)),
    }
    metrics = ["rmse", "mae", "r2"]
    results = {}
    for value in (0.75, 1.0):
        variant = clone(model).set_params(model__max_features=value)
        result = {}
        for protocol, cv in splits.items():
            rows, _ = cross_validate_pipeline(
                variant, x, y, cv, "Regression", metrics=metrics, groups=groups,
                separate_groups=protocol == "customer_grouped", rmse_method="sklearn")
            for row, (_, valid) in zip(rows, cv):
                row.update(_regression_fold_diagnostic(groups, y, valid, row["fold"]))
            result[protocol] = dict(folds=rows, mean=pd.DataFrame(rows)[metrics].mean().to_dict())
        results[f"max_features={value}"] = result
    report = dict(periods=sizes, results=results,
                  protocol="Compare Extra Trees by unweighted mean temporal RMSE. Future purchases "
                           "are the deployment target. Customer-disjoint folds check sensitivity "
                           "to unseen customers without enforcing time order.",
                  limitation="Development comparisons only. Saved models are unchanged by this command.")
    write_results(config_path, "reports/regressor_comparison.json", report)
    return report


def validation_importance(config_path):
    """Measure permutation effects on future rows using fresh training-only fits."""
    from .explanations import permutation_rows

    config = load_config(config_path)
    frame, repeat, spend, observed, folds, sizes = development_data(config)
    records = []
    for task, target, eligible in (("Classification", repeat, repeat.notna()),
                                   ("Regression", spend, observed)):
        x, model = build_selected_model(frame, task, config)
        for period, (train, valid) in folds.items():
            fit, test = train & eligible, valid & eligible
            fitted = clone(model).fit(x.loc[fit], target.loc[fit])
            individual, grouped = permutation_rows(fitted, x.loc[test], target.loc[test],
                                                   task, int(config["seed"]))
            for kind, rows in (("feature", individual), ("group", grouped)):
                for row in rows:
                    records.append(dict(period=period, train_rows=fit.sum(), validation_rows=test.sum(),
                                        kind=kind, name=row[kind], **row))
    table = pd.DataFrame(records)
    summary = table.pivot(index=["task", "kind", "name"], columns="period", values="importance_mean")
    summary["mean"] = summary.mean(axis=1)
    summary = summary.reset_index().sort_values(["task", "kind", "mean"], ascending=[True, True, False])
    report = dict(periods=sizes, folds=records, results=summary.to_dict("records"),
                  protocol="Validation only. Each pipeline fits earlier eligible rows with the strict "
                           "90-day gap. Five shuffles per period. Period means receive equal weight.",
                  objective="Positive values measure ROC AUC loss for classification or MAE increase "
                            "in euros for regression. Regression includes observed returners only.",
                  limitation="These periods informed model selection. Correlated features can share "
                             "predictive information. Negative effects are retained.")
    write_results(config_path, "reports/validation_importance.json", report)
    return report


def compare_scalers(config_path):
    """Change only the numeric classifier's scaler on shared splits."""
    from sklearn.preprocessing import StandardScaler

    config = load_config(config_path)
    frame, repeat, _, _, folds, sizes = development_data(config)
    x, model = build_selected_model(frame, "Classification", config)
    groups = frame[config["data"]["customer_id_column"]]
    threshold = config["modeling"]["selected"]["Classification"]["threshold"]
    splits = {
        "temporal": [(np.flatnonzero(a), np.flatnonzero(b)) for a, b in folds.values()],
        "customer_grouped": list(GroupKFold(config["evaluation"]["folds"]).split(x, repeat, groups)),
    }
    metrics = ["roc_auc", "f1", "precision", "recall"]
    results = {}
    for name, variant in (("PowerTransformer", model),
                          ("StandardScaler", clone(model).set_params(scaler=StandardScaler()))):
        results[name] = {}
        for protocol, cv in splits.items():
            scores, _ = cross_validate_pipeline(
                variant, x, repeat, cv, "Classification", metrics=metrics, threshold=threshold,
                groups=groups, separate_groups=protocol == "customer_grouped", require_both_classes=True)
            results[name][protocol] = dict(folds=scores, mean=pd.DataFrame(scores)[metrics].mean().to_dict())
    trial = config["classifier_trial"]
    gate = classifier_gate(results["PowerTransformer"], results["StandardScaler"],
                           trial["max_mean_loss"], trial["max_period_f1_loss"])
    failures = [key for key, check in gate["checks"].items() if not check["passed"]]
    report = dict(periods=sizes, results=results, scaler_checks=gate["checks"],
                  protocol=f"Fixed cutoff {threshold}. Each pipeline fits its imputer and scaler inside each fold.",
                  limitation="Development comparison only. No saved model is overwritten.",
                  discussion=[f"Maximum mean F1 or AUC loss per protocol: {trial['max_mean_loss']}. "
                              f"Maximum F1 loss per period: {trial['max_period_f1_loss']}.",
                              "StandardScaler failed " + ", ".join(failures) if failures
                              else "StandardScaler met all margins."])
    write_results(config_path, "reports/scaler_comparison.json", report)
    return report
