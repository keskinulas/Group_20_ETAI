"""Chronological model selection with a separate historical replay period."""
import json

import numpy as np
import pandas as pd
import yaml
from sklearn.base import clone
from sklearn.metrics import (
    f1_score, mean_absolute_error, precision_score, recall_score,
    r2_score, roc_auc_score, root_mean_squared_error,
)
from sklearn.model_selection import ParameterGrid
from threadpoolctl import threadpool_limits

from .data import PROJECT_ROOT
from .modeling import build_selected_model, make_feature_sets, make_models
from .reproducibility import write_run_metadata
from .temporal_evaluation import make_temporal_folds


def nested_splits(frame, config):
    data = config["data"]
    settings = config["nested_evaluation"]
    date = data["date_column"]
    gap = config["modeling"]["gap_days"]
    fraction = settings["final_fraction"]
    if gap < 90 or not 0 < fraction < 1:
        raise ValueError("Require at least 90 days and a final fraction between 0 and 1.")
    frame = frame.copy()
    frame[date] = pd.to_datetime(frame[date], errors="raise")
    frame = frame.sort_values([date, data["id_column"]]).reset_index(drop=True)
    start = frame[date].iloc[int(len(frame) * (1 - fraction))]
    dev = frame.loc[frame[date] <= start - pd.Timedelta(days=gap)]
    final = frame.loc[frame[date] >= start]
    kwargs = dict(date_column=date, id_column=data["id_column"], gap_days=gap)
    dev, outer = make_temporal_folds(dev, folds=settings["outer_folds"], **kwargs)
    for fold in outer:
        train, inner = make_temporal_folds(
            dev.iloc[fold.training_indices], folds=settings["inner_folds"], **kwargs
        )
        yield train, inner, dev.iloc[fold.validation_indices], False
    train, inner = make_temporal_folds(dev, folds=settings["inner_folds"], **kwargs)
    yield train, inner, final, True


def choose_threshold(outputs, candidates):
    def score(t):
        return np.mean([f1_score(y, p >= t, zero_division=0) for y, p in outputs])
    return max(candidates, key=lambda t: (score(t), -abs(t - .5)))


def evaluate_task(train, inner, valid, task, config):
    settings = config["modeling"]
    data = config["data"]
    classification = task == "Classification"
    label = data["classification_target"]
    target = label if classification else data["regression_target"]

    def eligible(frame):
        mask = frame[target].notna()
        return mask if classification else mask & frame[label].eq(1)

    y = train[target]
    mask = eligible(train).to_numpy()
    splits = [(a[mask[a]], b[mask[b]]) for a, b in
              ((f.training_indices, f.validation_indices) for f in inner)]
    models = make_models(task, config)
    views = make_feature_sets(train, config)
    options = [(name, view) for name in models for view in views]
    if classification:
        views["All engineered"], engineered = build_selected_model(train, task, config)
        options.append(("Logistic Regression", "All engineered"))

    def pipeline(name, view, params):
        base = engineered if view == "All engineered" else models[name]
        return clone(base).set_params(**params)

    def predict(model, x):
        return model.predict_proba(x)[:, 1] if classification else model.predict(x)

    def score(name, view, params):
        x = views[view]
        outputs = []
        for a, b in splits:
            model = pipeline(name, view, params).fit(x.iloc[a], y.iloc[a])
            outputs.append((y.iloc[b], predict(model, x.iloc[b])))
        metric = roc_auc_score if classification else root_mean_squared_error
        return float(np.mean([metric(t, p) for t, p in outputs])), outputs

    best = max if classification else min
    # Screen families and feature views, then tune the winning combination.
    screening = {key: score(*key, {})[0] for key in options}
    name, view = best(options, key=screening.get)
    tuning = [(params, *score(name, view, params))
              for params in ParameterGrid(settings["tuning"][name])]
    params, inner_score, outputs = best(tuning, key=lambda row: row[1])
    if classification:
        threshold = choose_threshold(outputs, settings["threshold_candidates"])

    fitted = pipeline(name, view, params).fit(views[view].loc[mask], y.loc[mask])
    x_valid = (build_selected_model(valid, task, config)[0] if view == "All engineered"
               else make_feature_sets(valid, config)[view])
    keep = eligible(valid)
    actual = valid.loc[keep, target]
    pred = predict(fitted, x_valid.loc[keep])
    result = dict(model=name, features=view, parameters=params, inner_score=inner_score,
                  training_rows=int(mask.sum()), validation_rows=len(actual))
    if classification:
        decisions = pred >= threshold
        result["threshold"] = threshold
        result["metrics"] = dict(auc=roc_auc_score(actual, pred),
                                 f1=f1_score(actual, decisions, zero_division=0),
                                 precision=precision_score(actual, decisions, zero_division=0),
                                 recall=recall_score(actual, decisions, zero_division=0))
    else:
        result["metrics"] = dict(rmse=root_mean_squared_error(actual, pred),
                                 mae=mean_absolute_error(actual, pred), r2=r2_score(actual, pred))
    return result


def run_nested_evaluation(config_path):
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    data = config["data"]
    frame = pd.read_csv(PROJECT_ROOT / config["cleaning"]["train_output_path"])
    date = data["date_column"]
    tasks = ["Classification", "Regression"]
    outer = []
    with threadpool_limits(limits=1):
        for train, inner, valid, final in nested_splits(frame, config):
            row = dict(train_end=str(train[date].max().date()),
                       validation_start=str(valid[date].min().date()),
                       validation_end=str(valid[date].max().date()),
                       inner_dates=[dict(train_end=str(train.iloc[f.training_indices][date].max().date()),
                                         validation_start=str(f.validation_start.date()))
                                    for f in inner])
            for task in tasks:
                row[task] = evaluate_task(train, inner, valid, task, config)
            if final:
                replay = row
            else:
                outer.append(row)
            print(row, flush=True)
    report = dict(
        limitation="Historical periods previously inspected. Final replay is not an untouched test.",
        outer_folds=outer, final_replay=replay,
        outer_mean={task: pd.DataFrame([r[task]["metrics"] for r in outer]).mean().to_dict()
                    for task in tasks},
    )
    path = PROJECT_ROOT / config["nested_evaluation"]["report_path"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    write_run_metadata(config_path, path)
    return path
