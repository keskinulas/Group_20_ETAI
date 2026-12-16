"""Paired historical evaluation of the fixed production models."""
from copy import deepcopy

import pandas as pd
import yaml
from sklearn.metrics import (brier_score_loss, f1_score, mean_absolute_error,
                             precision_score, recall_score, r2_score, roc_auc_score,
                             root_mean_squared_error)
from threadpoolctl import threadpool_limits

from .data import PROJECT_ROOT
from .modeling import build_selected_model
from .nested_evaluation import nested_splits
from .reproducibility import write_run_metadata


def evaluate(train, valid, config):
    x, reg = build_selected_model(train, "Regression", config)
    v, _ = build_selected_model(valid, "Regression", config)
    fit = train.repeat_purchase_90d.eq(1) & train.spend_next_90d.notna()
    amount = pd.Series(reg.fit(x[fit], train.spend_next_90d[fit]).predict(v), index=v.index)
    y = valid.repeat_purchase_90d
    observed = y.eq(1) & valid.spend_next_90d.notna()
    t = valid.spend_next_90d[observed]
    known = observed | y.eq(0)
    actual = valid.spend_next_90d.where(observed, 0)[known]
    for version in ("previous", "combined"):
        settings = deepcopy(config)
        choice = settings["modeling"]["selected"]["Classification"]
        choice["geography"] = version == "combined"
        x, clf = build_selected_model(train, "Classification", settings)
        v, _ = build_selected_model(valid, "Classification", settings)
        p = clf.fit(x, train.repeat_purchase_90d).predict_proba(v)[:, 1]
        decision = p >= choice["threshold"]
        expected = (amount * p)[known]
        yield dict(version=version, start=valid.purchase_date.min().date(),
                   end=valid.purchase_date.max().date(), n=len(y), observed=len(t),
                   known=len(actual), auc=roc_auc_score(y, p), f1=f1_score(y, decision),
                   precision=precision_score(y, decision), recall=recall_score(y, decision),
                   brier=brier_score_loss(y, p), rmse=root_mean_squared_error(t, amount[observed]),
                   mae=mean_absolute_error(t, amount[observed]), r2=r2_score(t, amount[observed]),
                   ev_rmse=root_mean_squared_error(actual, expected),
                   ev_mae=mean_absolute_error(actual, expected))


def main():
    path = PROJECT_ROOT / "config.yaml"
    config = yaml.safe_load(path.read_text())
    frame = pd.read_csv(PROJECT_ROOT / config["cleaning"]["train_output_path"])
    records = []
    with threadpool_limits(limits=1):
        for i, (train, _, valid, final) in enumerate(nested_splits(frame, config), 1):
            for row in evaluate(train, valid, config):
                records.append(dict(period="replay" if final else str(i), **row))
    results = pd.DataFrame(records)
    out = PROJECT_ROOT / "reports/final_evaluation.csv"
    results.to_csv(out, index=False)
    write_run_metadata(path, out)
    print(results[results.period != "replay"].groupby("version").mean(numeric_only=True).T)
    print(results.tail(2).T)


if __name__ == "__main__":
    main()
