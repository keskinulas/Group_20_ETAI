"""Run python -m src.geography_comparison to compare geographical features."""
from itertools import islice

from copy import deepcopy
import pandas as pd
import yaml
from sklearn.metrics import (
    brier_score_loss, f1_score, mean_absolute_error, roc_auc_score,
    root_mean_squared_error,
)
from threadpoolctl import threadpool_limits

from .data import PROJECT_ROOT
from .geography import AREAS, GEO, historical_mean
from .modeling import build_selected_model
from .nested_evaluation import nested_splits

def compare_fold(train, valid, fold, config):
    config = deepcopy(config)
    config["modeling"]["selected"]["Classification"]["geography"] = False
    gap = config["modeling"]["gap_days"]
    rows = pd.concat([train, valid], ignore_index=True)
    regional = historical_mean(train, rows, "spend_90d", AREAS[0], gap)
    relative = rows.spend_90d.div(regional.where(regional > 0))
    for task in ["Classification", "Regression"]:
        classification = task == "Classification"
        target = config["data"][task.lower() + "_target"]
        history = train if classification else train.loc[train.repeat_purchase_90d.eq(1)]
        enc = pd.DataFrame({
            area + "_mean": historical_mean(history, rows, target, area, gap)
            for area in AREAS
        })
        fit = rows.index < len(train)
        eligible = rows[target].notna()
        if not classification:
            eligible &= rows.repeat_purchase_90d.eq(1)
        a, b = fit & eligible, ~fit & eligible
        y = rows.loc[b, target]
        variants = ["baseline", "relative", "encoded", "combined"]
        if classification:
            variants += ["no_geo", "replace"]
        for variant in variants:
            frame = rows
            if variant in ("no_geo", "replace"):
                frame = rows.drop(columns=GEO)
            if variant in ("relative", "combined"):
                frame = frame.assign(relative_spend=relative)
            if variant in ("encoded", "combined", "replace"):
                frame = frame.join(enc)
            x, model = build_selected_model(frame, task, config)
            if not classification:
                x = x.join(frame[frame.columns.difference(rows.columns)])
            model.fit(x.loc[a], rows.loc[a, target])
            if classification:
                p = model.predict_proba(x.loc[b])[:, 1]
                threshold = config["modeling"]["selected"][task]["threshold"]
                scores = dict(auc=roc_auc_score(y, p), f1=f1_score(y, p >= threshold),
                              brier=brier_score_loss(y, p))
            else:
                p = model.predict(x.loc[b])
                scores = dict(rmse=root_mean_squared_error(y, p), mae=mean_absolute_error(y, p))
            yield dict(fold=fold, task=task, variant=variant, n=len(y), **scores)


def main():
    config = yaml.safe_load((PROJECT_ROOT / "config.yaml").read_text())
    frame = pd.read_csv(PROJECT_ROOT / config["cleaning"]["train_output_path"])
    folds = config["nested_evaluation"]["outer_folds"]
    records = []
    with threadpool_limits(limits=1):
        for i, (train, _, valid, _) in enumerate(islice(nested_splits(frame, config), folds), 1):
            records.extend(compare_fold(train, valid, i, config))
    results = pd.DataFrame(records)
    results.to_csv(PROJECT_ROOT / "reports/geography_comparison.csv", index=False)
    print(results.groupby(["task", "variant"]).mean().round(5).to_string())


if __name__ == "__main__":
    main()
