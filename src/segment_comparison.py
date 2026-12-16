"""Run from the repository root with python -m src.segment_comparison."""
import numpy as np
import pandas as pd
import yaml
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.mixture import GaussianMixture
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .modeling import build_selected_model
from .temporal_evaluation import make_temporal_folds

HISTORY = [
    "prior_mean_purchase_value", "spend_90d", "purchase_count_90d",
    "spend_365d", "prior_total_spend", "days_since_previous_purchase",
]


def predict_segments(method, k, train, valid, target, model, z, zv, seed):
    if method == "KMeans":
        cluster = KMeans(n_clusters=k, n_init=20, random_state=seed).fit(z)
        labels = cluster.labels_
        weights = np.eye(k)[cluster.predict(zv)]
    elif method == "GMM":
        mixture = GaussianMixture(k, n_init=5, random_state=seed).fit(z)
        labels = mixture.predict(z)
        weights = mixture.predict_proba(zv)
    elif method == "MoE":
        # Supervised gate learns training-only future spend bands.
        cuts = np.quantile(target, [0.8] if k == 2 else [0.5, 0.9])
        labels = np.digitize(target, cuts)
        gate = LogisticRegression(max_iter=1000).fit(z, labels)
        weights = gate.predict_proba(zv)
    else:
        raise ValueError(method)
    if not np.array_equal(np.unique(labels), np.arange(k)):
        raise ValueError("Empty expert training group")
    predictions = []
    for group in range(k):
        rows = labels == group
        expert = clone(model).fit(train.loc[rows], target.loc[rows])
        predictions.append(expert.predict(valid))
    return (weights * np.column_stack(predictions)).sum(axis=1)


def main():
    with open("config.yaml", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    cv = config["temporal_evaluation"]
    data, folds = make_temporal_folds(
        pd.read_csv(config["feature_engineering"]["train_output_path"]),
        date_column="purchase_date", id_column="ID", folds=cv["folds"],
        gap_days=cv["gap_days"], validation_fraction=cv["validation_fraction"],
    )
    x, model = build_selected_model(data, "Regression", config)
    y = data[config["data"]["regression_target"]]
    eligible = (data[config["data"]["classification_target"]].eq(1) & y.notna()).to_numpy()
    history = np.log1p(data[HISTORY].where(data[HISTORY] >= 0))
    candidates = [(name, k) for name in ("KMeans", "GMM", "MoE") for k in (2, 3)]
    results = []
    for fold in folds:
        holdout = fold is folds[-1]
        if holdout:
            scores = pd.DataFrame(results).groupby(["method", "k"]).rmse.mean()
            candidates = [min(((name, k) for k in (2, 3)), key=scores.get)
                          for name in ("KMeans", "GMM", "MoE")]
            print("Selection RMSE", scores.sort_values())
        a, b = [idx[eligible[idx]] for idx in (fold.training_indices, fold.validation_indices)]
        prep = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
        z = prep.fit_transform(history.loc[a])
        zv = prep.transform(history.loc[b])
        high = data.loc[b, "spend_90d"] >= data.loc[a, "spend_90d"].quantile(.9)
        for method, k in [("Baseline", 1)] + candidates:
            if k == 1:
                pred = clone(model).fit(x.loc[a], y.loc[a]).predict(x.loc[b])
            else:
                pred = predict_segments(method, k, x.loc[a], x.loc[b], y.loc[a],
                                        model, z, zv, config["seed"])
            err = (y.loc[b] - pred).abs()
            results.append(dict(fold=fold.number, holdout=holdout, method=method, k=k,
                                n_train=len(a), n_valid=len(b), n_high=int(high.sum()),
                                rmse=root_mean_squared_error(y.loc[b], pred),
                                mae=mean_absolute_error(y.loc[b], pred), r2=r2_score(y.loc[b], pred),
                                high_mae=err[high].mean(), other_mae=err[~high].mean()))
    table = pd.DataFrame(results)
    table.to_csv("reports/segment_comparison.csv", index=False, float_format="%.6f")
    print(table.groupby(["holdout", "method", "k"])[
        ["rmse", "mae", "r2", "high_mae", "other_mae"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
