"""Past-only geographic predictors fitted separately in every training split."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

AREAS = ["commercial_region", "municipality"]
GEO = AREAS + ["postal_area", "country_or_region"]


def historical_mean(history, rows, column, area, gap=90, smoothing=20):
    """Use only dated history up to each row's cutoff, including for train rows."""
    source = history.dropna(subset=[column]).sort_values("purchase_date")
    cutoff = rows.purchase_date - np.timedelta64(gap, "D")

    def totals(frame, dates):
        count = np.searchsorted(frame.purchase_date.to_numpy(), dates.to_numpy(), side="right")
        return np.r_[0., frame[column].to_numpy().cumsum()][count], count

    total, n = totals(source, cutoff)
    prior = pd.Series(total, index=rows.index) / np.where(n, n, np.nan)
    result = prior.copy()
    groups = source.groupby(area)
    for key, idx in rows.groupby(area).groups.items():
        if key in groups.groups:
            subtotal, size = totals(groups.get_group(key), cutoff.loc[idx])
            result.loc[idx] = (subtotal + smoothing * prior.loc[idx]) / (size + smoothing)
    return result.where(cutoff.notna())




class GeographyFeatures(TransformerMixin, BaseEstimator):
    columns = ["commercial_region_mean", "municipality_mean", "relative_spend"]

    def __init__(self, gap=90, smoothing=20):
        self.gap = gap
        self.smoothing = smoothing

    @staticmethod
    def _source(frame):
        data = frame.reindex(columns=["purchase_date", "spend_90d", *AREAS]).copy()
        data["purchase_date"] = pd.to_datetime(data.purchase_date, errors="coerce")
        data["spend_90d"] = pd.to_numeric(data.spend_90d, errors="coerce")
        return data.reset_index(drop=True)

    def fit(self, X, y):
        if self.gap < 90 or self.smoothing <= 0:
            raise ValueError("Require a gap of at least 90 days and positive smoothing.")
        history = self._source(X)
        history["returned"] = np.asarray(y, dtype=float)
        self.history_ = history.dropna(subset=["purchase_date"])
        return self

    def transform(self, X):
        rows = self._source(X)
        result = X.drop(columns="purchase_date").copy()
        for area in AREAS:
            result[area + "_mean"] = historical_mean(
                self.history_, rows, "returned", area, self.gap, self.smoothing
            ).to_numpy()
        regional = historical_mean(
            self.history_, rows, "spend_90d", AREAS[0], self.gap, self.smoothing
        )
        result["relative_spend"] = rows.spend_90d.div(regional.where(regional > 0)).to_numpy()
        return result
