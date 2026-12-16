import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class CustomerHistoryEncoder(BaseEstimator, TransformerMixin):
    """Computes smoothed historical target statistics per customer_id inside fit()."""

    def __init__(
        self,
        customer_col: str = "customer_id",
        smoothing: float = 5.0,
        output_col: str = "customer_hist_target_rate",
        drop_customer_col: bool = True,
    ):
        self.customer_col = customer_col
        self.smoothing = smoothing
        self.output_col = output_col
        self.drop_customer_col = drop_customer_col

    def fit(self, X, y=None):
        df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        if y is None or self.customer_col not in df.columns:
            self.global_mean_ = 0.0
            self.customer_scores_ = {}
            return self

        y_arr = np.asarray(
            pd.to_numeric(pd.Series(y).reset_index(drop=True), errors="coerce"),
            dtype=float,
        )
        if len(y_arr) != len(df):
            y_arr = np.asarray(
                pd.to_numeric(pd.Series(y, index=df.index), errors="coerce"),
                dtype=float,
            )

        y_series = pd.Series(y_arr, index=df.index, dtype="float64")
        cust_series = df[self.customer_col].astype("string")
        valid_mask = y_series.notna() & cust_series.notna()

        y_valid = y_series.loc[valid_mask]
        cust_valid = cust_series.loc[valid_mask].astype(str)

        if len(y_valid) == 0:
            self.global_mean_ = 0.0
            self.customer_scores_ = {}
            return self

        self.global_mean_ = float(y_valid.mean())
        stats = y_valid.groupby(cust_valid).agg(["count", "mean"])
        m = float(self.smoothing)
        smoothed = (
            stats["count"] * stats["mean"] + m * self.global_mean_
        ) / (stats["count"] + m)
        self.customer_scores_ = {str(k): float(v) for k, v in smoothed.to_dict().items()}
        return self

    def transform(self, X):
        df = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X).copy()
        if self.customer_col in df.columns:
            cust_keys = df[self.customer_col].astype(str)
            mapped = cust_keys.map(self.customer_scores_).fillna(self.global_mean_)
        else:
            mapped = pd.Series(self.global_mean_, index=df.index, dtype="float64")

        df[self.output_col] = pd.to_numeric(mapped, errors="coerce").astype("float64")
        if self.drop_customer_col and self.customer_col in df.columns:
            df = df.drop(columns=[self.customer_col])
        return df
