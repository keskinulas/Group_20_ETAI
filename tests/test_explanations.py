import unittest
from importlib.util import find_spec

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.evaluation import _make_pipeline
from src.explanations import feature_groups, local_shap


SHAP_AVAILABLE = find_spec("shap") is not None


class ExplanationTests(unittest.TestCase):
    def test_windows_share_a_permutation_group(self):
        windows = ["spend_90d", "purchase_count_365d", "avg_ticket_90d", "spend_30_to_90d"]
        groups = feature_groups(windows + ["commercial_region", "prior_total_spend"])
        self.assertEqual(groups["spending_and_frequency_windows"], windows)
        self.assertEqual(groups["geography"], ["commercial_region"])

    @unittest.skipUnless(SHAP_AVAILABLE, "shap is not installed")
    def test_linear_probability_and_feature_names(self):
        x = pd.DataFrame({"n": range(20), "region": list("abacb") * 4})
        model = _make_pipeline(["n"], ["region"], 2, LogisticRegression(),
                               numeric_scaler="StandardScaler", seed=42)
        model.fit(x, [0, 1, 0, 1, 1] * 4)
        result = local_shap(model, "Classification", x, x.iloc[:1], 42)
        self.assertEqual({r["feature"] for r in result["all_features"]}, {"n", "region"})
        total = result["base_value"] + sum(r["shap_value"] for r in result["all_features"])
        self.assertAlmostEqual(1 / (1 + np.exp(-total)), result["prediction"])

    @unittest.skipUnless(SHAP_AVAILABLE, "shap is not installed")
    def test_tree_includes_missing_indicator(self):
        x = pd.DataFrame({"n": [1., np.nan, 3., 4.]})
        model = Pipeline([("imputer", SimpleImputer(add_indicator=True)),
                          ("model", ExtraTreesRegressor(n_estimators=5, random_state=42))])
        model.fit(x, [10, 30, 20, 40])
        result = local_shap(model, "Regression", x, x.iloc[[1]], 42)
        self.assertEqual(len(result["all_features"]), 2)
        total = result["base_value"] + sum(r["shap_value"] for r in result["all_features"])
        self.assertAlmostEqual(total, result["prediction"])
