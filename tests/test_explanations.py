import unittest
from importlib.util import find_spec

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.modeling import _make_pipeline
from src.explanations import feature_groups, grouped_importance, local_shap


SHAP_AVAILABLE = find_spec("shap") is not None


class ExplanationTests(unittest.TestCase):
    def test_gap_history_is_grouped_with_prior_purchases_only(self):
        groups = feature_groups(["Total a Pagar", "prior_purchase_count", "has_gap_history"])
        self.assertEqual(groups, {
            "current_order": ["Total a Pagar"],
            "customer_history": ["prior_purchase_count", "has_gap_history"],
        })

    def test_calendar_encodings_and_legacy_names_share_the_calendar_group(self):
        calendar = ["month_sin", "month_cos", "dow_sin", "dow_cos",
                    "purchase_month", "purchase_dayofweek", "purchase_quarter"]
        groups = feature_groups(calendar + ["Total a Pagar", "commercial_region"])
        self.assertEqual(groups["calendar"], calendar)
        self.assertEqual(groups["current_order"], ["Total a Pagar"])
        self.assertEqual(groups["geography"], ["commercial_region"])

    def test_grouped_importance_keeps_calendar_pairs_together_without_mutating_predictions(self):
        angles = np.arange(16) * np.pi / 8
        x = pd.DataFrame({"month_sin": np.sin(angles), "month_cos": np.cos(angles),
                          "dow_sin": np.sin(2 * angles), "dow_cos": np.cos(2 * angles),
                          "Total a Pagar": np.arange(16, dtype=float)})
        y = pd.Series(10 * x.month_sin + x["Total a Pagar"])
        model = ExtraTreesRegressor(n_estimators=5, random_state=42).fit(x, y)
        original_inputs, predictions = x.copy(deep=True), model.predict(x)
        rows = list(grouped_importance(model, x, y, "neg_mean_absolute_error", 42, repeats=2))
        by_group = {row["group"]: row for row in rows}
        self.assertEqual(set(by_group), {"calendar", "current_order"})
        self.assertEqual(by_group["calendar"]["features"], "month_sin|month_cos|dow_sin|dow_cos")
        self.assertEqual(by_group["current_order"]["features"], "Total a Pagar")
        pd.testing.assert_frame_equal(x, original_inputs, check_exact=True)
        np.testing.assert_array_equal(model.predict(x), predictions)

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

    @unittest.skipUnless(SHAP_AVAILABLE, "shap is not installed")
    def test_numeric_classifier_explains_missing_indicator_and_probability(self):
        from sklearn.preprocessing import PowerTransformer
        x = pd.DataFrame({"n": [1., np.nan, 3., 4., 5., 6.]})
        model = Pipeline([("imputer", SimpleImputer(strategy="median", add_indicator=True)),
                          ("scaler", PowerTransformer()), ("model", LogisticRegression())])
        model.fit(x, [0, 1, 0, 1, 1, 0])
        result = local_shap(model, "Classification", x, x.iloc[[1]], 42)
        self.assertEqual({v["feature"] for v in result["all_features"]}, {"n", "missingindicator_n"})
        total = result["base_value"] + sum(v["shap_value"] for v in result["all_features"])
        self.assertAlmostEqual(1 / (1 + np.exp(-total)), result["prediction"])


class ValidationImportanceTests(unittest.TestCase):
    def test_permutation_only_sees_future_eligible_rows(self):
        from unittest.mock import patch
        from src.experiments import development_data, validation_importance
        from src.data import PROJECT_ROOT, load_config

        path = PROJECT_ROOT / "config.yaml"
        config = load_config(path)
        frame, _, _, observed, folds, _ = development_data(config)
        dates = pd.to_datetime(frame[config["data"]["date_column"]])
        calls = []

        class RecordingModel:
            def fit(self, x, y):
                self.training = x.index
                return self

        def measure(model, inputs, y, task, seed):
            train, valid = folds[list(folds)[len(calls) % len(folds)]]
            eligible = observed if task == "Regression" else pd.Series(True, index=frame.index)
            self.assertTrue(model.training.equals(frame.index[train & eligible]))
            self.assertTrue(inputs.index.equals(frame.index[valid & eligible]))
            self.assertTrue(y.index.equals(inputs.index))
            self.assertLess(dates.loc[model.training].max() + pd.Timedelta(days=90),
                            dates.loc[inputs.index].min())
            calls.append(model)
            return [dict(task=task, feature="sample", importance_mean=1.)], []

        with patch("src.experiments.clone", side_effect=lambda _: RecordingModel()), \
             patch("src.explanations.permutation_rows", side_effect=measure), \
             patch("src.experiments.write_results"):
            validation_importance(path)
        self.assertEqual(len(set(calls)), 2 * len(folds))
