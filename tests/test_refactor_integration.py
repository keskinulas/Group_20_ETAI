"""Behavioral checks for shared evaluation and the real CSV prediction routes."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LinearRegression

from src import terminal
from src.data import PROJECT_ROOT, load_config
from src.evaluation import cross_validate_pipeline, make_development_folds


class EvaluationProtocolTests(unittest.TestCase):
    def test_development_boundary_remains_strict(self):
        frame = pd.DataFrame({"ID": [f"{i:04d}" for i in range(400)],
                              "purchase_date": pd.date_range("2020-01-01", periods=400)})
        dates = frame.purchase_date
        notebook, _ = make_development_folds(dates, pd.Series(True, index=frame.index),
                                             {"period_starts": [.8], "gap_days": 90})
        strict, _ = next(iter(notebook.values()))
        boundary = dates.iloc[320] - pd.Timedelta(days=90)
        self.assertFalse(strict.loc[dates.eq(boundary)].any())
        self.assertTrue(strict.loc[dates.eq(boundary - pd.Timedelta(days=1))].any())

    def test_each_fold_refits_and_returns_original_scale_unpooled_predictions(self):
        x = pd.DataFrame({"x": np.arange(12, dtype=float)})
        y = pd.Series(np.expm1(1 + .2 * x.x))
        splits = [(np.arange(4), np.arange(4, 7)), (np.arange(7), np.arange(7, 12))]
        pipeline = LinearRegression()
        rows, outputs = cross_validate_pipeline(pipeline, x, y, splits, "Regression",
                                                 metrics=("mae", "rmse"), log_target=True)
        self.assertFalse(hasattr(pipeline, "coef_"))
        self.assertEqual([len(actual) for actual, _ in outputs], [3, 5])
        for actual, predicted in outputs:
            np.testing.assert_allclose(actual, predicted, rtol=1e-12, atol=1e-12)
        self.assertTrue(all(row["rmse"] < 1e-10 for row in rows))

    def test_direct_regression_is_not_implicitly_clipped(self):
        x = pd.DataFrame({"x": [0., 1., 2., 3.]})
        y = pd.Series([2., 1., 0., -1.])
        _, outputs = cross_validate_pipeline(LinearRegression(), x, y, [([0, 1], [2, 3])],
                                              "Regression", metrics=("mae",))
        self.assertLess(outputs[0][1][-1], 0)


class SavedPredictionIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = TemporaryDirectory(prefix="etai-refactor-")
        cls.addClassCleanup(cls.directory.cleanup)
        cls.root = Path(cls.directory.name)
        cls.config = load_config(PROJECT_ROOT / "config.yaml")
        for section in ("cleaning", "feature_engineering", "outputs"):
            for key, value in cls.config[section].items():
                if key.endswith("_path") or section == "outputs":
                    cls.config[section][key] = str(cls.root / value)
        cls.path = cls.root / "config.yaml"
        cls.path.write_text(yaml.safe_dump(cls.config), encoding="utf-8")
        with redirect_stdout(io.StringIO()):
            terminal.train_selected_models(cls.path)

    def test_batch_and_single_predictions_agree_without_any_fit(self):
        config = self.config
        classifier = terminal._load_artifact(config, "Classification")
        regressor = terminal._load_artifact(config, "Regression")
        raw_test = pd.read_csv(PROJECT_ROOT / config["data"]["batch_path"],
                               dtype={"ID": "string", "customer_id": "string"})
        single_path = self.root / "purchase.json"
        single_path.write_text(json.dumps(raw_test.iloc[0].dropna().to_dict()), encoding="utf-8")
        with patch("sklearn.pipeline.Pipeline.fit", side_effect=AssertionError("Prediction retrained")):
            with redirect_stdout(io.StringIO()):
                terminal.predict_batch(self.path)
                single = terminal.predict_one(self.path, single_path)
        featured = terminal._read_feature_file(Path(config["feature_engineering"]["test_output_path"]), config)
        inputs = terminal._model_inputs(featured, classifier)
        probabilities = classifier["pipeline"].predict_proba(inputs)[:, 1]
        expected = pd.read_csv(config["outputs"]["expected_spending_csv"], dtype={"ID": "string"})
        submission = pd.read_csv(config["outputs"]["kaggle_csv"], dtype={"ID": "string"})
        spending = pd.read_csv(config["outputs"]["spending_csv"], dtype={"ID": "string"})
        self.assertEqual(submission.ID.tolist(), raw_test.ID.tolist())
        self.assertEqual(list(submission.columns), ["ID", "repeat_purchase_90d"])
        decisions = probabilities >= classifier["threshold"]
        self.assertEqual(spending.ID.tolist(), submission.loc[decisions, "ID"].tolist())
        self.assertAlmostEqual(single["repeat_purchase_probability"], probabilities[0], places=12)
        np.testing.assert_allclose(expected.expected_spend_next_90d,
                                   expected.repeat_purchase_probability * expected.spend_next_90d_if_returning)
        self.assertEqual(classifier["threshold"], config["modeling"]["selected"]["Classification"]["threshold"])
        np.testing.assert_array_equal(submission.repeat_purchase_90d, decisions.astype(int))
        self.assertEqual(regressor["selected_model"], config["modeling"]["selected"]["Regression"])

    def test_saved_artifacts_reject_changed_scientific_configuration(self):
        changed = load_config(self.path)
        changed["modeling"]["selected"]["Classification"]["threshold"] = .5
        with self.assertRaisesRegex(ValueError, "modeling configuration differs"):
            terminal._load_artifact(changed, "Classification")


if __name__ == "__main__":
    unittest.main()
