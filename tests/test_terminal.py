import unittest

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.modeling import _make_pipeline
from src.modeling import build_selected_model
from src.terminal import PROJECT_ROOT, load_config, make_batch_outputs


class TerminalPredictionTests(unittest.TestCase):
    def test_retained_extra_trees_contract(self):
        config = load_config(PROJECT_ROOT / "config.yaml")
        frame = pd.read_csv(PROJECT_ROOT / config["cleaning"]["train_output_path"], nrows=4)
        inputs, model = build_selected_model(frame, "Regression", config)
        self.assertEqual(config["modeling"]["selected"]["Regression"], {
            "model": "Extra Trees", "features": "Pace and regularity",
            "parameters": {"model__max_features": 1.0, "model__min_samples_leaf": 5}})
        self.assertEqual(list(inputs), config["modeling"]["baseline_features"] +
                         ["relative_gap_variability", "prior_spend_per_tenure_day", "has_gap_history"])
        parameters = model.get_params()
        self.assertEqual(parameters["model__n_estimators"], 100)
        self.assertEqual(parameters["model__random_state"], 42)
        self.assertEqual(parameters["model__min_samples_leaf"], 5)
        self.assertEqual(parameters["model__max_features"], 1.0)

    def test_selected_model_inputs_exclude_identity_and_dates(self) -> None:
        config = load_config(PROJECT_ROOT / "config.yaml")
        purchases = pd.read_csv(PROJECT_ROOT / config["cleaning"]["train_output_path"], nrows=4)
        inputs, _ = build_selected_model(purchases, "Classification", config)
        self.assertEqual(inputs.shape[1], 69)
        self.assertFalse(inputs.select_dtypes(exclude="number").empty)
        self.assertNotIn("repeat_purchase_90d", inputs)
        self.assertNotIn("spend_next_90d", inputs)
        self.assertNotIn("customer_id", inputs.columns)
        self.assertNotIn("purchase_date", inputs.columns)

    def test_retained_classifier_contract_for_customer_geography(self):
        config = load_config(PROJECT_ROOT / "config.yaml")
        frame = pd.read_csv(PROJECT_ROOT / config["cleaning"]["train_output_path"], nrows=20)
        columns = config["cleaning"]["customer_geographic_columns"]
        plain = frame.drop(columns=columns, errors="ignore")
        enriched = plain.assign(**{col: "example" for col in columns})
        expected, _ = build_selected_model(plain, "Classification", config)
        actual, _ = build_selected_model(enriched, "Classification", config)
        self.assertNotIn("postal_area", expected)
        self.assertIn("postal_area", actual)
        regression_expected, _ = build_selected_model(plain, "Regression", config)
        regression_actual, _ = build_selected_model(enriched, "Regression", config)
        pd.testing.assert_frame_equal(regression_actual, regression_expected, check_exact=True)

    def test_model_inputs_normalize_nullable_missing_values(self) -> None:
        from unittest.mock import patch
        from src import terminal

        model_frame = pd.DataFrame(
            {
                "amount": pd.Series([pd.NA], dtype=object),
                "category": pd.Series([pd.NA], dtype=object),
            }
        )
        artifact = {
            "task": "Classification",
            "project_config": {},
            "input_columns": ["amount", "category"],
            "numeric_columns": ["amount"],
            "categorical_columns": ["category"],
        }
        pipeline = _make_pipeline(
            ["amount"],
            ["category"],
            1,
            LogisticRegression(),
            numeric_scaler="StandardScaler",
            seed=42,
        )
        pipeline.fit(
            pd.DataFrame(
                {
                    "amount": [1.0, 2.0, 3.0, 4.0],
                    "category": ["a", "b", "a", "b"],
                }
            ),
            [0, 1, 0, 1],
        )

        with patch.object(
            terminal,
            "build_selected_features",
            return_value=model_frame,
        ), patch.object(terminal, "build_selected_model", side_effect=AssertionError("Inference constructed an estimator")):
            inputs = terminal._model_inputs(pd.DataFrame([{}]), artifact)

        self.assertTrue(np.isnan(inputs.loc[0, "amount"]))
        self.assertTrue(np.isnan(inputs.loc[0, "category"]))
        self.assertTrue(np.isfinite(pipeline.predict_proba(inputs)).all())

    def test_predict_one_returns_decision_and_expected_spend(self) -> None:
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from src import terminal

        config = load_config(PROJECT_ROOT / "config.yaml")
        for probability, decision in ((0.8, "yes"), (0.2, "no")):
            with self.subTest(decision=decision), TemporaryDirectory() as directory:
                input_path = Path(directory) / "purchase.json"
                input_path.write_text("{}", encoding="utf-8")
                artifacts = [
                    {"pipeline": object(), "threshold": 0.41},
                    {"pipeline": object()},
                ]
                with (
                    patch.object(terminal, "load_config", return_value=config),
                    patch.object(
                        terminal, "_load_artifact", side_effect=artifacts
                    ),
                    patch.object(
                        terminal,
                        "_read_single_purchase",
                        return_value=pd.DataFrame([{"ID": "purchase-1"}]),
                    ),
                    patch.object(
                        terminal,
                        "_model_inputs",
                        return_value=pd.DataFrame([{"feature": 1.0}]),
                    ),
                    patch.object(
                        terminal,
                        "_probabilities",
                        return_value=np.array([probability]),
                    ),
                    patch.object(
                        terminal,
                        "_spending_predictions",
                        return_value=np.array([100.0]),
                    ),
                ):
                    result = terminal.predict_one(
                        PROJECT_ROOT / "config.yaml", input_path
                    )

                self.assertEqual(result["repeat_purchase_decision"], decision)
                self.assertEqual(
                    result["repeat_purchase_90d"], int(decision == "yes")
                )
                self.assertAlmostEqual(
                    result["expected_spend_next_90d"], probability * 100.0
                )

    def test_batch_outputs_use_inclusive_threshold_and_only_returners_for_spend(self) -> None:
        test = pd.DataFrame({"ID": ["a", "b", "c"]})

        submission, spending = make_batch_outputs(
            test,
            np.array([0.409, 0.41, 0.9]),
            0.41,
            np.array([50.0, 125.0]),
            id_column="ID",
            classification_target="repeat_purchase_90d",
            regression_target="spend_next_90d",
        )

        self.assertEqual(len(submission), len(test))
        self.assertEqual(
            submission["repeat_purchase_90d"].tolist(),
            [0, 1, 1],
        )
        self.assertEqual(spending["ID"].tolist(), ["b", "c"])
        self.assertEqual(spending["spend_next_90d"].tolist(), [50.0, 125.0])

    def test_batch_output_rejects_misaligned_spending_predictions(self) -> None:
        test = pd.DataFrame({"ID": ["a", "b"]})

        with self.assertRaisesRegex(ValueError, "do not match predicted returners"):
            make_batch_outputs(
                test,
                np.array([0.41, 0.9]),
                0.41,
                np.array([50.0]),
                id_column="ID",
                classification_target="repeat_purchase_90d",
                regression_target="spend_next_90d",
            )

    def test_batch_outputs_allow_no_predicted_returners(self) -> None:
        test = pd.DataFrame({"ID": ["a", "b"]})

        submission, spending = make_batch_outputs(
            test,
            np.array([0.1, 0.4]),
            0.41,
            np.array([], dtype=float),
            id_column="ID",
            classification_target="repeat_purchase_90d",
            regression_target="spend_next_90d",
        )

        self.assertEqual(submission["repeat_purchase_90d"].tolist(), [0, 0])
        self.assertEqual(
            list(spending.columns),
            ["ID", "repeat_purchase_90d", "spend_next_90d"],
        )
        self.assertTrue(spending.empty)

    def test_expected_spend_includes_below_threshold_rows(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import Mock, patch
        from src import terminal

        with TemporaryDirectory() as directory:
            root = Path(directory)
            config = terminal.load_config(terminal.PROJECT_ROOT / "config.yaml")
            config["outputs"] = {}
            config["data"]["sample_submission_path"] = str(root / "sample.csv")
            (root / "sample.csv").write_text("ID,repeat_purchase_90d\n")
            frame = pd.DataFrame({"ID": ["a", "b"]})
            classifier, regressor = Mock(), Mock()
            classifier.predict_proba.return_value = [[.8, .2], [.4, .6]]
            regressor.predict.return_value = [50., 200.]
            artifacts = [{"pipeline": classifier, "threshold": .41}, {"pipeline": regressor}]
            with (
                patch.object(terminal, "PROJECT_ROOT", root),
                patch.object(terminal, "load_config", return_value=config),
                patch.object(terminal, "_load_artifact", side_effect=artifacts),
                patch.object(terminal, "_prepare_csvs", return_value=(None, frame)),
                patch.object(terminal, "_model_inputs", return_value=frame),
            ):
                _, spending = terminal.predict_batch(root / "config.yaml")
            expected = pd.read_csv(root / "outputs/expected_spending.csv")
            self.assertEqual(expected.ID.tolist(), ["a", "b"])
            self.assertEqual(expected.expected_spend_next_90d.tolist(), [10., 120.])
            self.assertEqual(pd.read_csv(spending).spend_next_90d.tolist(), [200.])
