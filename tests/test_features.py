import unittest

import numpy as np
import pandas as pd

from src.features import build_feature_matrix, build_selected_features, engineer_features
from src.data import PROJECT_ROOT, load_config
from src.preprocessing import clean_dataset, merge_with_clientes


class FeatureEngineeringTests(unittest.TestCase):
    def test_renamed_targets_never_enter_selected_feature_views(self):
        config = load_config(PROJECT_ROOT / "config.yaml")
        frame = pd.read_csv(PROJECT_ROOT / config["cleaning"]["train_output_path"], nrows=4)
        frame = frame.rename(columns={"repeat_purchase_90d": "future_return", "spend_next_90d": "future_amount"})
        config["data"].update(classification_target="future_return", regression_target="future_amount")
        for task, view in (("Classification", "All ratios"), ("Classification", "All engineered"),
                           ("Regression", "Pace and regularity")):
            with self.subTest(task=task, view=view):
                config["modeling"]["selected"][task]["features"] = view
                inputs = build_selected_features(frame, task, config)
                self.assertTrue({"future_return", "future_amount"}.isdisjoint(inputs.columns))

    def test_target_in_configured_baseline_is_rejected(self):
        config = load_config(PROJECT_ROOT / "config.yaml")
        frame = pd.read_csv(PROJECT_ROOT / config["cleaning"]["train_output_path"], nrows=4)
        config["modeling"]["selected"]["Classification"]["features"] = "All ratios"
        config["modeling"]["baseline_features"].append(config["data"]["regression_target"])
        with self.assertRaisesRegex(ValueError, "targets cannot"):
            build_selected_features(frame, "Classification", config)

    def test_ratio_features_preserve_missing_values_and_clip_denominators(self) -> None:
        frame = pd.DataFrame(
            {
                "spend_90d": [90.0, None, 90.0],
                "spend_365d": [300.0, 100.0, 0.0],
                "purchase_count_90d": [9.0, 1.0, 1.0],
                "purchase_count_365d": [30.0, 10.0, 0.0],
                "prior_mean_gap_days": [30.0, None, 0.0],
                "days_since_previous_purchase": [60.0, 5.0, 0.0],
                "prior_std_gap_days": [10.0, None, 0.0],
            }
        )

        featured = engineer_features(frame)

        self.assertEqual(featured.loc[0, "spend_90d_share_of_365d"], 90.0 / 300.0)
        self.assertEqual(
            featured.loc[0, "purchase_count_90d_share_of_365d"], 9.0 / 30.0
        )
        self.assertEqual(featured.loc[2, "spend_90d_share_of_365d"], 90.0)
        self.assertTrue(pd.isna(featured.loc[1, "spend_90d_share_of_365d"]))
        self.assertTrue(pd.isna(featured.loc[1, "relative_recency_ratio"]))
        self.assertEqual(featured["has_gap_history"].tolist(), [1, 0, 1])

    def test_nonpositive_cost_does_not_create_an_order_margin(self) -> None:
        featured = engineer_features(
            pd.DataFrame(
                {
                    "Total Liquido": [100.0, 100.0, 100.0],
                    "Custo": [-1.0, 0.0, 10.0],
                }
            )
        )

        self.assertTrue(pd.isna(featured.loc[0, "order_margin"]))
        self.assertTrue(pd.isna(featured.loc[1, "order_margin"]))
        self.assertEqual(featured.loc[2, "order_margin"], 0.9)

    def test_calendar_and_historical_features_are_row_wise(self) -> None:
        frame = pd.DataFrame(
            {
                "purchase_date": ["2024-01-01", "2024-04-15", None],
                "prior_max_purchase_value": [200.0, 400.0, 100.0],
                "prior_min_purchase_value": [50.0, 100.0, 25.0],
                "prior_mean_purchase_value": [100.0, 200.0, 50.0],
                "prior_std_purchase_value": [30.0, 60.0, 10.0],
                "Total Liquido": [150.0, 300.0, 75.0],
            }
        )

        featured = engineer_features(frame)

        self.assertTrue(np.isclose(featured.loc[0, "month_sin"], 0.5))
        self.assertTrue(np.isclose(featured.loc[0, "month_cos"], np.sqrt(3) / 2))
        self.assertTrue(np.isclose(featured.loc[0, "dow_sin"], 0.0))
        self.assertTrue(np.isclose(featured.loc[0, "dow_cos"], 1.0))
        self.assertTrue(np.isclose(featured.loc[1, "month_sin"], np.sqrt(3) / 2))
        self.assertTrue(np.isclose(featured.loc[1, "month_cos"], -0.5))
        self.assertTrue(pd.isna(featured.loc[2, "month_sin"]))
        self.assertTrue(pd.isna(featured.loc[2, "dow_cos"]))
        self.assertEqual(featured.loc[1, "historical_ticket_range"], 300.0)
        self.assertEqual(featured.loc[0, "liquido_vs_historical_max"], 150.0 / 200.0)

    def test_feature_matrix_excludes_ids_noise_dates_and_targets(self) -> None:
        frame = pd.DataFrame(
            {
                "ID": ["1"],
                "customer_id": ["100"],
                "purchase_date": ["2024-01-01"],
                "random_noise": [0.1],
                "repeat_purchase_90d": [1],
                "spend_next_90d": [25.0],
                "spend_90d": [100.0],
            }
        )

        matrix = build_feature_matrix(frame)
        excluded = {
            "ID",
            "customer_id",
            "purchase_date",
            "random_noise",
            "repeat_purchase_90d",
            "spend_next_90d",
        }

        self.assertTrue(excluded.isdisjoint(matrix.columns))
        self.assertIn("month_sin", matrix.columns)
        self.assertIn("month_cos", matrix.columns)
        self.assertIn("dow_sin", matrix.columns)
        self.assertIn("dow_cos", matrix.columns)


class CleaningProtocolTests(unittest.TestCase):
    def test_negative_gap_day_values_become_missing(self) -> None:
        frame = pd.DataFrame(
            {
                "days_since_previous_purchase": ["-4", "20"],
                "prior_mean_gap_days": ["-10", "30"],
                "prior_std_gap_days": ["-2", "5"],
            }
        )
        config = {
            "placeholder_tokens": [""],
            "numeric_text_columns": [
                "days_since_previous_purchase",
                "prior_mean_gap_days",
                "prior_std_gap_days",
            ],
            "categorical_columns": [],
            "canonical_categories": {},
            "validity_rules": {},
            "redundant_columns": [],
        }

        cleaned = clean_dataset(frame, config)

        self.assertTrue(cleaned.iloc[0].isna().all())
        self.assertEqual(cleaned.loc[1].tolist(), [20.0, 30.0, 5.0])

    def test_customer_merge_deduplicates_and_preserves_split_rows(self) -> None:
        split = pd.DataFrame(
            {
                "customer_id": ["1", "2", "3"],
                "municipality": ["A", "B", "C"],
            }
        )
        clientes = pd.DataFrame(
            {
                "customer_id": ["1", "1", "2"],
                "municipality": ["Client A", "Client A", "Client B"],
            }
        )

        merged = merge_with_clientes(split, clientes)

        self.assertEqual(len(merged), len(split))
        self.assertIn("municipality_cli", merged.columns)
        self.assertTrue(merged["municipality_cli"].isna().sum() == 1)

    def test_applies_historical_and_temporal_row_rules(self) -> None:
        frame = pd.DataFrame(
            {
                "prior_mean_purchase_value": [-10.0, 500.0],
                "prior_max_purchase_value": [20.0, 100.0],
                "prior_total_spend": [100.0, 200.0],
                "prior_purchase_count": [10.0, 2.0],
                "days_since_previous_purchase": [-4.0, 20.0],
                "spend_365d": [100.0, -1.0],
                "spend_180d": [50.0, 200.0],
            }
        )
        config = {
            "placeholder_tokens": [""],
            "numeric_text_columns": [],
            "categorical_columns": [],
            "canonical_categories": {},
            "validity_rules": {},
            "redundant_columns": [],
        }

        cleaned = clean_dataset(frame, config)

        self.assertEqual(cleaned.loc[0, "prior_mean_purchase_value"], 10.0)
        self.assertTrue(pd.isna(cleaned.loc[0, "days_since_previous_purchase"]))
        self.assertTrue(pd.isna(cleaned.loc[1, "spend_365d"]))


if __name__ == "__main__":
    unittest.main()
