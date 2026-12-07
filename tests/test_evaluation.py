import tempfile
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import yaml

import src.evaluation
from src.features import RATIO_FEATURE_COLUMNS
from src.evaluation import run_grouped_evaluation


class GroupedEvaluationTests(unittest.TestCase):
    def test_runs_both_cv_regimes_and_reports_all_scalers(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            processed = root / "data" / "processed"
            processed.mkdir(parents=True)

            training_rows = []
            for customer_number in range(30):
                label = customer_number % 2
                for transaction in range(2):
                    row = {
                        "ID": f"{customer_number}-{transaction}",
                        "customer_id": f"customer-{customer_number}",
                        "purchase_date": "2025-01-01",
                        "random_noise": -0.5,
                        "numeric_history": (
                            float(customer_number + transaction)
                            if transaction == 0
                            else None
                        ),
                        "payment_type": (
                            "card" if customer_number % 3 else "cash"
                        ),
                        "repeat_purchase_90d": label,
                        "spend_next_90d": (
                            float(25 + customer_number + transaction)
                            if label
                            else None
                        ),
                    }
                    for ratio_index, ratio_column in enumerate(
                        RATIO_FEATURE_COLUMNS
                    ):
                        row[ratio_column] = float(
                            customer_number + transaction + ratio_index
                        )
                    training_rows.append(row)
            train = pd.DataFrame(training_rows)
            train.to_csv(processed / "train_features.csv", index=False)
            pd.DataFrame(
                {
                    "ID": ["test-1", "test-2"],
                    "customer_id": ["new-customer-1", "new-customer-2"],
                    "purchase_date": ["2025-02-01", "2025-02-02"],
                    "random_noise": [0.2, -0.1],
                    "numeric_history": [15.0, None],
                    "payment_type": ["unseen-payment", "card"],
                    **{
                        ratio_column: [float(index + 1), float(index + 2)]
                        for index, ratio_column in enumerate(RATIO_FEATURE_COLUMNS)
                    },
                }
            ).to_csv(processed / "test_features.csv", index=False)

            config = {
                "seed": 42,
                "data": {
                    "id_column": "ID",
                    "customer_id_column": "customer_id",
                    "date_column": "purchase_date",
                    "classification_target": "repeat_purchase_90d",
                    "regression_target": "spend_next_90d",
                },
                "feature_engineering": {
                    "train_output_path": "data/processed/train_features.csv",
                    "test_output_path": "data/processed/test_features.csv",
                },
                "evaluation": {
                    "folds": 5,
                    "one_hot_min_frequency": 2,
                    "report_path": "reports/results.md",
                },
            }
            config_path = root / "config.yaml"
            config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message=r"n_quantiles \(500\) is greater than the total number of samples",
                    category=UserWarning,
                )
                with patch.object(src.evaluation, "PROJECT_ROOT", root):
                    report_path = run_grouped_evaluation(config_path)

            report = report_path.read_text(encoding="utf-8")
            self.assertIn("KFold(n_splits=5, shuffle=True, random_state=42)", report)
            self.assertIn("GroupKFold", report)
            self.assertIn("Average Precision", report)
            self.assertIn("RMSE", report)
            self.assertIn("`payment_type`: 1", report)
            self.assertIn("Composizione dei fold di regressione", report)
            self.assertIn("RobustScaler", report)
            self.assertIn("PowerTransformer", report)
            self.assertIn("QuantileTransformer", report)
            self.assertIn("Arcsinh + StandardScaler", report)
            self.assertIn("StandardScaler", report)
            self.assertIn("20 combinazioni modello-scaler", report)
            self.assertIn("tutte le feature (21)", report)
            self.assertIn("feature base senza ratio (2)", report)
            self.assertIn("soli ratio (19)", report)
            self.assertIn("30", report)
            ablation_classification = report.split(
                "### Classificazione\n",
                1,
            )[1].split("### Regressione\n", 1)[0]
            ablation_regression = report.split(
                "### Regressione\n",
                1,
            )[1].split("### Composizione dei fold", 1)[0]
            for section in (ablation_classification, ablation_regression):
                result_rows = [
                    row
                    for row in section.splitlines()
                    if row.startswith("| Full |")
                    or row.startswith("| Base (no ratios) |")
                    or row.startswith("| Ratios only |")
                ]
                self.assertEqual(len(result_rows), 12)
            classification_rows = report.split("## Classificazione:", 1)[1].split(
                "## Regressione:",
                1,
            )[0]
            regression_rows = report.split("## Regressione:", 1)[1].split(
                "### Composizione dei fold",
                1,
            )[0]
            self.assertEqual(
                sum(
                    row.startswith("| KFold |") or row.startswith("| GroupKFold |")
                    for row in classification_rows.splitlines()
                ),
                20,
            )
            self.assertEqual(
                sum(
                    row.startswith("| KFold |") or row.startswith("| GroupKFold |")
                    for row in regression_rows.splitlines()
                ),
                20,
            )


if __name__ == "__main__":
    unittest.main()
