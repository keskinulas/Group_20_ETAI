"""Behavioral checks for the reduced assessment workflow."""
from copy import deepcopy
import tempfile
from pathlib import Path
import unittest
import numpy as np
import pandas as pd
import yaml

from src.data import PROJECT_ROOT, load_config
from src.evaluation import _assert_group_separation
from src.experiments import classifier_gate, run_customer_sensitivity


class ClassifierAdoptionTests(unittest.TestCase):
    def setUp(self):
        self.reference = {p: {"mean": {"f1": .75, "roc_auc": .8},
                              "folds": [{"f1": .75}, {"f1": .75}, {"f1": .75}]}
                          for p in ("temporal", "customer_grouped")}

    def test_equal_or_better_candidate_passes(self):
        candidate = deepcopy(self.reference)
        candidate["temporal"]["mean"]["f1"] += .01
        self.assertTrue(classifier_gate(self.reference, candidate)["adopt_numeric"])

    def test_temporal_mean_loss_rejects_candidate(self):
        for metric in ("f1", "roc_auc"):
            candidate = deepcopy(self.reference)
            candidate["temporal"]["mean"][metric] -= .006
            self.assertFalse(classifier_gate(self.reference, candidate)["adopt_numeric"])

    def test_customer_loss_rejects_even_when_temporal_improves(self):
        candidate = deepcopy(self.reference)
        candidate["temporal"]["mean"]["f1"] += .01
        candidate["customer_grouped"]["mean"]["f1"] -= .0062
        report = classifier_gate(self.reference, candidate)
        self.assertTrue(report["checks"]["temporal_f1"]["passed"])
        self.assertFalse(report["adopt_numeric"])

    def test_single_bad_period_cannot_be_hidden_by_mean(self):
        candidate = deepcopy(self.reference)
        candidate["temporal"]["folds"][1]["f1"] -= .021
        self.assertFalse(classifier_gate(self.reference, candidate)["adopt_numeric"])

    def test_missing_periods_and_negative_margins_rejected(self):
        candidate = deepcopy(self.reference)
        candidate["temporal"]["folds"].pop()
        with self.assertRaises(ValueError):
            classifier_gate(self.reference, candidate)
        with self.assertRaises(ValueError):
            classifier_gate(self.reference, self.reference, max_mean_loss=-.1)


class CustomerSensitivityTests(unittest.TestCase):
    def test_group_leakage_fails_before_fit(self):
        with self.assertRaisesRegex(RuntimeError, "Group leakage"):
            _assert_group_separation(pd.Series(["a", "b", "a"]), [0, 1], [2], 1)

    def test_retained_pair_runs_without_scaler_grid(self):
        config = load_config(PROJECT_ROOT / "config.yaml")
        rows = []
        for i in range(60):
            row = {name: float(i + 1) for name in (
                "prior_purchase_count", "prior_total_spend", "Total Liquido", "Total Bruto",
                "prior_mean_gap_days", "prior_std_gap_days", "purchase_count_90d", "purchase_count_365d",
                "spend_90d", "spend_180d", "Total a Pagar", "N_ Detalhes", "customer_tenure_days",
                "days_since_previous_purchase", "prior_mean_purchase_value")}
            row.update(ID=str(i), customer_id=str(i // 2), purchase_date=str(pd.Timestamp("2020-01-01") + pd.Timedelta(days=15*i)),
                       repeat_purchase_90d=(i // 2) % 2, spend_next_90d=float(100+i) if (i // 2) % 2 else np.nan)
            rows.append(row)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pd.DataFrame(rows).to_csv(root / "train.csv", index=False)
            config["cleaning"]["train_output_path"] = str(root / "train.csv")
            config["evaluation"]["report_path"] = str(root / "sensitivity.json")
            path = root / "config.yaml"
            path.write_text(yaml.safe_dump(config), encoding="utf-8")
            report = run_customer_sensitivity(path)
            self.assertEqual(set(report["results"]), {"Classification", "Regression"})
            for task, result in report["results"].items():
                self.assertEqual(result["model"], config["modeling"]["selected"][task])
                self.assertEqual(len(result["folds"]), 5)
            self.assertTrue((root / "sensitivity.metadata.json").exists())
            self.assertTrue((root / "sensitivity.md").exists())


if __name__ == "__main__":
    unittest.main()
