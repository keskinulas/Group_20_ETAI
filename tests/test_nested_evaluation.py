import unittest

import numpy as np
import pandas as pd
import yaml

from src.data import PROJECT_ROOT
from src.nested_evaluation import choose_threshold, evaluate_task, nested_splits


class NestedEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.config = yaml.safe_load((PROJECT_ROOT / "config.yaml").read_text())
        self.frame = pd.DataFrame({
            "ID": np.arange(2000),
            "purchase_date": pd.date_range("2015-01-01", periods=2000),
        })

    def test_both_gaps_and_final_isolation(self):
        splits = list(nested_splits(self.frame.sample(frac=1, random_state=1), self.config))
        self.assertEqual(len(splits), 5)
        cutoff = self.frame.purchase_date.iloc[1600]
        gap = pd.Timedelta(days=90)
        for train, inner, valid, final in splits:
            self.assertLessEqual(train.purchase_date.max() + gap, valid.purchase_date.min())
            self.assertEqual(len(inner), 3)
            for fold in inner:
                a = train.iloc[fold.training_indices]
                b = train.iloc[fold.validation_indices]
                self.assertLessEqual(a.purchase_date.max() + gap, b.purchase_date.min())
                self.assertLessEqual(b.purchase_date.max() + gap, valid.purchase_date.min())
            if final:
                self.assertEqual(valid.purchase_date.min(), cutoff)
                self.assertEqual(len(valid), 400)
            else:
                self.assertLessEqual(valid.purchase_date.max() + gap, cutoff)
        self.assertTrue(splits[-1][-1])

    def test_short_gap_rejected(self):
        self.config["modeling"]["gap_days"] = 89
        with self.assertRaises(ValueError):
            next(nested_splits(self.frame, self.config))

    def test_threshold_uses_fold_predictions(self):
        scores = [(np.array([0, 1, 1]), np.array([.45, .6, .7]))]
        self.assertEqual(choose_threshold(scores, [.41, .5, .8]), .5)

    def test_outer_labels_do_not_select_classifier(self):
        data = pd.read_csv(PROJECT_ROOT / self.config["cleaning"]["train_output_path"])
        self.config["modeling"]["candidates"]["Classification"] = ["Logistic Regression"]
        train, inner, valid, _ = next(nested_splits(data, self.config))
        original = evaluate_task(train, inner, valid, "Classification", self.config)
        flipped = valid.copy()
        flipped["repeat_purchase_90d"] = 1 - flipped["repeat_purchase_90d"]
        changed = evaluate_task(train, inner, flipped, "Classification", self.config)
        self.assertNotEqual(original.pop("metrics"), changed.pop("metrics"))
        self.assertEqual(original, changed)

    def test_outer_spend_does_not_select_regressor(self):
        data = pd.read_csv(PROJECT_ROOT / self.config["cleaning"]["train_output_path"])
        settings = self.config["modeling"]
        settings["candidates"]["Regression"] = ["Extra Trees"]
        settings["parameters"]["Extra Trees"]["n_estimators"] = 5
        train, inner, valid, _ = next(nested_splits(data, self.config))
        original = evaluate_task(train, inner, valid, "Regression", self.config)
        shifted = valid.copy()
        shifted["spend_next_90d"] += 10000
        changed = evaluate_task(train, inner, shifted, "Regression", self.config)
        self.assertNotEqual(original.pop("metrics"), changed.pop("metrics"))
        self.assertEqual(original, changed)
        eligible = valid.repeat_purchase_90d.eq(1) & valid.spend_next_90d.notna()
        self.assertEqual(original["validation_rows"], eligible.sum())
