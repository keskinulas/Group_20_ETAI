"""The primary temporal protocol, independent of retired diagnostic splitters."""
import unittest
import numpy as np
import pandas as pd
from src.evaluation import make_development_folds


class TemporalEvaluationTests(unittest.TestCase):
    def test_periods_are_disjoint_and_training_excludes_the_90_day_boundary(self):
        dates = pd.Series(pd.date_range("2020-01-01", periods=1000))
        observed = pd.Series(np.arange(1000) % 2 == 0)
        folds, sizes = make_development_folds(dates, observed,
            {"period_starts": [.6, .7, .8], "gap_days": 90})
        seen = pd.Series(False, index=dates.index)
        self.assertEqual(len(folds), 3)
        for (start, (training, validation)), size in zip(folds.items(), sizes):
            cutoff = pd.Timestamp(start) - pd.Timedelta(days=90)
            self.assertTrue((dates[training] < cutoff).all())
            self.assertFalse(training.loc[dates.eq(cutoff)].any())
            self.assertFalse((validation & seen).any())
            self.assertEqual(size["Validation spend"], (validation & observed).sum())
            seen |= validation
        self.assertEqual(int(seen.sum()), 400)


if __name__ == "__main__":
    unittest.main()
