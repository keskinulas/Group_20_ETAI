import unittest

import pandas as pd

from src.geography_comparison import historical_mean


class GeographyTests(unittest.TestCase):
    def setUp(self):
        self.history = pd.DataFrame({
            "purchase_date": pd.to_datetime(["2024-01-02", "2024-01-01", "2024-01-01"]),
            "area": ["A", "A", "B"],
            "target": [999., 10., 30.],
        })
        self.rows = pd.DataFrame({
            "purchase_date": pd.to_datetime(["2024-03-30", "2024-03-31", "2024-03-31"]),
            "area": ["A", "A", "unseen"],
        }, index=[8, 2, 4])

    def test_exact_cutoff_smoothing_and_unseen_area(self):
        values = historical_mean(self.history, self.rows, "target", "area", smoothing=1)
        self.assertTrue(pd.isna(values.loc[8]))
        self.assertEqual(values.loc[2], 15.)
        self.assertEqual(values.loc[4], 20.)

    def test_recent_and_validation_targets_are_inaccessible(self):
        before = historical_mean(self.history, self.rows, "target", "area")
        self.history.loc[0, "target"] = -100.
        self.rows["target"] = 400.
        after = historical_mean(self.history, self.rows, "target", "area")
        pd.testing.assert_series_equal(before, after)

    def test_transformer_ignores_neighbors_and_handles_missing_dates(self):
        from src.geography import GeographyFeatures

        history = self.history.rename(columns={"area": "municipality"})
        history["commercial_region"] = "R"
        history["spend_90d"] = [900., 100., 300.]
        geo = GeographyFeatures(smoothing=1).fit(history, [1, 0, 1])
        rows = self.rows.rename(columns={"area": "municipality"})
        rows["commercial_region"] = "R"
        rows["spend_90d"] = [1000., 100., 20.]
        rows.loc[4, "purchase_date"] = pd.NaT
        batch = geo.transform(rows)
        pd.testing.assert_frame_equal(batch.loc[[2]], geo.transform(rows.loc[[2]]))
        self.assertAlmostEqual(batch.loc[2, "relative_spend"], .5)
        self.assertAlmostEqual(batch.loc[2, "municipality_mean"], .25)
        self.assertTrue(batch.loc[4, geo.columns].isna().all())
        self.assertNotIn("purchase_date", batch)
