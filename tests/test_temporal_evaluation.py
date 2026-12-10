import unittest

import numpy as np
import pandas as pd

from src.temporal_evaluation import (
    _observed_target_indices,
    make_temporal_folds,
)


class TemporalEvaluationTests(unittest.TestCase):
    def test_expanding_folds_respect_chronology_gap_and_id_tiebreak(self) -> None:
        frame = pd.DataFrame(
            {
                "ID": [f"{index:04d}" for index in range(400)],
                "purchase_date": pd.date_range("2024-01-01", periods=400),
            }
        )
        frame = pd.concat(
            [
                frame,
                pd.DataFrame(
                    {
                        "ID": ["z-last", "a-first"],
                        "purchase_date": [frame.loc[399, "purchase_date"]] * 2,
                    }
                ),
            ],
            ignore_index=True,
        ).sample(frac=1, random_state=17)

        ordered, folds = make_temporal_folds(
            frame,
            date_column="purchase_date",
            id_column="ID",
            folds=5,
            gap_days=90,
            validation_fraction=0.5,
        )

        self.assertEqual(len(folds), 5)
        self.assertEqual(
            ordered.loc[ordered["purchase_date"].eq(frame["purchase_date"].max()), "ID"].tolist(),
            ["0399", "a-first", "z-last"],
        )
        validation_indices = np.concatenate(
            [fold.validation_indices for fold in folds]
        )
        self.assertEqual(validation_indices.tolist(), list(range(len(ordered) // 2, len(ordered))))
        for fold in folds:
            self.assertLess(
                ordered.loc[fold.training_indices, "purchase_date"].max(),
                ordered.loc[fold.validation_indices, "purchase_date"].min(),
            )
            self.assertLessEqual(
                ordered.loc[fold.training_indices, "purchase_date"].max(),
                fold.training_cutoff,
            )
            self.assertEqual(
                fold.training_cutoff,
                fold.validation_start - pd.Timedelta(days=90),
            )

    def test_regression_fold_indices_keep_only_observed_targets(self) -> None:
        target = pd.Series([10.0, np.nan, 0.0, np.nan, 25.0])
        indices = np.array([0, 1, 2, 3, 4])

        observed_indices = _observed_target_indices(target, indices)

        self.assertEqual(observed_indices.tolist(), [0, 2, 4])
        self.assertEqual(target.iloc[observed_indices].tolist(), [10.0, 0.0, 25.0])


if __name__ == "__main__":
    unittest.main()
