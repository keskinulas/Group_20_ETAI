import unittest

import numpy as np
import pandas as pd

from src.terminal import make_batch_outputs


class TerminalPredictionTests(unittest.TestCase):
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
