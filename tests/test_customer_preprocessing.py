import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import yaml

import src.data
from src.data import clean_csv_files
from src.preprocessing import preprocess_customer_dataset


class CustomerPreprocessingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = {
            "customer_id_column": "customer_id",
            "customer_columns_to_keep": ["customer_id", "postal_area"],
            "customer_geographic_columns": ["postal_area"],
            "customer_missing_category": "Unknown",
            "customer_location_relationships": [["postal_code", "postal_area"]],
        }

    def test_fills_unique_matches_and_preserves_duplicate_customer_ids(self) -> None:
        frame = pd.DataFrame(
            {
                "customer_id": ["1", "1"],
                "postal_code": ["P1", "P1"],
                "postal_area": ["Area A", None],
            }
        )

        cleaned = preprocess_customer_dataset(frame, self.config)

        self.assertEqual(len(cleaned), 2)
        self.assertEqual(cleaned["postal_area"].tolist(), ["Area A", "Area A"])

    def test_does_not_fill_ambiguous_matches(self) -> None:
        frame = pd.DataFrame(
            {
                "customer_id": ["1", "2", "3"],
                "postal_code": ["P1", "P1", "P1"],
                "postal_area": ["Area A", "Area B", None],
            }
        )

        cleaned = preprocess_customer_dataset(frame, self.config)

        self.assertEqual(cleaned.loc[2, "postal_area"], "Unknown")

    def test_extracts_geographic_codes_and_preserves_unknown(self) -> None:
        frame = pd.DataFrame(
            {
                "customer_id": ["1", "2"],
                "postal_code": ["P1", "P2"],
                "postal_area": [
                    "Postal area PA12: Example description",
                    "Unknown",
                ],
            }
        )

        cleaned = preprocess_customer_dataset(frame, self.config)

        self.assertEqual(cleaned["customer_id"].tolist(), ["1", "2"])
        self.assertEqual(cleaned["postal_area"].tolist(), ["PA12", "Unknown"])

    def test_rejects_missing_relationship_columns(self) -> None:
        frame = pd.DataFrame({"customer_id": ["1"], "postal_area": [None]})

        with self.assertRaisesRegex(ValueError, "postal_code"):
            preprocess_customer_dataset(frame, self.config)

    def test_clean_csv_files_merges_preprocessed_customer_columns(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            (root / "data" / "raw").mkdir(parents=True)

            pd.DataFrame(
                {"ID": ["10"], "customer_id": ["1"]}
            ).to_csv(root / "data" / "raw" / "train.csv", index=False)
            pd.DataFrame(
                {"ID": ["20"], "customer_id": ["1"]}
            ).to_csv(root / "data" / "raw" / "test.csv", index=False)
            pd.DataFrame(
                {
                    "customer_id": ["1"],
                    "postal_area": ["Postal area PA12: Example description"],
                    "municipality": ["Municipality MU3: Example description"],
                    "country_or_region": ["Country CT5: Example description"],
                    "commercial_region": ["Region RG2: Example description"],
                    "postal_code": ["P1"],
                }
            ).to_csv(root / "data" / "raw" / "clientes.csv", index=False)

            config = {
                "data": {
                    "train_path": "data/raw/train.csv",
                    "batch_path": "data/raw/test.csv",
                    "customers_path": "data/raw/clientes.csv",
                    "id_column": "ID",
                    "customer_id_column": "customer_id",
                    "classification_target": "repeat_purchase_90d",
                    "regression_target": "spend_next_90d",
                },
                "cleaning": {
                    "train_output_path": "data/processed/train.csv",
                    "test_output_path": "data/processed/test.csv",
                    "customers_output_path": "data/processed/clientes.csv",
                    "customer_columns_to_keep": [
                        "customer_id",
                        "postal_area",
                        "municipality",
                        "country_or_region",
                        "commercial_region",
                    ],
                    "customer_geographic_columns": [
                        "postal_area",
                        "municipality",
                        "country_or_region",
                        "commercial_region",
                    ],
                    "customer_missing_category": "Unknown",
                    "customer_location_relationships": [],
                    "placeholder_tokens": [""],
                    "numeric_text_columns": [],
                    "categorical_columns": [],
                    "canonical_categories": {},
                    "validity_rules": {},
                    "redundant_columns": [],
                    "train_drop_if_all_missing": [],
                    "drop_exact_train_duplicates": False,
                },
            }
            config_path = root / "config.yaml"
            config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

            with patch.object(src.data, "PROJECT_ROOT", root):
                clean_csv_files(config_path)

            cleaned_train = pd.read_csv(
                root / "data" / "processed" / "train.csv"
            )
            cleaned_test = pd.read_csv(
                root / "data" / "processed" / "test.csv"
            )
            for frame in (cleaned_train, cleaned_test):
                self.assertEqual(frame.loc[0, "postal_area"], "PA12")
                self.assertEqual(frame.loc[0, "municipality"], "MU3")
                self.assertNotIn("postal_code", frame.columns)


if __name__ == "__main__":
    unittest.main()
