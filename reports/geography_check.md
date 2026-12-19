# Customer geography and the numeric models

Both deployed pipelines produced identical predictions with and without the customer table. Customer IDs remained in the purchase data for GroupKFold. This check applies to the current purchase files and numeric models only.

## Paired check

In a separate copy, set `data.customers_path` to `null` and omit the raw customer CSV. Keep all other settings fixed. Run `train`, `predict-batch`, `compare-scalers` and `evaluate-customers` in each copy. Use the same locked environment. The isolated copy prevents changes to the original models and reports.

| Comparison | Result |
| --- | --- |
| Engineered train and test tables | Only postal_area, municipality, country_or_region and commercial_region disappeared |
| Classification inputs | Exact match across 6,469 training and 986 test rows, 17 columns |
| Regression inputs before eligibility filtering | Exact match across the same rows, 9 columns |
| Kaggle, conditional spending and expected spending CSVs | Byte-identical, including 734 positive decisions |
| Scaler comparison and customer sensitivity JSONs | Byte-identical across both runs |

The [scaler comparison](scaler_comparison.md) includes both scalers on the same three time periods and five customer folds. StandardScaler failed the temporal F1 and ROC AUC margins and the customer-grouped ROC AUC margin in both runs. Keep PowerTransformer.

The customer join can be skipped for numeric prediction. Retain the enriched tables for the 69-feature reference and categorical analysis. Removing them globally would change the inputs to those experiments.
