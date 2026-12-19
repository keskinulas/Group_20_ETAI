# Scaler Comparison

Fixed cutoff 0.45. Each pipeline fits its imputer and scaler inside each fold.

Development comparison only. No saved model is overwritten.

## Development periods

| Start | End (exclusive) | Train | Validation | Validation spend |
| --- | --- | --- | --- | --- |
| 2021-07-31 | 2022-07-13 | 3709 | 646 | 344 |
| 2022-07-13 | 2023-06-17 | 4424 | 644 | 301 |
| 2023-06-17 | 2025-02-16 | 5024 | 1298 | 694 |

## PowerTransformer

| protocol | roc_auc | f1 | precision | recall |
| --- | --- | --- | --- | --- |
| temporal | 0.8038 | 0.7569 | 0.6865 | 0.8446 |
| customer_grouped | 0.7782 | 0.7454 | 0.7240 | 0.7684 |

## StandardScaler

| protocol | roc_auc | f1 | precision | recall |
| --- | --- | --- | --- | --- |
| temporal | 0.7952 | 0.7505 | 0.6733 | 0.8486 |
| customer_grouped | 0.7683 | 0.7439 | 0.7205 | 0.7697 |

## Interpretation

- Maximum mean F1 or AUC loss per protocol: 0.005. Maximum F1 loss per period: 0.02.
- StandardScaler failed temporal_f1, temporal_roc_auc, customer_grouped_roc_auc

Full precision, per-fold values and configuration are in `scaler_comparison.json` and its metadata file.
