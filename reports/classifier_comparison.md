# Classifier Comparison

Previously inspected development dates; not an independent test.

Numeric classifier passes acceptance checks: **True**

## Development periods

| Start | End (exclusive) | Train | Validation | Validation spend |
| --- | --- | --- | --- | --- |
| 2021-07-31 | 2022-07-13 | 3709 | 646 | 344 |
| 2022-07-13 | 2023-06-17 | 4424 | 644 | 301 |
| 2023-06-17 | 2025-02-16 | 5024 | 1298 | 694 |

## Adoption checks

| check | delta | minimum | passed |
| --- | --- | --- | --- |
| temporal_f1 | 0.0000 | -0.0050 | True |
| temporal_roc_auc | 0.0000 | -0.0050 | True |
| customer_grouped_f1 | 0.0000 | -0.0050 | True |
| customer_grouped_roc_auc | 0.0000 | -0.0050 | True |
| temporal_period_1_f1 | 0.0000 | -0.0200 | True |
| temporal_period_2_f1 | 0.0000 | -0.0200 | True |
| temporal_period_3_f1 | 0.0000 | -0.0200 | True |

## retained

| protocol | roc_auc | f1 | precision | recall |
| --- | --- | --- | --- | --- |
| temporal | 0.8016 | 0.7479 | 0.6629 | 0.8590 |
| customer_grouped | 0.7810 | 0.7506 | 0.6738 | 0.8475 |

## numeric

| protocol | roc_auc | f1 | precision | recall |
| --- | --- | --- | --- | --- |
| temporal | 0.8016 | 0.7479 | 0.6629 | 0.8590 |
| customer_grouped | 0.7810 | 0.7506 | 0.6738 | 0.8475 |

Full precision, per-fold values and configuration are in `classifier_comparison.json` and its metadata file.
