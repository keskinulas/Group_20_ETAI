# Classifier Comparison

Previously inspected development dates; not an independent test.

Numeric classifier adopted: **False**

## Development periods

| Start | End (exclusive) | Train | Validation | Validation spend |
| --- | --- | --- | --- | --- |
| 2021-07-31 | 2022-07-13 | 3709 | 646 | 344 |
| 2022-07-13 | 2023-06-17 | 4424 | 644 | 301 |
| 2023-06-17 | 2025-02-16 | 5024 | 1298 | 694 |

## Adoption checks

| check | delta | minimum | passed |
| --- | --- | --- | --- |
| temporal_f1 | 0.0106 | -0.0050 | True |
| temporal_roc_auc | 0.0022 | -0.0050 | True |
| customer_grouped_f1 | -0.0062 | -0.0050 | False |
| customer_grouped_roc_auc | -0.0028 | -0.0050 | True |
| temporal_period_1_f1 | 0.0074 | -0.0200 | True |
| temporal_period_2_f1 | 0.0207 | -0.0200 | True |
| temporal_period_3_f1 | 0.0036 | -0.0200 | True |

## retained

| protocol | roc_auc | f1 | precision | recall |
| --- | --- | --- | --- | --- |
| temporal | 0.8016 | 0.7463 | 0.6979 | 0.8029 |
| customer_grouped | 0.7810 | 0.7516 | 0.7141 | 0.7935 |

## numeric

| protocol | roc_auc | f1 | precision | recall |
| --- | --- | --- | --- | --- |
| temporal | 0.8038 | 0.7569 | 0.6865 | 0.8446 |
| customer_grouped | 0.7782 | 0.7454 | 0.7240 | 0.7684 |

Full precision, per-fold values and configuration are in `classifier_comparison.json` and its metadata file.
