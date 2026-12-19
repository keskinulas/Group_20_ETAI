# Customer Sensitivity

Customer-grouped sensitivity, not chronological assessment or model selection.

## Classification

| fold | train_rows | validation_rows | rows | roc_auc | average_precision | f1 | groups |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 5175 | 1294 | 1294 | 0.8102 | 0.8751 | 0.7799 | 120 |
| 2 | 5175 | 1294 | 1294 | 0.8032 | 0.8730 | 0.7721 | 121 |
| 3 | 5175 | 1294 | 1294 | 0.7565 | 0.7951 | 0.7268 | 122 |
| 4 | 5175 | 1294 | 1294 | 0.7422 | 0.7828 | 0.7211 | 122 |
| 5 | 5176 | 1293 | 1293 | 0.7930 | 0.8123 | 0.7582 | 122 |

## Regression

| fold | train_rows | validation_rows | rows | rmse | mae | r2 | groups | target_sum | target_mean | largest_customer_share_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 2740 | 685 | 685 | 2089.7473 | 1485.7064 | -0.0823 | 59 | 1184375.2900 | 1729.0150 | 54.7979 |
| 2 | 2740 | 685 | 685 | 2154.3845 | 1374.0107 | 0.5648 | 60 | 1864566.3100 | 2721.9946 | 69.2107 |
| 3 | 2740 | 685 | 685 | 2103.8635 | 1323.6126 | 0.2987 | 62 | 1331270.0500 | 1943.4599 | 33.9042 |
| 4 | 2740 | 685 | 685 | 1422.0666 | 1003.8460 | 0.0624 | 62 | 872124.2900 | 1273.1741 | 17.5864 |
| 5 | 2740 | 685 | 685 | 2347.4928 | 1252.6480 | 0.3719 | 63 | 1328909.9600 | 1940.0145 | 31.4282 |

Full precision, per-fold values and configuration are in `customer_sensitivity.json` and its metadata file.
