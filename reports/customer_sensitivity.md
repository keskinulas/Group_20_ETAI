# Customer Sensitivity

Customer-grouped sensitivity, not chronological assessment or model selection.

## Classification

| fold | train_rows | validation_rows | rows | roc_auc | average_precision | f1 | groups |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 5175 | 1294 | 1294 | 0.7960 | 0.8670 | 0.7628 | 120 |
| 2 | 5175 | 1294 | 1294 | 0.7953 | 0.8666 | 0.7655 | 121 |
| 3 | 5175 | 1294 | 1294 | 0.7649 | 0.8030 | 0.7300 | 122 |
| 4 | 5175 | 1294 | 1294 | 0.7552 | 0.7935 | 0.7291 | 122 |
| 5 | 5176 | 1293 | 1293 | 0.7795 | 0.8006 | 0.7395 | 122 |

## Regression

| fold | train_rows | validation_rows | rows | rmse | mae | r2 | groups | target_sum | target_mean | largest_customer_share_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 2740 | 685 | 685 | 2009.9997 | 1412.4972 | -0.0013 | 59 | 1184375.2900 | 1729.0150 | 54.7979 |
| 2 | 2740 | 685 | 685 | 2171.3404 | 1399.5431 | 0.5580 | 60 | 1864566.3100 | 2721.9946 | 69.2107 |
| 3 | 2740 | 685 | 685 | 2114.4911 | 1322.1809 | 0.2916 | 62 | 1331270.0500 | 1943.4599 | 33.9042 |
| 4 | 2740 | 685 | 685 | 1403.5845 | 1000.3865 | 0.0866 | 62 | 872124.2900 | 1273.1741 | 17.5864 |
| 5 | 2740 | 685 | 685 | 2378.6541 | 1260.4550 | 0.3551 | 63 | 1328909.9600 | 1940.0145 | 31.4282 |

Full precision, per-fold values and configuration are in `customer_sensitivity.json` and its metadata file.
