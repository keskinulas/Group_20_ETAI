# Regressor Comparison

Compare Extra Trees by unweighted mean temporal RMSE. Future purchases are the deployment target. Customer-disjoint folds check sensitivity to unseen customers without enforcing time order.

Development comparisons only. Saved models are unchanged by this command.

## Development periods

| Start | End (exclusive) | Train | Validation | Validation spend |
| --- | --- | --- | --- | --- |
| 2021-07-31 | 2022-07-13 | 3709 | 646 | 344 |
| 2022-07-13 | 2023-06-17 | 4424 | 644 | 301 |
| 2023-06-17 | 2025-02-16 | 5024 | 1298 | 694 |

## max_features=0.75

| protocol | rmse | mae | r2 |
| --- | --- | --- | --- |
| temporal | 2178.1993 | 1255.3002 | 0.4687 |
| customer_grouped | 2023.5109 | 1287.9647 | 0.2431 |

## max_features=1.0

| protocol | rmse | mae | r2 |
| --- | --- | --- | --- |
| temporal | 2150.0112 | 1247.6976 | 0.4818 |
| customer_grouped | 2015.6140 | 1279.0125 | 0.2580 |

Full precision, per-fold values and configuration are in `regressor_comparison.json` and its metadata file.
