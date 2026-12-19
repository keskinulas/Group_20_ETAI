# Modeling Results

Fixed retained selection; development results, not an independent test.

## Development periods

| Start | End (exclusive) | Train | Validation | Validation spend |
| --- | --- | --- | --- | --- |
| 2021-07-31 | 2022-07-13 | 3709 | 646 | 344 |
| 2022-07-13 | 2023-06-17 | 4424 | 644 | 301 |
| 2023-06-17 | 2025-02-16 | 5024 | 1298 | 694 |

## Development search

| task | model | features | parameters | development_score | threshold |
| --- | --- | --- | --- | --- | --- |
| Classification | Logistic Regression | All ratios | {"model__C": 0.1} | 0.8038 | 0.4500 |
| Regression | Extra Trees | Pace and regularity | {"model__max_features": 1.0, "model__min_samples_leaf": 5} | 2150.0112 |  |

## Classification family comparison

| Model | ROC AUC | Average precision | Accuracy | F1 |
| --- | --- | --- | --- | --- |
| Extra Trees | 0.7992 | 0.8370 | 0.7230 | 0.7524 |
| Gradient Boosting | 0.7793 | 0.8248 | 0.7053 | 0.7299 |
| Histogram Gradient Boosting | 0.7753 | 0.8224 | 0.7013 | 0.7269 |
| Logistic Regression | 0.8037 | 0.8439 | 0.7218 | 0.7478 |
| Random Forest | 0.7924 | 0.8293 | 0.7202 | 0.7506 |

## Regression family comparison

| Model | RMSE | MAE | R2 |
| --- | --- | --- | --- |
| Extra Trees | 2150.0112 | 1247.6976 | 0.4818 |
| Gradient Boosting | 2231.8068 | 1301.3610 | 0.4414 |
| Histogram Gradient Boosting | 2288.5520 | 1332.7751 | 0.4103 |
| Random Forest | 2182.4806 | 1264.3438 | 0.4651 |

## Retained models

| task | ROC AUC | Average precision | Accuracy | F1 | RMSE | MAE | R2 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Classification | 0.8016 | 0.8435 | 0.7081 | 0.7463 |  |  |  |
| Regression |  |  |  |  | 2178.1993 | 1255.3002 | 0.4687 |

Full precision, per-fold values and configuration are in `modeling_results.json` and its metadata file.
