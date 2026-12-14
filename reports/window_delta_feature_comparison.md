# Temporal comparison of window-delta features

## Protocol

The comparison uses the same five chronological folds, 90-day gap, cleaned training rows, model settings, and Python environment. The baseline uses the existing features. The second version adds six differences between the cumulative 30-, 90-, 180-, and 365-day spend and purchase-count windows. These historical fields are available at the current purchase date.

## Classification

| Model | View | ROC AUC | Average Precision | F1 |
|---|---|---:|---:|---:|
| LogisticRegression | Baseline | 0.7817 ± 0.0250 | 0.8407 ± 0.0348 | 0.7282 ± 0.0333 |
| LogisticRegression | With window deltas | 0.7812 ± 0.0257 | 0.8408 ± 0.0337 | 0.7248 ± 0.0341 |
| HistGradientBoostingClassifier | Baseline | 0.7757 ± 0.0203 | 0.8347 ± 0.0372 | 0.7217 ± 0.0496 |
| HistGradientBoostingClassifier | With window deltas | 0.7734 ± 0.0282 | 0.8321 ± 0.0479 | 0.7253 ± 0.0510 |

The classification results are mixed: F1 rises slightly for HistGradientBoosting, while ROC AUC and Average Precision are slightly lower. LogisticRegression changes very little.

## Regression

| Model | Target transformation | View | MAE (€) | RMSE (€) | R² |
|---|---|---|---:|---:|---:|
| Ridge | log1p + expm1 | Baseline | 1320.38 ± 173.38 | 2350.01 ± 447.56 | 0.3222 ± 0.0721 |
| Ridge | log1p + expm1 | With window deltas | 1331.91 ± 185.50 | 2369.31 ± 472.54 | 0.3133 ± 0.0681 |
| Ridge | Direct euro | Baseline | 1346.42 ± 159.01 | 2115.33 ± 514.08 | 0.4492 ± 0.1210 |
| Ridge | Direct euro | With window deltas | 1376.43 ± 176.49 | 2137.12 ± 514.80 | 0.4379 ± 0.1208 |
| HistGradientBoostingRegressor | log1p + expm1 | Baseline | 1302.03 ± 132.41 | 2365.66 ± 476.84 | 0.3061 ± 0.1294 |
| HistGradientBoostingRegressor | log1p + expm1 | With window deltas | 1277.03 ± 119.23 | 2300.68 ± 444.94 | 0.3436 ± 0.1125 |
| HistGradientBoostingRegressor | Direct euro | Baseline | 1301.68 ± 151.55 | 2179.16 ± 408.24 | 0.4000 ± 0.1716 |
| HistGradientBoostingRegressor | Direct euro | With window deltas | 1283.63 ± 122.41 | 2143.30 ± 352.40 | 0.4234 ± 0.1123 |
| RandomForestRegressor | log1p + expm1 | Baseline | 1311.71 ± 145.71 | 2436.96 ± 456.27 | 0.2657 ± 0.1096 |
| RandomForestRegressor | log1p + expm1 | With window deltas | 1311.82 ± 148.65 | 2432.88 ± 448.94 | 0.2656 ± 0.1225 |
| RandomForestRegressor | Direct euro | Baseline | 1276.44 ± 129.67 | 2122.72 ± 403.97 | 0.4422 ± 0.0866 |
| RandomForestRegressor | Direct euro | With window deltas | 1269.40 ± 133.55 | 2097.49 ± 405.54 | 0.4555 ± 0.0861 |

The window-delta features improve both regression models' mean RMSE and R² in the direct-euro setting, with the largest gains for HistGradientBoostingRegressor. Ridge performs worse with the added features. Keep the features as candidates for tree-based regression, and confirm them in grouped validation before selecting a final model. The current report with all six features is `temporal_cv_results.md`; its environment and configuration are recorded in `temporal_cv_results.metadata.json`.
