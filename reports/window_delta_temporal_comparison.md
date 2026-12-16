# Temporal comparison of window-delta features

The baseline and expanded feature views use the same 5 chronological folds and 90-day gap. The latest 50% of rows are divided into validation blocks. Preprocessing is fitted within each training fold. Regression uses rows with observed euro targets and predicts directly in euros. The six added columns are historical spend and purchase-count differences for 30–90, 90–180 and 180–365 day windows.

## Classification

| Feature view | Features | Model | ROC AUC | Average Precision |
|---|---:|---|---:|---:|
| Baseline (no window deltas) | 61 | LogisticRegression | 0.7816 ± 0.0250 | 0.8407 ± 0.0348 |
| Baseline (no window deltas) | 61 | HistGradientBoostingClassifier | 0.7757 ± 0.0203 | 0.8347 ± 0.0372 |
| With window deltas | 67 | LogisticRegression | 0.7812 ± 0.0257 | 0.8408 ± 0.0337 |
| With window deltas | 67 | HistGradientBoostingClassifier | 0.7734 ± 0.0282 | 0.8321 ± 0.0479 |

## Regression

| Feature view | Features | Model | MAE (€) | RMSE (€) | R² |
|---|---:|---|---:|---:|---:|
| Baseline (no window deltas) | 61 | Ridge | 1285.95 ± 161.87 | 2085.36 ± 516.45 | 0.4661 ± 0.1159 |
| Baseline (no window deltas) | 61 | HistGradientBoostingRegressor | 1301.44 ± 151.34 | 2179.08 ± 408.20 | 0.4001 ± 0.1715 |
| Baseline (no window deltas) | 61 | RandomForestRegressor | 1276.44 ± 129.67 | 2122.72 ± 403.97 | 0.4422 ± 0.0866 |
| With window deltas | 67 | Ridge | 1315.35 ± 178.34 | 2105.00 ± 515.12 | 0.4558 ± 0.1159 |
| With window deltas | 67 | HistGradientBoostingRegressor | 1283.43 ± 122.46 | 2143.19 ± 352.48 | 0.4235 ± 0.1123 |
| With window deltas | 67 | RandomForestRegressor | 1269.40 ± 133.55 | 2097.49 ± 405.54 | 0.4555 ± 0.0861 |
