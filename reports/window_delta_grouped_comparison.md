# Grouped comparison of window-delta features

Customer-grouped 5-fold CV; all feature views use identical folds. Numeric and categorical preprocessing is fitted within each training fold. Regression is evaluated on observed euro targets.

## Classification

| Feature view | Features | Model | ROC AUC | Average Precision |
|---|---:|---|---:|---:|
| Baseline (no window deltas) | 61 | LogisticRegression | 0.7648 ± 0.0307 | 0.8163 ± 0.0420 |
| Baseline (no window deltas) | 61 | HistGradientBoostingClassifier | 0.7847 ± 0.0247 | 0.8306 ± 0.0364 |
| With window deltas | 67 | LogisticRegression | 0.7642 ± 0.0310 | 0.8156 ± 0.0420 |
| With window deltas | 67 | HistGradientBoostingClassifier | 0.7833 ± 0.0249 | 0.8322 ± 0.0347 |

## Regression

| Feature view | Features | Model | MAE (€) | RMSE (€) | R² |
|---|---:|---|---:|---:|---:|
| Baseline (no window deltas) | 61 | Ridge | 1379.98 ± 236.20 | 2130.68 ± 546.54 | 0.1226 ± 0.2137 |
| Baseline (no window deltas) | 61 | HistGradientBoostingRegressor | 1304.95 ± 225.93 | 2097.03 ± 552.47 | 0.1553 ± 0.1708 |
| With window deltas | 67 | Ridge | 1392.59 ± 234.25 | 2145.22 ± 545.07 | 0.1085 ± 0.2196 |
| With window deltas | 67 | HistGradientBoostingRegressor | 1304.96 ± 236.56 | 2059.98 ± 529.84 | 0.1872 ± 0.1533 |

## Decision

The six features do not give a clear classification gain: LogisticRegression declines slightly, while HistGradientBoostingClassifier has slightly higher Average Precision but lower ROC AUC. For regression, they worsen Ridge results but reduce HistGradientBoostingRegressor RMSE by about €37 and raise R² by 0.032, with MAE effectively unchanged. Keep them available for HistGradientBoosting regression; do not treat them as selected for classification or Ridge. This is a feature-group comparison, so it does not identify which individual delta features matter.
