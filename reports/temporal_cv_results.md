# ETAI 2026/27 temporal validation

## Protocol

- Rows: 6,469; dates: 2015-07-11 – 2025-02-15.
- Data sorted by ascending `purchase_date`, then ascending `ID` for matching dates.
- Validation: the final 50% of rows, divided into 5 chronological blocks. Each training fold uses only rows before its validation block and with a date no later than 90 days before validation starts.
- Pipelines are created and refitted for every fold. Median numeric imputation, `most_frequent` categorical imputation, `OneHotEncoder(handle_unknown="ignore", min_frequency=5)`, and scaling are all part of the pipeline's `ColumnTransformer`.
- Classification: `LogisticRegression` + `PowerTransformer`; `HistGradientBoostingClassifier` + `StandardScaler`. Explicit threshold: 0.50.
- Regression: `Ridge` + `QuantileTransformer`, `HistGradientBoostingRegressor`, and `RandomForestRegressor` + `StandardScaler`; squared-error loss is used for both tree models. RandomForestRegressor included; LightGBM is not installed in the environment.
- For each regression fold, only rows with observed `spend_next_90d` targets are selected in both training and validation. Missing values are not converted to zero. The `log1p` transformation is applied only to the training target; evaluation is in euros after `expm1` and clipping predictions at zero.
- Standard deviations are reported as population standard deviations (`ddof=0`).

## Classification: `repeat_purchase_90d`

Results by fold.

| Fold | Model | Training rows | Validation rows | ROC AUC | Average Precision | Precision | Recall | F1 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | LogisticRegression |  3109 | 647 | 0.7576 | 0.8429 | 0.7847 | 0.6803 | 0.7288 |
| 2 | LogisticRegression |  3709 | 647 | 0.8313 | 0.8757 | 0.7970 | 0.7672 | 0.7818 |
| 3 | LogisticRegression |  4424 | 647 | 0.7533 | 0.7689 | 0.7148 | 0.6006 | 0.6528 |
| 4 | LogisticRegression |  5024 | 647 | 0.7898 | 0.8701 | 0.7753 | 0.7111 | 0.7418 |
| 5 | LogisticRegression |  5632 | 647 | 0.7798 | 0.8491 | 0.7519 | 0.7598 | 0.7558 |
| 1 | HistGradientBoostingClassifier |  3109 | 647 | 0.7498 | 0.8416 | 0.7837 | 0.6394 | 0.7042 |
| 2 | HistGradientBoostingClassifier |  3709 | 647 | 0.7992 | 0.8526 | 0.7297 | 0.7759 | 0.7521 |
| 3 | HistGradientBoostingClassifier |  4424 | 647 | 0.7468 | 0.7626 | 0.6942 | 0.6166 | 0.6531 |
| 4 | HistGradientBoostingClassifier |  5024 | 647 | 0.7927 | 0.8687 | 0.7900 | 0.7563 | 0.7728 |
| 5 | HistGradientBoostingClassifier |  5632 | 647 | 0.7968 | 0.8631 | 0.7919 | 0.7650 | 0.7782 |

Mean ± standard deviation over the 5 folds.

| Model | ROC AUC | Average Precision | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| LogisticRegression | 0.7823 ± 0.0280 | 0.8413 ± 0.0382 | 0.7648 ± 0.0290 | 0.7038 ± 0.0607 | 0.7322 ± 0.0434 |
| HistGradientBoostingClassifier | 0.7771 ± 0.0236 | 0.8377 ± 0.0387 | 0.7579 ± 0.0392 | 0.7106 ± 0.0681 | 0.7321 ± 0.0473 |

## Regression: `spend_next_90d`

Results by fold. `Training rows` and `Validation rows` count only rows with observed targets.

| Fold | Model | Target transformation | Training rows | Validation rows | MAE (€) | RMSE (€) | R² |
|---:|---|---|---:|---:|---:|---:|---:|
| 1 | Ridge |  log1p + expm1 | 1637 | 380 | 1218.51 | 1909.22 | 0.2886 |
| 2 | Ridge |  log1p + expm1 | 1986 | 345 | 1422.16 | 2591.58 | 0.3193 |
| 3 | Ridge |  log1p + expm1 | 2361 | 302 | 1156.43 | 1976.58 | 0.3791 |
| 4 | Ridge |  log1p + expm1 | 2656 | 380 | 1569.08 | 3163.60 | 0.2562 |
| 5 | Ridge |  log1p + expm1 | 2995 | 312 | 1135.30 | 1951.01 | 0.4765 |
| 1 | Ridge |  direct euro | 1637 | 380 | 1281.16 | 1721.78 | 0.4214 |
| 2 | Ridge |  direct euro | 1986 | 345 | 1685.58 | 2384.09 | 0.4240 |
| 3 | Ridge |  direct euro | 2361 | 302 | 1246.04 | 1869.94 | 0.4443 |
| 4 | Ridge |  direct euro | 2656 | 380 | 1522.99 | 2953.18 | 0.3518 |
| 5 | Ridge |  direct euro | 2995 | 312 | 1080.29 | 1569.97 | 0.6610 |
| 1 | HistGradientBoostingRegressor |  log1p + expm1 | 1637 | 380 | 1267.35 | 2053.48 | 0.1770 |
| 2 | HistGradientBoostingRegressor |  log1p + expm1 | 1986 | 345 | 1312.81 | 2377.22 | 0.4273 |
| 3 | HistGradientBoostingRegressor |  log1p + expm1 | 2361 | 302 | 1194.85 | 2043.69 | 0.3362 |
| 4 | HistGradientBoostingRegressor |  log1p + expm1 | 2656 | 380 | 1451.64 | 3012.94 | 0.3253 |
| 5 | HistGradientBoostingRegressor |  log1p + expm1 | 2995 | 312 | 1105.05 | 1901.41 | 0.5028 |
| 1 | HistGradientBoostingRegressor |  direct euro | 1637 | 380 | 1064.56 | 1615.60 | 0.4906 |
| 2 | HistGradientBoostingRegressor |  direct euro | 1986 | 345 | 1399.14 | 2229.45 | 0.4963 |
| 3 | HistGradientBoostingRegressor |  direct euro | 2361 | 302 | 1297.72 | 2011.76 | 0.3568 |
| 4 | HistGradientBoostingRegressor |  direct euro | 2656 | 380 | 1447.40 | 2782.57 | 0.4245 |
| 5 | HistGradientBoostingRegressor |  direct euro | 2995 | 312 | 1134.34 | 1820.02 | 0.5444 |
| 1 | RandomForestRegressor |  log1p + expm1 | 1637 | 380 | 1250.50 | 2075.11 | 0.1596 |
| 2 | RandomForestRegressor |  log1p + expm1 | 1986 | 345 | 1413.81 | 2654.64 | 0.2858 |
| 3 | RandomForestRegressor |  log1p + expm1 | 2361 | 302 | 1089.48 | 1902.19 | 0.4249 |
| 4 | RandomForestRegressor |  log1p + expm1 | 2656 | 380 | 1476.35 | 3204.70 | 0.2367 |
| 5 | RandomForestRegressor |  log1p + expm1 | 2995 | 312 | 1115.02 | 2018.02 | 0.4399 |
| 1 | RandomForestRegressor |  direct euro | 1637 | 380 | 1084.61 | 1642.28 | 0.4736 |
| 2 | RandomForestRegressor |  direct euro | 1986 | 345 | 1370.43 | 2222.28 | 0.4995 |
| 3 | RandomForestRegressor |  direct euro | 2361 | 302 | 1231.54 | 1875.28 | 0.4411 |
| 4 | RandomForestRegressor |  direct euro | 2656 | 380 | 1465.49 | 2870.86 | 0.3874 |
| 5 | RandomForestRegressor |  direct euro | 2995 | 312 | 1123.59 | 1770.62 | 0.5688 |

Mean ± standard deviation over the 5 folds.

| Model | Target transformation | MAE (€) | RMSE (€) | R² |
|---|---|---:|---:|---:|
| Ridge | log1p + expm1 | 1300.30 ± 168.35 | 2318.40 ± 491.58 | 0.3439 ± 0.0777 |
| Ridge | direct euro | 1363.21 ± 214.46 | 2099.79 ± 507.06 | 0.4605 ± 0.1050 |
| HistGradientBoostingRegressor | log1p + expm1 | 1266.34 ± 116.29 | 2277.75 ± 399.28 | 0.3537 ± 0.1095 |
| HistGradientBoostingRegressor | direct euro | 1268.63 ± 148.00 | 2091.88 ± 400.79 | 0.4625 ± 0.0652 |
| RandomForestRegressor | log1p + expm1 | 1269.03 ± 155.08 | 2370.93 ± 491.42 | 0.3094 ± 0.1083 |
| RandomForestRegressor | direct euro | 1255.13 ± 144.56 | 2076.26 ± 441.56 | 0.4741 ± 0.0604 |

### Direct target versus `log1p` + `expm1`

The comparison uses the same folds, predictors, and models. A lower standard deviation across folds is used as an indicator of greater stability.

| Model | Outcome with direct euro target |
|---|---|
| Ridge | improves both mean RMSE and mean R²; no lower standard deviation for both metrics (Δ RMSE=-218.61 €, Δ R²=+0.1166; σ RMSE 491.58→507.06 €, σ R² 0.0777→0.1050) |
| HistGradientBoostingRegressor | improves both mean RMSE and mean R²; lower standard deviation for R² only (Δ RMSE=-185.87 €, Δ R²=+0.1088; σ RMSE 399.28→400.79 €, σ R² 0.1095→0.0652) |
| RandomForestRegressor | improves both mean RMSE and mean R²; lower standard deviation for both RMSE and R² (Δ RMSE=-294.67 €, Δ R²=+0.1647; σ RMSE 491.42→441.56 €, σ R² 0.1083→0.0604) |

This table determines whether the direct target improves (or worsens) the mean RMSE and R² and reduces fold-to-fold variability. This experiment does not include a no-gap baseline or a shuffled split, so it does not quantify the gap's improvement relative to those protocols.

## Leakage checks

- Features exclude ID, customer ID, the raw date, random noise, and the targets.
- For each fold, the training cutoff is calculated only from the validation start date; no observation later than the cutoff is included in training.
- Imputers, encoders, and scalers learn their parameters only when `fit` is called on the training fold.
- For regression, the observed-target mask is applied separately to the training and validation sets after the temporal split.
