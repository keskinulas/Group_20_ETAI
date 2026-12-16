# CV and scaler comparison results

Generated on: 2026-12-14

## Dataset and protocol

- Train: 6,469 rows; test: 986 rows.
- Predictors: 67; valid classification rows: 6,469; valid regression rows: 3,425; customers: 607.
- Validation protocols compared: `KFold(n_splits=5, shuffle=True, random_state=42)` and `GroupKFold(n_splits=5)`.
- `KFold` shuffles rows and may place transactions from the same customer in both training and validation. With `GroupKFold`, each customer remains in a single fold; separation is verified for every fold.
- Regression uses only rows with observed `spend_next_90d`. The target is transformed with `log1p` for fitting, and predictions are converted back to euros with `expm1` and clipped at zero.
- Model and `QuantileTransformer` seed: 42. Standard deviations are reported as population standard deviations (`ddof=0`).
- Numeric imputation (`median`), numeric scaling, and categorical imputation/encoding (`most_frequent`, `OneHotEncoder(handle_unknown="ignore", min_frequency=5)`) are inside the pipeline and refitted on each training fold.
- All five scalers are compared with both models for each task, including the HistGradientBoosting models, as required.
- `ID`, `customer_id`, date, `random_noise`, and both targets are excluded from `X`.
- Test compatibility was checked for all 20 model-scaler combinations; all predictions were finite.

## Classification: `repeat_purchase_90d`

Mean ± standard deviation over the 5 folds. Metrics: ROC AUC and Average Precision.

| CV | Model | Numeric scaler | ROC AUC | Average Precision |
|---|---|---|---:|---:|
| KFold | LogisticRegression | RobustScaler | 0.7838 ± 0.0060 | 0.8347 ± 0.0049 |
| KFold | LogisticRegression | PowerTransformer | 0.7862 ± 0.0059 | 0.8371 ± 0.0054 |
| KFold | LogisticRegression | QuantileTransformer | 0.7853 ± 0.0059 | 0.8359 ± 0.0049 |
| KFold | LogisticRegression | Arcsinh + StandardScaler | 0.7851 ± 0.0055 | 0.8364 ± 0.0042 |
| KFold | LogisticRegression | StandardScaler | 0.7839 ± 0.0059 | 0.8348 ± 0.0047 |
| KFold | HistGradientBoostingClassifier | RobustScaler | 0.7960 ± 0.0079 | 0.8459 ± 0.0076 |
| KFold | HistGradientBoostingClassifier | PowerTransformer | 0.7971 ± 0.0086 | 0.8466 ± 0.0072 |
| KFold | HistGradientBoostingClassifier | QuantileTransformer | 0.7963 ± 0.0089 | 0.8456 ± 0.0077 |
| KFold | HistGradientBoostingClassifier | Arcsinh + StandardScaler | 0.7962 ± 0.0075 | 0.8455 ± 0.0067 |
| KFold | HistGradientBoostingClassifier | StandardScaler | 0.7972 ± 0.0091 | 0.8465 ± 0.0080 |
| GroupKFold | LogisticRegression | RobustScaler | 0.7604 ± 0.0341 | 0.8127 ± 0.0443 |
| GroupKFold | LogisticRegression | PowerTransformer | 0.7642 ± 0.0310 | 0.8156 ± 0.0420 |
| GroupKFold | LogisticRegression | QuantileTransformer | 0.7620 ± 0.0272 | 0.8131 ± 0.0414 |
| GroupKFold | LogisticRegression | Arcsinh + StandardScaler | 0.7638 ± 0.0308 | 0.8170 ± 0.0409 |
| GroupKFold | LogisticRegression | StandardScaler | 0.7603 ± 0.0340 | 0.8127 ± 0.0442 |
| GroupKFold | HistGradientBoostingClassifier | RobustScaler | 0.7831 ± 0.0253 | 0.8311 ± 0.0344 |
| GroupKFold | HistGradientBoostingClassifier | PowerTransformer | 0.7860 ± 0.0250 | 0.8318 ± 0.0357 |
| GroupKFold | HistGradientBoostingClassifier | QuantileTransformer | 0.7852 ± 0.0255 | 0.8317 ± 0.0344 |
| GroupKFold | HistGradientBoostingClassifier | Arcsinh + StandardScaler | 0.7858 ± 0.0250 | 0.8316 ± 0.0344 |
| GroupKFold | HistGradientBoostingClassifier | StandardScaler | 0.7833 ± 0.0249 | 0.8322 ± 0.0347 |

## Regression: `spend_next_90d`

The target is missing for 3,044 rows and observed for 3,425. Missing values are not converted to zero. Results report the mean ± standard deviation over the 5 folds, after `expm1`.

| CV | Model | Numeric scaler | MAE (€) | RMSE (€) | R² |
|---|---|---|---:|---:|---:|
| KFold | Ridge | RobustScaler | 1289.42 ± 189.29 | 4564.73 ± 4816.71 | -6.5854 ± 13.8049 |
| KFold | Ridge | PowerTransformer | 1143.43 ± 49.56 | 1984.07 ± 134.47 | 0.4020 ± 0.0356 |
| KFold | Ridge | QuantileTransformer | 1145.92 ± 50.85 | 1984.99 ± 139.22 | 0.4017 ± 0.0339 |
| KFold | Ridge | Arcsinh + StandardScaler | 1143.63 ± 53.50 | 2022.65 ± 146.62 | 0.3791 ± 0.0323 |
| KFold | Ridge | StandardScaler | 1295.23 ± 201.39 | 4718.41 ± 5126.09 | -7.3720 ± 15.3794 |
| KFold | HistGradientBoostingRegressor | RobustScaler | 996.56 ± 52.79 | 1771.83 ± 140.25 | 0.5235 ± 0.0343 |
| KFold | HistGradientBoostingRegressor | PowerTransformer | 993.09 ± 49.26 | 1758.77 ± 133.45 | 0.5303 ± 0.0329 |
| KFold | HistGradientBoostingRegressor | QuantileTransformer | 996.69 ± 55.87 | 1762.16 ± 144.96 | 0.5286 ± 0.0375 |
| KFold | HistGradientBoostingRegressor | Arcsinh + StandardScaler | 1002.48 ± 56.49 | 1779.40 ± 147.41 | 0.5193 ± 0.0397 |
| KFold | HistGradientBoostingRegressor | StandardScaler | 995.38 ± 51.36 | 1772.30 ± 141.03 | 0.5232 ± 0.0346 |
| GroupKFold | Ridge | RobustScaler | 4785.07 ± 6792.90 | 90129.57 ± 175607.03 | -4439.8885 ± 8879.6961 |
| GroupKFold | Ridge | PowerTransformer | 1377.20 ± 311.61 | 2372.07 ± 587.64 | 0.0468 ± 0.0847 |
| GroupKFold | Ridge | QuantileTransformer | 1393.88 ± 327.35 | 2378.37 ± 606.00 | 0.0435 ± 0.1052 |
| GroupKFold | Ridge | Arcsinh + StandardScaler | 1369.54 ± 329.44 | 2417.94 ± 645.89 | 0.0232 ± 0.0517 |
| GroupKFold | Ridge | StandardScaler | 4686.95 ± 6600.57 | 87596.50 ± 170549.88 | -4189.0557 ± 8378.0410 |
| GroupKFold | HistGradientBoostingRegressor | RobustScaler | 1210.01 ± 258.03 | 2075.22 ± 498.98 | 0.2668 ± 0.0811 |
| GroupKFold | HistGradientBoostingRegressor | PowerTransformer | 1229.69 ± 266.85 | 2111.04 ± 519.38 | 0.2449 ± 0.0641 |
| GroupKFold | HistGradientBoostingRegressor | QuantileTransformer | 1230.11 ± 256.54 | 2093.67 ± 498.89 | 0.2533 ± 0.0804 |
| GroupKFold | HistGradientBoostingRegressor | Arcsinh + StandardScaler | 1211.30 ± 244.13 | 2084.97 ± 497.66 | 0.2595 ± 0.0788 |
| GroupKFold | HistGradientBoostingRegressor | StandardScaler | 1237.30 ± 274.00 | 2116.03 ± 528.73 | 0.2440 ± 0.0585 |

## Feature ablation

The feature views are: all features (67), all features except the six historical-window differences (61), base features without ratios (48), and ratios only (19). Each view uses the same fold indices for its validation protocol; the scaler and model are fixed across views.

Fixed model choices, based on the preceding scaler comparison: LogisticRegression/PowerTransformer, HistGradientBoostingClassifier/StandardScaler, Ridge/QuantileTransformer, and HistGradientBoostingRegressor/StandardScaler. A different scaler is not selected for each feature view.

### Classification

| Feature view | No. of features | CV | Model | Fixed scaler | ROC AUC | Average Precision |
|---|---:|---|---|---|---:|---:|
| Full | 67 | KFold | LogisticRegression | PowerTransformer | 0.7862 ± 0.0059 | 0.8371 ± 0.0054 |
| Full | 67 | KFold | HistGradientBoostingClassifier | StandardScaler | 0.7972 ± 0.0091 | 0.8465 ± 0.0080 |
| Full (no window deltas) | 61 | KFold | LogisticRegression | PowerTransformer | 0.7860 ± 0.0064 | 0.8373 ± 0.0061 |
| Full (no window deltas) | 61 | KFold | HistGradientBoostingClassifier | StandardScaler | 0.7959 ± 0.0086 | 0.8457 ± 0.0092 |
| Base (no ratios) | 48 | KFold | LogisticRegression | PowerTransformer | 0.7850 ± 0.0036 | 0.8356 ± 0.0029 |
| Base (no ratios) | 48 | KFold | HistGradientBoostingClassifier | StandardScaler | 0.7946 ± 0.0045 | 0.8442 ± 0.0042 |
| Ratios only | 19 | KFold | LogisticRegression | PowerTransformer | 0.7688 ± 0.0055 | 0.8219 ± 0.0038 |
| Ratios only | 19 | KFold | HistGradientBoostingClassifier | StandardScaler | 0.7719 ± 0.0126 | 0.8274 ± 0.0096 |
| Full | 67 | GroupKFold | LogisticRegression | PowerTransformer | 0.7642 ± 0.0310 | 0.8156 ± 0.0420 |
| Full | 67 | GroupKFold | HistGradientBoostingClassifier | StandardScaler | 0.7833 ± 0.0249 | 0.8322 ± 0.0347 |
| Full (no window deltas) | 61 | GroupKFold | LogisticRegression | PowerTransformer | 0.7648 ± 0.0305 | 0.8163 ± 0.0419 |
| Full (no window deltas) | 61 | GroupKFold | HistGradientBoostingClassifier | StandardScaler | 0.7847 ± 0.0247 | 0.8306 ± 0.0364 |
| Base (no ratios) | 48 | GroupKFold | LogisticRegression | PowerTransformer | 0.7627 ± 0.0311 | 0.8153 ± 0.0410 |
| Base (no ratios) | 48 | GroupKFold | HistGradientBoostingClassifier | StandardScaler | 0.7813 ± 0.0250 | 0.8262 ± 0.0351 |
| Ratios only | 19 | GroupKFold | LogisticRegression | PowerTransformer | 0.7663 ± 0.0210 | 0.8087 ± 0.0407 |
| Ratios only | 19 | GroupKFold | HistGradientBoostingClassifier | StandardScaler | 0.7615 ± 0.0209 | 0.8042 ± 0.0405 |

### Regression

Regression uses the 3,425 rows with observed targets and evaluates errors in euros after `expm1`.

| Feature view | No. of features | CV | Model | Fixed scaler | MAE (€) | RMSE (€) | R² |
|---|---:|---|---|---|---:|---:|---:|
| Full | 67 | KFold | Ridge | QuantileTransformer | 1145.92 ± 50.85 | 1984.99 ± 139.22 | 0.4017 ± 0.0339 |
| Full | 67 | KFold | HistGradientBoostingRegressor | StandardScaler | 995.38 ± 51.36 | 1772.30 ± 141.03 | 0.5232 ± 0.0346 |
| Full (no window deltas) | 61 | KFold | Ridge | QuantileTransformer | 1145.17 ± 47.14 | 1983.60 ± 137.13 | 0.4024 ± 0.0361 |
| Full (no window deltas) | 61 | KFold | HistGradientBoostingRegressor | StandardScaler | 998.29 ± 48.80 | 1767.51 ± 139.60 | 0.5259 ± 0.0326 |
| Base (no ratios) | 48 | KFold | Ridge | QuantileTransformer | 1152.85 ± 50.59 | 2009.04 ± 140.72 | 0.3871 ± 0.0351 |
| Base (no ratios) | 48 | KFold | HistGradientBoostingRegressor | StandardScaler | 995.54 ± 41.07 | 1734.97 ± 112.87 | 0.5427 ± 0.0248 |
| Ratios only | 19 | KFold | Ridge | QuantileTransformer | 1255.88 ± 46.00 | 2256.93 ± 124.03 | 0.2259 ± 0.0285 |
| Ratios only | 19 | KFold | HistGradientBoostingRegressor | StandardScaler | 1071.13 ± 42.13 | 1902.35 ± 123.91 | 0.4505 ± 0.0223 |
| Full | 67 | GroupKFold | Ridge | QuantileTransformer | 1393.88 ± 327.35 | 2378.37 ± 606.00 | 0.0435 ± 0.1052 |
| Full | 67 | GroupKFold | HistGradientBoostingRegressor | StandardScaler | 1237.30 ± 274.00 | 2116.03 ± 528.73 | 0.2440 ± 0.0585 |
| Full (no window deltas) | 61 | GroupKFold | Ridge | QuantileTransformer | 1392.24 ± 324.18 | 2373.54 ± 598.24 | 0.0459 ± 0.1121 |
| Full (no window deltas) | 61 | GroupKFold | HistGradientBoostingRegressor | StandardScaler | 1241.86 ± 258.46 | 2133.23 ± 516.18 | 0.2267 ± 0.0768 |
| Base (no ratios) | 48 | GroupKFold | Ridge | QuantileTransformer | 1388.88 ± 294.00 | 2364.13 ± 551.27 | 0.0413 ± 0.1455 |
| Base (no ratios) | 48 | GroupKFold | HistGradientBoostingRegressor | StandardScaler | 1244.08 ± 310.66 | 2171.83 ± 574.90 | 0.2084 ± 0.0465 |
| Ratios only | 19 | GroupKFold | Ridge | QuantileTransformer | 1287.32 ± 274.84 | 2277.36 ± 581.26 | 0.1271 ± 0.0715 |
| Ratios only | 19 | GroupKFold | HistGradientBoostingRegressor | StandardScaler | 1340.77 ± 378.38 | 2323.05 ± 678.63 | 0.1041 ± 0.0964 |

### Regression fold composition

The largest-customer share is the percentage of observed spending in the fold attributable to the customer with the highest total spend.

| CV | Fold | Rows | Customers | Total spend (€) | Mean spend (€) | Largest-customer share |
|---|---:|---:|---:|---:|---:|---:|
| KFold | 1 | 685 | 189 | 1227282.33 | 1791.65 | 18.43% |
| KFold | 2 | 685 | 177 | 1325661.38 | 1935.27 | 17.29% |
| KFold | 3 | 685 | 182 | 1339850.19 | 1955.99 | 21.06% |
| KFold | 4 | 685 | 197 | 1316873.82 | 1922.44 | 24.04% |
| KFold | 5 | 685 | 181 | 1371578.18 | 2002.30 | 17.23% |
| GroupKFold | 1 | 685 | 59 | 1184375.29 | 1729.02 | 54.80% |
| GroupKFold | 2 | 685 | 60 | 1864566.31 | 2721.99 | 69.21% |
| GroupKFold | 3 | 685 | 62 | 1331270.05 | 1943.46 | 33.90% |
| GroupKFold | 4 | 685 | 62 | 872124.29 | 1273.17 | 17.59% |
| GroupKFold | 5 | 685 | 63 | 1328909.96 | 1940.01 | 31.43% |

## Test compatibility

Categories present in the test set but not in training: `payment_type`: 3, `commercial_zone`: 2, `transport_method`: 2, `warehouse`: 1, `postal_area`: 7, `municipality`: 4. `handle_unknown="ignore"` allows transformation without learning categories from the test set.

## Scalers compared

All scalers are applied only to numeric features, after `SimpleImputer(strategy="median")`, inside the `ColumnTransformer`:

- `RobustScaler(quantile_range=(25.0, 75.0))`
- `PowerTransformer(method="yeo-johnson", standardize=True)`
- `QuantileTransformer(n_quantiles=500, output_distribution="normal", random_state=42)`
- `FunctionTransformer(np.arcsinh)` seguito da `StandardScaler()`
- `StandardScaler()` (baseline)

## Interpretation

The difference between the two protocols indicates how much optimistic validation may depend on customers already appearing in training folds. `GroupKFold` is the customer-level leakage-resistant comparison; `KFold` represents the requested row-wise random split. Aggregate metrics can be compared across scalers and models within the same protocol.
