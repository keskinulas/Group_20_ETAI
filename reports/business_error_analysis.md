# Business Error Analysis

Identify history-defined groups with different prediction errors, without expert models.

Descriptive development results; not causal effects or independent performance.

## Results

| task | period | group | rows | f1 | accuracy | rmse | mae |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Classification | 2021-07-31 | No prior purchases | 42 | 0.3077 | 0.5714 |  |  |
| Classification | 2021-07-31 | Established | 604 | 0.7754 | 0.7219 |  |  |
| Classification | 2021-07-31 | High historical spend | 83 | 0.8933 | 0.8072 |  |  |
| Classification | 2021-07-31 | Other historical spend | 563 | 0.7276 | 0.6980 |  |  |
| Classification | 2022-07-13 | No prior purchases | 40 | 0.4444 | 0.7500 |  |  |
| Classification | 2022-07-13 | Established | 604 | 0.7050 | 0.6854 |  |  |
| Classification | 2022-07-13 | High historical spend | 78 | 0.9143 | 0.8462 |  |  |
| Classification | 2022-07-13 | Other historical spend | 566 | 0.6398 | 0.6678 |  |  |
| Classification | 2023-06-17 | No prior purchases | 44 | 0.4444 | 0.6591 |  |  |
| Classification | 2023-06-17 | Established | 1254 | 0.7869 | 0.7249 |  |  |
| Classification | 2023-06-17 | High historical spend | 200 | 0.9056 | 0.8300 |  |  |
| Classification | 2023-06-17 | Other historical spend | 1098 | 0.7465 | 0.7031 |  |  |
| Regression | 2021-07-31 | No prior purchases | 8 |  |  | 1381.5648 | 1044.4940 |
| Regression | 2021-07-31 | Established | 336 |  |  | 2387.7066 | 1411.1776 |
| Regression | 2021-07-31 | High historical spend | 45 |  |  | 5334.5421 | 3905.1754 |
| Regression | 2021-07-31 | Other historical spend | 299 |  |  | 1474.7297 | 1026.0159 |
| Regression | 2022-07-13 | No prior purchases | 3 |  |  | 510.6938 | 495.5449 |
| Regression | 2022-07-13 | Established | 298 |  |  | 1670.5473 | 1085.6155 |
| Regression | 2022-07-13 | High historical spend | 49 |  |  | 2576.8261 | 1947.2205 |
| Regression | 2022-07-13 | Other historical spend | 252 |  |  | 1418.4972 | 911.0566 |
| Regression | 2023-06-17 | No prior purchases | 10 |  |  | 1051.6547 | 880.1334 |
| Regression | 2023-06-17 | Established | 684 |  |  | 2517.4657 | 1289.4134 |
| Regression | 2023-06-17 | High historical spend | 98 |  |  | 5455.7818 | 3444.2094 |
| Regression | 2023-06-17 | Other historical spend | 596 |  |  | 1548.4223 | 928.2342 |

## Interpretation

- Check sample counts before comparing no-history and established purchases.
- Large absolute errors for high-spending customers justify cautious budgeting, not a causal targeting claim.
- The two history partitions overlap with the two spending partitions; do not sum all four groups.

Full precision, per-fold values and configuration are in `business_error_analysis.json` and its metadata file.
