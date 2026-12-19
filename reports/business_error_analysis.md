# Business Error Analysis

Identify history-defined groups with different prediction errors, without expert models.

Descriptive development results; not causal effects or independent performance.

## Results

| task | period | group | rows | f1 | accuracy | rmse | mae |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Classification | 2021-07-31 | No prior purchases | 42 | 0.3333 | 0.6190 |  |  |
| Classification | 2021-07-31 | Established | 604 | 0.7805 | 0.7169 |  |  |
| Classification | 2021-07-31 | High historical spend | 83 | 0.8993 | 0.8193 |  |  |
| Classification | 2021-07-31 | Other historical spend | 563 | 0.7370 | 0.6945 |  |  |
| Classification | 2022-07-13 | No prior purchases | 40 | 0.0000 | 0.8500 |  |  |
| Classification | 2022-07-13 | Established | 604 | 0.7249 | 0.6871 |  |  |
| Classification | 2022-07-13 | High historical spend | 78 | 0.9296 | 0.8718 |  |  |
| Classification | 2022-07-13 | Other historical spend | 566 | 0.6642 | 0.6731 |  |  |
| Classification | 2023-06-17 | No prior purchases | 44 | 0.1538 | 0.7500 |  |  |
| Classification | 2023-06-17 | Established | 1254 | 0.7898 | 0.7185 |  |  |
| Classification | 2023-06-17 | High historical spend | 200 | 0.9171 | 0.8500 |  |  |
| Classification | 2023-06-17 | Other historical spend | 1098 | 0.7489 | 0.6958 |  |  |
| Regression | 2021-07-31 | No prior purchases | 8 |  |  | 1388.8939 | 1055.7985 |
| Regression | 2021-07-31 | Established | 336 |  |  | 2308.0140 | 1374.3557 |
| Regression | 2021-07-31 | High historical spend | 45 |  |  | 5162.8529 | 3802.2189 |
| Regression | 2021-07-31 | Other historical spend | 299 |  |  | 1423.4102 | 1000.4349 |
| Regression | 2022-07-13 | No prior purchases | 3 |  |  | 478.1167 | 455.5943 |
| Regression | 2022-07-13 | Established | 298 |  |  | 1680.4085 | 1091.8993 |
| Regression | 2022-07-13 | High historical spend | 49 |  |  | 2660.4571 | 2049.9976 |
| Regression | 2022-07-13 | Other historical spend | 252 |  |  | 1402.0202 | 898.0273 |
| Regression | 2023-06-17 | No prior purchases | 10 |  |  | 1126.9709 | 929.6890 |
| Regression | 2023-06-17 | Established | 684 |  |  | 2500.9084 | 1295.8642 |
| Regression | 2023-06-17 | High historical spend | 98 |  |  | 5395.7809 | 3403.3355 |
| Regression | 2023-06-17 | Other historical spend | 596 |  |  | 1553.0830 | 943.1899 |

## Interpretation

- Check sample counts before comparing no-history and established purchases.
- No-history purchases: prefer a low-cost onboarding contact or manual review. There are only 42/40/44 classification cases and 8/3/10 observed spending outcomes per period; do not promise reliable individual spending estimates.
- Established customers: use probability and expected spending to prioritize account review. Predictive scores do not establish that a retention intervention will change behavior, and overlapping 90-day forecasts cannot be added as independent revenue.
- Historically high-spending customers: use human review and a budget buffer for large commitments. Absolute errors can be large because amounts are large; this analysis supplies neither a calibrated interval nor a relative-error comparison.
- Large absolute errors for high-spending customers justify cautious budgeting, not a causal targeting claim.
- The two history partitions overlap with the two spending partitions; do not sum all four groups.

Full precision, per-fold values and configuration are in `business_error_analysis.json` and its metadata file.
