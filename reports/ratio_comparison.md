# Ratio and activity feature comparison

Four chronological development blocks from the nested evaluation were scored
with fixed models and a 0.41 decision threshold. The final replay was excluded.
These are unweighted fold means for seed 42. The classifier uses all engineered
features and the Extra Trees regressor uses Pace and regularity with
max_features=0.75. Spending errors cover observed returners only.

| Variant | ROC AUC | F1 | Brier | RMSE (€) | MAE (€) |
|---|---:|---:|---:|---:|---:|
| Current | 0.77956 | 0.74192 | 0.18999 | 1966.81 | 1229.11 |
| Pure ratios | 0.77955 | 0.74275 | 0.19019 | 1994.28 | 1241.18 |
| Activity flags | 0.77925 | 0.74169 | 0.19002 | 1952.24 | 1218.92 |
| Both | 0.77912 | 0.74357 | 0.19028 | 1973.80 | 1229.96 |
| Both plus classifier missingness indicators | 0.77843 | 0.74323 | 0.19016 | 1973.80 | 1229.96 |

Pure ratios use positive denominators and mark undefined ratios missing.
The 90-day and 365-day average tickets are zero for windows with zero orders.
Flags indicate a positive 90-day purchase count and zero lifetime prior purchases.
The regressor already includes missingness indicators.

## Sensitivity to Extra Trees randomness

Mean RMSE across seeds 7, 17, 42, 73 and 101 by development block:

| Block | Current (€) | Activity flags (€) |
|---|---:|---:|
| 1 | 2027.33 | 2043.99 |
| 2 | 1667.95 | 1682.69 |
| 3 | 2398.11 | 2408.67 |
| 4 | 1764.73 | 1707.51 |
| Mean | 1964.53 | 1960.72 |

Retain the fitted feature definitions. The fourth block accounts for the
average improvement. Existing ratios using denominator + 1 are smoothed
predictors and should not be displayed as literal averages or percentages.
