# Validation Importance

Validation only. Each pipeline fits earlier eligible rows with the strict 90-day gap. Five shuffles per period. Period means receive equal weight.

Positive values measure ROC AUC loss for classification or MAE increase in euros for regression. Regression includes observed returners only.

These periods informed model selection. Correlated features can share predictive information. Negative effects are retained.

## Development periods

| Start | End (exclusive) | Train | Validation | Validation spend |
| --- | --- | --- | --- | --- |
| 2021-07-31 | 2022-07-13 | 3709 | 646 | 344 |
| 2022-07-13 | 2023-06-17 | 4424 | 644 | 301 |
| 2023-06-17 | 2025-02-16 | 5024 | 1298 | 694 |

## Results

| task | kind | name | 2021-07-31 | 2022-07-13 | 2023-06-17 | mean |
| --- | --- | --- | --- | --- | --- | --- |
| Classification | feature | purchase_count_90d | 0.2516 | 0.2361 | 0.2623 | 0.2500 |
| Classification | feature | prior_spend_per_tenure_day | 0.0748 | 0.1151 | 0.0976 | 0.0958 |
| Classification | feature | prior_purchase_count | 0.0642 | 0.0484 | 0.0352 | 0.0493 |
| Classification | feature | purchase_count_90d_to_365d | 0.0107 | 0.0277 | 0.0351 | 0.0245 |
| Classification | feature | prior_spend_per_purchase | 0.0170 | 0.0206 | 0.0280 | 0.0219 |
| Classification | feature | net_to_gross_total | 0.0047 | 0.0163 | 0.0187 | 0.0132 |
| Classification | feature | spend_90d | 0.0041 | 0.0080 | 0.0124 | 0.0082 |
| Classification | feature | purchase_count_365d_to_prior | 0.0017 | 0.0079 | 0.0044 | 0.0047 |
| Classification | feature | days_since_previous_purchase | 0.0016 | 0.0052 | 0.0034 | 0.0034 |
| Classification | feature | prior_mean_purchase_value | 0.0013 | 0.0030 | 0.0025 | 0.0023 |
| Classification | feature | relative_gap_variability | 0.0009 | 0.0025 | 0.0027 | 0.0020 |
| Classification | feature | Total a Pagar | -0.0017 | 0.0018 | 0.0041 | 0.0014 |
| Classification | feature | payable_to_net_total | 0.0018 | 0.0002 | 0.0000 | 0.0007 |
| Classification | feature | spend_90d_to_180d | -0.0004 | 0.0013 | 0.0006 | 0.0005 |
| Classification | feature | spend_180d_to_prior | 0.0003 | -0.0002 | 0.0001 | 0.0001 |
| Classification | feature | has_gap_history | -0.0006 | -0.0019 | 0.0002 | -0.0008 |
| Classification | feature | current_total_per_detail | -0.0031 | 0.0005 | -0.0002 | -0.0010 |
| Classification | group | spending_and_frequency_windows | 0.1131 | 0.1167 | 0.1191 | 0.1163 |
| Classification | group | customer_history | 0.0890 | 0.0946 | 0.0839 | 0.0892 |
| Classification | group | current_order | 0.0076 | 0.0257 | 0.0198 | 0.0177 |
| Regression | feature | prior_spend_per_tenure_day | 359.5373 | 357.7510 | 338.8000 | 352.0294 |
| Regression | feature | spend_90d | 143.2747 | 194.5343 | 149.2118 | 162.3403 |
| Regression | feature | prior_purchase_count | 176.6366 | 131.2638 | 91.9086 | 133.2697 |
| Regression | feature | prior_mean_purchase_value | 65.1825 | 90.8653 | 91.3820 | 82.4766 |
| Regression | feature | purchase_count_90d | 84.4125 | -10.6599 | 21.9715 | 31.9081 |
| Regression | feature | Total a Pagar | 2.3096 | 27.6054 | 18.2322 | 16.0491 |
| Regression | feature | relative_gap_variability | 9.6451 | -8.2650 | 24.2332 | 8.5378 |
| Regression | feature | days_since_previous_purchase | 13.4283 | 2.0692 | 0.5359 | 5.3445 |
| Regression | feature | has_gap_history | -1.5721 | -2.6619 | -0.9012 | -1.7117 |
| Regression | group | customer_history | 648.6248 | 769.5220 | 647.9921 | 688.7130 |
| Regression | group | spending_and_frequency_windows | 269.0529 | 242.8093 | 214.2291 | 242.0304 |
| Regression | group | current_order | 2.8097 | 24.9785 | 23.0245 | 16.9376 |

Full precision, per-fold values and configuration are in `validation_importance.json` and its metadata file.
