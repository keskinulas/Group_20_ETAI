# Cleaning decisions and missing spending outcomes

Reproduce the counts by executing `notebooks/data_audit.ipynb` from a fresh kernel after `python main.py clean`. The notebook cross-checks the raw/processed CSVs, config and cleaning audit, and exports `cleaning_decisions.json`.

| Observation | Count | Decision and impact |
|---|---:|---|
| Raw purchases | 6,534 | Original input preserved |
| Missing date and all three required totals | 65 | Exclude unusable purchases |
| Raw duplicate IDs / exact duplicate rows | 0 / 0 | The 65 exclusions are not duplicates |
| Cleaned purchases with binary labels | 6,469 | Retain for classification |
| Nonpositive Custo | 486 | Missing predictor, retained purchase; avoid artificial margins |
| Negative recency | 16 | Missing predictor, retained purchase; negative elapsed time is invalid |
| Actual returners | 3,621 | All remain useful for classification |
| Observed returner amounts | 3,425 | Conditional regression training/evaluation population |
| Missing returner amounts | 196 | Unknown labels, never zero-filled or imputed |

## Selective missingness

Unknown amounts affect 5.41% of returners. Rates differ by history: 30/201 (14.93%) for no prior purchases and 166/3,420 (4.85%) for established customers. Missingness is 0.86%, 3.53% and 11.37% across the existing development periods. By year, 2024 has 53/456 (11.62%) and 2025 has 24/49 (48.98%). The latter denominator is small.

These comparisons show different observation rates, not their cause. If observation depends on unobserved spending, regression scores on complete cases can be biased. Missing cases cannot be assigned a verified amount from these data. Retain the binary outcome for classification; report regression performance as conditional on actual returners with an observed amount.

Predictor corrections and unavailable targets are different problems. Multiple cleaning rules can affect one row, so rule counts must not be summed to infer exclusions. Learned imputation remains inside each training fold. No cleaning rules, raw values, model families, hyperparameters or acceptance margins were changed by this documentation work.
