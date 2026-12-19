# Selected-model interpretation and evaluation limits

> Historical examples below use 0.41. The deployed numeric classifier uses a 0.45 threshold. Its 17 inputs and three fitted missingness indicators produce 20 transformed terms. SHAP explains these terms in log-odds after median imputation and Yeo-Johnson scaling. The earlier categorical explanations below describe a previous model.

## Running the explanations

Both models group `has_gap_history` under `customer_history` for grouped
permutation importance. It indicates whether the customer's previous purchase
intervals have a recorded mean. Individual SHAP contributions are unchanged.

Train the retained models and then generate global and individual explanation
files:

```bash
python main.py train --config config.yaml
python main.py explain --config config.yaml --input purchase.json
```

The `explain` command writes three files under `outputs/explanations/`.

- `global_permutation_importance.csv` measures individual columns.
- `grouped_permutation_importance.csv` shuffles related columns together
  using the same row permutation within a group. Both CSVs summarize five
  repeats on fitted training rows. Larger drops in ROC AUC or increases in
  spending MAE indicate greater model reliance. Groups preserve internal
  relationships but can break dependencies across groups.
- `local_explanations.json` contains SHAP values for the requested purchase.
  Add all contributions to the base value to recover `explained_output`.
  Logistic regression uses LinearExplainer with a correlation-aware Impute
  masker and 1,000 sampled permutations. Each categorical variable enters
  as its fitted one-hot logit contribution. Apply the sigmoid to the total
  log-odds to recover the probability. Extra Trees uses path-dependent
  TreeExplainer in euros conditional on returning. Missingness indicators
  can appear separately. Neither explanation attributes the combined
  expected spending estimate.

These diagnostics describe fitted model behavior. They cannot establish
causation or measure performance on unseen rows.

Calendar encodings (`month_sin`, `month_cos`, `dow_sin`, `dow_cos`) belong to
the `calendar` permutation group, alongside legacy calendar names. They are
shuffled together, separately from `current_order`. Correcting their previous
group assignment changes grouped permutation importance values, while model
predictions, individual-column importance and local SHAP calculations remain
unchanged. Regenerate the grouped importance CSV with the `explain` command;
historical scope-verification outputs predate this correction.

## Current SHAP example

The current run explained one row from the processed test set. The
classification model predicted a repeat-purchase probability of `0.978`
(threshold `0.41`); its SHAP values sum with the base value to `3.786` log-odds.
The regression model predicted `€2,922.41` conditional on a return; its SHAP
values sum with the base value to that euro prediction.

| Classification feature | Contribution to log-odds |
|---|---:|
| `purchase_count_90d` | +0.408 |
| `payment_type` | -0.341 |
| `dow_sin` | -0.233 |
| `month_sin` | +0.226 |
| `Total Bruto` | +0.210 |

| Regression feature | Contribution (€) |
|---|---:|
| `prior_purchase_count` | +918.65 |
| `purchase_count_90d` | +715.70 |
| `prior_spend_per_tenure_day` | -348.26 |
| `prior_mean_purchase_value` | -286.11 |
| `relative_gap_variability` | +89.72 |

These are local contributions for one example, not global feature rankings or
performance metrics. `global_permutation_importance.csv` and
`grouped_permutation_importance.csv` provide complementary permutation-based
importance summaries in `outputs/explanations/`. The SHAP implementation
validates that the contributions reconstruct each model's explained output.

## Evaluation limitations

The selected models, features and `0.41` classification threshold were retained
after development data had already been inspected. The development periods are
therefore not independent final evaluation data. In particular, threshold
selection by development F1 makes the selected threshold's F1 optimistic as a
final estimate.

The row-shuffled KFold protocol can place purchases from the same customer in
training and validation. GroupKFold prevents that and shows lower classification
ROC AUC in the supplementary comparison (about `0.797` to `0.783` for its
HistGradientBoosting comparison). These comparison values do not directly score
the retained Logistic Regression. Grouped regression is especially variable:
the report shows fold R² for the HistGradientBoosting comparison around `0.244`
versus shuffled-fold R² around `0.523`, with some folds dominated by one
customer's spending.

The retained Extra Trees regressor's current temporal development result
(R² about `0.469`, MAE about €1,255 and RMSE about €2,178) uses the already
inspected development periods. It is conditional on actual returners and
should not be presented as an independent estimate of deployment performance.
A future assessment should freeze models and threshold before evaluating on a
genuinely untouched temporal holdout, and report customer-aware uncertainty and
the conditional regression population.
