# Selected-model interpretation and evaluation limits

## Running the explanations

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

The retained Extra Trees regressor's temporal development result (R² about
`0.467`, MAE about €1,264 and RMSE about €2,178) uses the already inspected
development periods. It is conditional on actual returners and should not be
presented as an independent estimate of deployment performance. A future
assessment should freeze models and threshold before evaluating on a genuinely
untouched temporal holdout, and report customer-aware uncertainty and the
conditional regression population.
