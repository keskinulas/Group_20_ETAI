# Selected-model interpretation and evaluation limits

## Running the explanations

Train the retained models and then generate global and individual explanation
files:

```bash
python main.py train --config config.yaml
python main.py explain --config config.yaml --input purchase.json
```

The command saves `outputs/explanations/global_permutation_importance.csv` and
`outputs/explanations/local_explanations.json`. Both files include results for
classification and spending regression.

## What the outputs mean

- Global importance permutes one input column at a time over the full labeled
  training rows. Classification importance is the decrease in ROC AUC;
  regression importance is the decrease in negative MAE (equivalently, the
  increase in MAE). `importance_mean` and `importance_std` summarize five
  permutations.
- Individual explanations replace one feature at a time in the specified
  purchase with that feature's training median (numeric) or mode (categorical).
  `output_delta` is the original model output minus the output after that
  replacement: probability for classification, predicted spending for
  regression. Results do not sum to the original prediction.
- These are model-behavior diagnostics, not causal effects. Correlated features,
  interactions and unrealistic median/mode combinations can affect the
  interpretation. Global importances are measured on rows used to fit the final
  pipelines, so they describe fitted-data reliance and are not validation
  performance.

The regression model predicts spending conditional on an observed return
(`spend_next_90d` is trained only on positive classification labels with an
observed spending target). Batch spending is exported only for purchases
classified as returning.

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
