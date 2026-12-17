# Current model-family comparison

This scorecard summarizes the current outputs of
[`notebooks/baseline_models.ipynb`](../notebooks/baseline_models.ipynb) and
the candidate builders in `src/modeling.py`. It covers five classifiers and
four regressors as required by the project brief.

## Evaluation protocol

The notebook selects one feature view per task (`All ratios` for classification
and `Pace and regularity` for regression), then evaluates every configured
candidate on the same three expanding temporal development periods. Each split
uses a 90-day gap, and preprocessing is fitted only on its training rows.
Regression scores use purchases with an observed spending target and a positive
repeat-purchase label.

| Validation period | Training rows | Validation rows | Spending rows |
|---|---:|---:|---:|
| 2021-07-31 to 2022-07-13 | 3,709 | 646 | 344 |
| 2022-07-13 to 2023-06-17 | 4,424 | 644 | 301 |
| 2023-06-17 to 2025-02-16 | 5,024 | 1,298 | 694 |

The ranking tables report equal-weight means across these three periods.
Classification is ranked by ROC AUC; regression is ranked by RMSE (lower is
better).

## Classification

Feature view: `All ratios`.

| Rank | Classifier | ROC AUC | Average precision | Accuracy | F1 |
|---:|---|---:|---:|---:|---:|
| 1 | Logistic Regression | 0.804 | 0.844 | 0.722 | 0.748 |
| 2 | Extra Trees | 0.799 | 0.837 | 0.723 | 0.752 |
| 3 | Random Forest | 0.792 | 0.829 | 0.720 | 0.751 |
| 4 | Gradient Boosting | 0.779 | 0.825 | 0.705 | 0.730 |
| 5 | Histogram Gradient Boosting | 0.778 | 0.824 | 0.705 | 0.728 |

## Regression

Feature view: `Pace and regularity`. RMSE and MAE are in euros.

| Rank | Regressor | RMSE (€) | MAE (€) | R² |
|---:|---|---:|---:|---:|
| 1 | Extra Trees | 2,150.01 | 1,247.70 | 0.482 |
| 2 | Random Forest | 2,182.48 | 1,264.34 | 0.465 |
| 3 | Gradient Boosting | 2,231.81 | 1,301.36 | 0.441 |
| 4 | Histogram Gradient Boosting | 2,288.55 | 1,332.78 | 0.410 |

## How to interpret these results

The comparison uses the configured candidate pipelines and feature views; it
does not score the final retained models as an untouched test. The notebook
then tunes the leading family for each task. The active configuration retains
Logistic Regression with `C=0.1` and threshold `0.41`, and Extra Trees with
`max_features=0.75` and `min_samples_leaf=5`. These final settings must not be
confused with the untuned family-comparison candidates or their scores above.

All three periods have been inspected during feature/model selection. Treat
these as development results, not independent final performance estimates.
The notebook also contains the tuning and threshold-search outputs.

To regenerate, run `python main.py clean` and execute
`notebooks/baseline_models.ipynb` from top to bottom.
