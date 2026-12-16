# Final model performance | Group 20

The geographic classifier identified more returning purchases with a small
loss in precision. F1 improved in all four development blocks and in the
historical replay. The gains were modest. The spending model stayed fixed.

## Historical replay

The last 1,298 purchases span 17 June 2023 through 15 February 2025.
Training ended on 18 March 2023. Earlier experiments examined these dates,
so the replay cannot establish independent test performance.

| Metric | Previous | Combined geography |
|---|---:|---:|
| ROC AUC | 0.79556 | 0.79585 |
| F1 | 0.77521 | 0.77825 |
| Precision | 0.73928 | 0.73853 |
| Recall | 0.81481 | 0.82248 |
| Brier score | 0.18136 | 0.18104 |
| Conditional spending RMSE | €2,503.99 | €2,503.99 |
| Conditional spending MAE | €1,288.75 | €1,288.75 |
| Conditional spending R² | 0.41189 | 0.41189 |
| Expected spending RMSE | €2,040.98 | €2,038.00 |
| Expected spending MAE | €967.60 | €968.96 |

Conditional spending uses the 694 returners with observed amounts.
Expected spending multiplies the probability by the conditional estimate
for every row. Evaluation treats non-returners as zero and excludes 89
returners without amounts, leaving 1,209 rows. Expected spending RMSE fell
slightly while MAE rose. The change offers no clear spending advantage.

## Development results

Unweighted means over four chronological validation blocks of 628 rows each.

| Metric | Previous | Combined geography |
|---|---:|---:|
| ROC AUC | 0.77956 | 0.78252 |
| F1 | 0.74192 | 0.74846 |
| Precision | 0.70420 | 0.69941 |
| Recall | 0.78488 | 0.80595 |
| Brier score | 0.18999 | 0.18853 |
| Conditional spending RMSE | €1,966.81 | €1,966.81 |
| Conditional spending MAE | €1,229.11 | €1,229.11 |
| Conditional spending R² | 0.40918 | 0.40918 |
| Expected spending RMSE | €1,575.20 | €1,574.12 |
| Expected spending MAE | €860.76 | €863.43 |

## Protocol and delivery checks

Run `python -m src.final_evaluation` after cleaning. The paired evaluation
refits both fixed classifiers in each training block, preserving a 90-day
gap. Both use logistic regression with C=0.1 and threshold 0.41. The new
pipeline adds two smoothed return rates and relative regional spend to
the existing 67 predictors. Geographic averages use training history at
least 90 days older than each purchase. The conditional Extra Trees model
uses 100 trees, max_features=0.75 and min_samples_leaf=5.

The production fit used 6,469 rows for classification and 3,425 for
regression. All 986 unlabeled test IDs retained their input order, with
714 predicted returns. The expected spending formula was checked across
all rows. Single and batch outputs agreed on examples above and below the
threshold. SHAP totals recovered classifier log-odds and conditional euros.
The full test suite passed 29 tests.

[Fold results](final_evaluation.csv) · [Configuration and package versions](final_evaluation.metadata.json)
