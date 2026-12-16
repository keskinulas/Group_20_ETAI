# Classification threshold selection

## Protocol

The selected model from the previous tuning step is `LogisticRegression` with parameters `{'C': 0.1}`. Out-of-fold probabilities were generated on the first 4 expanding temporal folds, using the same 90-day gap and preprocessing pipeline. The final chronological fold was excluded from threshold selection. Thresholds from 0.20 to 0.80 were searched in steps of 0.01; selection maximizes mean fold F1. Ties are resolved by choosing the threshold closest to 0.50. Average Precision and ROC AUC do not depend on the decision threshold and are included as unchanged probability-ranking metrics.

## Mean metrics across development folds

| Setting | Threshold | F1 | Precision | Recall | Average Precision | ROC AUC |
|---|---:|---:|---:|---:|---:|---:|
| Configured 0.50 | 0.50 | 0.7397 | 0.7767 | 0.7072 | 0.8455 | 0.7919 |
| Selected | 0.41 | 0.7551 | 0.7191 | 0.7957 | 0.8455 | 0.7919 |

## Per-fold classification metrics

| Setting | Fold | F1 | Precision | Recall |
|---|---:|---:|---:|---:|
| Configured 0.50 | 1 | 0.7310 | 0.7797 | 0.6880 |
| Configured 0.50 | 2 | 0.7834 | 0.7822 | 0.7845 |
| Configured 0.50 | 3 | 0.6847 | 0.7292 | 0.6454 |
| Configured 0.50 | 4 | 0.7597 | 0.8156 | 0.7111 |
| Selected | 1 | 0.7572 | 0.7379 | 0.7775 |
| Selected | 2 | 0.7684 | 0.7087 | 0.8391 |
| Selected | 3 | 0.7171 | 0.6810 | 0.7572 |
| Selected | 4 | 0.7778 | 0.7488 | 0.8090 |

Selected threshold on development folds: **0.41** (mean F1 0.7551). This is a development result, not a final unbiased performance estimate. The final threshold should be frozen before the separate final evaluation.
