# Previous versus simplified models

Both solutions use the same cleaned rows and identical folds within each protocol. Models, parameters, features and thresholds were frozen before this run. No retuning was performed. These are previously inspected development periods, not independent final performance.

Previous: 67-feature Logistic Regression C=0.1 with PowerTransformer and threshold 0.41; 67-feature Random Forest with 200 trees, min_samples_leaf=5 and max_features=0.75.

Simplified: notebook-selected Logistic Regression with all core ratios, StandardScaler and threshold 0.45; Extra Trees with pace/regularity features and the parameters in modeling_results.json.

## Notebook periods

### Classification

| Version | roc_auc | average_precision | f1 | precision | recall | f1_at_050 |
|---|---:|---:|---:|---:|---:|---:|
| Previous | 0.8013 ± 0.0231 | 0.8428 ± 0.0389 | 0.7521 ± 0.0270 | 0.7083 ± 0.0246 | 0.8022 ± 0.0360 | 0.7391 ± 0.0413 |
| Simplified | 0.7974 ± 0.0141 | 0.8320 ± 0.0350 | 0.7506 ± 0.0268 | 0.6828 ± 0.0333 | 0.8343 ± 0.0282 | 0.7455 ± 0.0181 |

### Regression

| Version | mae | rmse | r2 |
|---|---:|---:|---:|
| Previous | 1276.3528 ± 35.8361 | 2189.6436 ± 193.0491 | 0.4525 ± 0.0497 |
| Simplified | 1263.7039 ± 106.8950 | 2178.2571 ± 327.5049 | 0.4674 ± 0.0447 |

## Previous five folds

### Classification

| Version | roc_auc | average_precision | f1 | precision | recall | f1_at_050 |
|---|---:|---:|---:|---:|---:|---:|
| Previous | 0.7901 ± 0.0244 | 0.8468 ± 0.0322 | 0.7576 ± 0.0213 | 0.7191 ± 0.0236 | 0.8011 ± 0.0298 | 0.7427 ± 0.0334 |
| Simplified | 0.7883 ± 0.0189 | 0.8394 ± 0.0290 | 0.7569 ± 0.0240 | 0.6995 ± 0.0341 | 0.8260 ± 0.0270 | 0.7514 ± 0.0188 |

### Regression

| Version | mae | rmse | r2 |
|---|---:|---:|---:|
| Previous | 1245.0684 ± 130.0353 | 2077.3645 ± 418.2736 | 0.4673 ± 0.0847 |
| Simplified | 1228.2995 ± 145.9361 | 2076.8569 ± 473.4369 | 0.4762 ± 0.0684 |

## Interpretation

Compare versions only within the same protocol and task. Lower MAE/RMSE and higher ROC AUC, AP, F1 and R² indicate better scores. Threshold changes trade precision against recall. Fold variability and the previously reused development data limit any claim of generalization or significance.

This compares different modeling solutions, not solely Python refactoring. See the notebook and per-fold CSV for the exact executable comparison.
