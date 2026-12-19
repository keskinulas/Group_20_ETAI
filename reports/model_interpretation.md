# Current model interpretation

The deployed model pair is numeric Logistic Regression (17 raw inputs, C=0.1, threshold 0.45) and Extra Trees (9 raw inputs, 100 trees, min_samples_leaf=5, max_features=1.0). Both retain their fitted missingness indicators. Earlier categorical examples and 0.41 thresholds describe historical models.

## Reproduction

```bash
python main.py train
python main.py explain --input examples/predict_one_existing_customer.json
python main.py validation-importance
```

`explain` produces training-row individual and grouped permutation CSVs and local SHAP JSON. `validation-importance` fits separate pipelines on earlier rows and measures importance on later validation rows; it does not overwrite the deployed models. The validation dates have already informed selection, so this is not an independent final test.

## Meaning of the outputs

- Individual permutation importance measures the change in ROC AUC or MAE after shuffling one raw feature. Related derived predictors can contain shared information; shuffling can break their relationships.
- Grouped permutation shuffles a group with one row ordering, preserving relationships within that group. It can still break relationships between groups. `has_gap_history` is customer history. Calendar encodings belong to calendar for the historical engineered model; the deployed numeric view does not use them.
- Numeric Logistic Regression uses correlation-aware Linear SHAP with an Impute masker and 1,000 sampled permutations on fitted transformed inputs. Base plus contributions reconstructs log-odds. Apply the sigmoid to the total to obtain a probability; do not apply it to each contribution and add.
- Extra Trees uses path-dependent Tree SHAP in euros conditional on returning. The two models' contributions cannot simply be added to explain probability times conditional spending.
- Five permutation repeats measure shuffle variation, not full sampling or deployment uncertainty. The outputs describe model behavior, not causes or effects of marketing interventions.

## Current existing-customer example

Generated from `examples/predict_one_existing_customer.json`. Column meanings differ between tasks: the classifier prediction is a probability while its explained total is log-odds; the regressor prediction and explained total are euros.

| Task | Prediction | Base | Explained total | Contribution scale |
| --- | ---: | ---: | ---: | --- |
| Classification | 0.752420 | 0.452721 | 1.111564 | log_odds |
| Regression | 888.345626 | 1921.531650 | 888.345626 | EUR |

The JSON contains all contributions and feature names. Additivity was checked for both tasks; classifier reconstruction also agrees with the sigmoid of the total. These are one customer's local contributions, not a global ranking.

## Evaluation limits

Training-row importance can reflect fitted behavior without generalizing. Validation importance is a stronger sensitivity check, but its periods are reused development data. Customer-separated folds answer a different question from time-ordered folds. Neither establishes causation, independent final performance or guaranteed accuracy for the 196 returners whose spending labels are missing.
