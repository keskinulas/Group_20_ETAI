# Group_20_ETAI - 90-day repeat purchase and spending

Project for ETAI 2026/27, Everything & Then Some, Ltd.

Team: Ulas Keskin (20260612), Antonio Favila Vieira (20260490), Michele De Zotti (20260570).

The pipeline predicts whether a customer will purchase again within 90 days and estimates spending conditional on returning. The final configuration uses Logistic Regression with engineered numerical and categorical inputs, PowerTransformer, C=0.1 and threshold 0.35; spending uses Extra Trees with the Pace and regularity features.

## Setup

Run commands from the repository root with Python 3.12.

Windows:

```powershell
python --version  # Python 3.12 required
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-lock.txt
```

macOS/Linux:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
```

## Train and predict

```bash
python main.py train
python main.py predict-batch
python main.py predict-one --input examples/predict_one_existing_customer.json
python main.py predict-one --input examples/predict_one_new_customer.json
python main.py explain --input examples/predict_one_existing_customer.json
```

`train` prepares raw data, creates features and saves both fitted models. Prediction and explanation load the saved models and never retrain. All commands accept `--config path/to/config.yaml`.

For data exploration, preparation can also run separately:

```bash
python main.py clean
python main.py feature
```

## Outputs

- `models/classification.joblib` and `models/regression.joblib`: fitted pipelines and input configuration needed for inference.
- `outputs/kaggle_submission.csv`: ID and binary `repeat_purchase_90d` for every test purchase, preserving test order.
- `outputs/spending_predictions.csv`: ID, `repeat_purchase_90d` and conditional `spend_next_90d` for predicted returners.
- `outputs/expected_spending.csv`: probability, conditional spending and probability times conditional spending for all test purchases.
- `outputs/explanations/`: individual and grouped permutation importance CSVs and local SHAP contributions in JSON.

Single-purchase JSON input must include `Total a Pagar`. Customer history is optional; missing predictors are handled by the fitted preprocessing. Target fields must not be supplied. IDs, the raw date, targets and `random_noise` are excluded from model inputs; calendar features are derived from the date.

Expected spending equals repeat-purchase probability times conditional spending. SHAP contributions explain classifier log-odds and conditional spending separately. They do not directly explain expected spending or establish causal effects. Global permutation importance uses training rows and describes fitted behavior, not independent validation performance.

## Configuration and data

Paths, seed, model choices, hyperparameters, threshold, cleaning rules and feature selection are in `config.yaml`. Raw files under `data/raw/` are preserved. Regression uses observed amounts among actual returners; unknown spending is never replaced with zero.

The notebooks retain data exploration and the temporal categorical-feature and random-noise comparisons. They display their calculations without saving separate analysis files. Run `clean` before opening them. The terminal entry point contains only the final training, prediction and explanation workflows.

## Reproduce model selection and validation

```bash
python main.py clean
python -m jupyter nbconvert --to notebook --execute notebooks/model_selection.ipynb --inplace --ExecutePreprocessor.timeout=1200
```

`model_selection.ipynb` keeps the executed tables and conclusions for five classifiers, four regressors, feature ablations, all declared tuning grids, logistic preprocessing and thresholds, and the exact deployed pair. All candidates use the same expanding temporal periods with a strict 90-day gap; preprocessing is fitted inside each training fold. Customer-disjoint folds provide a separate sensitivity check for the classification and regression proposals. The notebook also analyzes validation errors by history and spending group. It saves no models or separate analysis files and never changes the deployment selection.

Assessment choices are under `assessment` in YAML. Classification ranking uses ROC AUC, operating-threshold proposals use F1 within an AUC tolerance, and regression selection uses RMSE with MAE and R² alongside it. These dates have already informed development, so the scores are not an independent test and small improvements are not significance tests. A proposal passing a decision margin still needs an explicit deployment decision.

Customer enrichment is explicitly enabled by `data.use_customers: true`, matching the deployed geography inputs. Set it to `false` to disable the join, then rerun training and prediction. Model defaults in `modeling.parameters`, including Logistic Regression `max_iter`, are applied before overrides in `modeling.selected.*.parameters`. Changes to enrichment or fitted-model settings require retraining; predictions never do that automatically.

The executed development notebook reproduces the deployed classifier's mean AUC 0.8016 and F1 0.7479, and Extra Trees RMSE EUR 2,150.01, MAE EUR 1,247.70 and R² 0.4818. The numeric classifier fails the inherited customer-F1 margin. Expanded regression tuning identifies a Gradient Boosting proposal with temporal RMSE EUR 2,126.27 and customer-disjoint RMSE EUR 1,968.72 (incumbent: EUR 2,015.61). This proposal is documented explicitly; deployment still uses the configured Extra Trees. These are development comparisons, not Kaggle test scores.

## Regression feature comparison

The executed model-selection notebook compares the same feature views within Random Forest and the deployed Extra Trees. Training rows, validation periods, seed and each algorithm's parameters stay fixed; imputation is fitted inside each training fold. Values below are equal-weight means of the three development periods.

| Model | Features | Inputs | RMSE (EUR) | MAE (EUR) | R² |
|---|---|---:|---:|---:|---:|
| Random Forest | Baseline | 6 | 2377.80 | 1460.71 | 0.3606 |
| Random Forest | All ratios | 17 | 2232.83 | 1286.81 | 0.4393 |
| Random Forest | Pace and regularity | 9 | 2182.48 | 1264.34 | 0.4651 |
| Extra Trees | Baseline | 6 | 2262.60 | 1375.45 | 0.4251 |
| Extra Trees | All ratios | 17 | 2208.86 | 1282.55 | 0.4511 |
| Extra Trees | Pace and regularity | 9 | 2150.01 | 1247.70 | 0.4818 |

For Extra Trees, the final nine-input view reduces baseline RMSE by about 4.98% and improves RMSE in all three periods. It contains the six baseline variables, two engineered ratios (gap variability and historical spending per tenure day), and one history-availability indicator. This supports that feature set, without isolating each ratio's contribution or establishing independent test performance. The deployed models remain Logistic Regression and Extra Trees.

## Dependencies

`requirements.txt` lists the 10 direct dependencies needed by the pipeline and notebook commands, pinned to the validated versions. `requirements-lock.txt` keeps their 59 required packages from the tested Windows/Python 3.12 environment, including indirect dependencies. Both retain the existing numerical-library versions; the lock no longer includes unrelated packages from the larger development environment. pip resolves any additional platform-specific dependencies on macOS/Linux automatically.

JupyterLab, matplotlib, seaborn and reportlab are not required by the current code. Notebook execution through `python -m jupyter nbconvert` remains supported; a JupyterLab browser interface is optional and is not included in the required environment. The lock is a tested Windows snapshot, not proof of a clean installation on every platform.
