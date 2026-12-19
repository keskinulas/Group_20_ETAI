# Group_20_ETAI

ETAI group project, 2026/27. For each purchase, predict whether the customer returns within 90 days and spending conditional on returning.

## Setup

The verified runtime is Python 3.12.10. Run commands from the repository root.

Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-lock.txt
```

macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
```

`requirements.txt` contains compatible ranges; the lock file records the validated package versions. macOS instructions are provided, but the latest execution checks were on Windows.

Keep `train.csv`, `test.csv`, `clientes.csv` and `sample_submission.csv` under `data/raw/`. Paths and scientific choices are configured in `config.yaml`. The original CSVs are preserved.

## Train and use the models

```bash
python main.py train
python main.py predict-batch
python main.py predict-one --input examples/predict_one_existing_customer.json
python main.py predict-one --input examples/predict_one_new_customer.json
python main.py explain --input examples/predict_one_existing_customer.json
```

Add `--config path/to/config.yaml` to use another configuration. `train` starts from raw data, regenerates the cleaned and engineered CSVs, and saves both pipelines under `models/`. Prediction and explanation load the saved pipelines without fitting again. Scientific configuration changes are checked against saved model metadata; retrain deliberately after changing a retained model.

The retained models remain:

- Classification: Logistic Regression, 17 numeric inputs (All ratios), median imputation with missingness indicators, Yeo-Johnson PowerTransformer, C=0.1 and threshold 0.45.
- Regression: Extra Trees, pace/regularity inputs, median imputation with missingness indicators, 100 trees, min_samples_leaf=5 and max_features=1.0. Fit only on actual returners with observed spending.

The 17-feature numeric candidate at 0.45 passed all seven checks against the 69-feature reference at 0.35. Mean temporal F1 rose from 0.7479 to 0.7569. Customer-grouped F1 fell by 0.00491, just within the 0.005 margin. We adopted the numeric model. The comparison labels the previous model as `retained` and the deployed model as `numeric`. See [the paired comparison](reports/classifier_comparison.md).

### Outputs

- `outputs/kaggle_submission.csv`: ID and binary repeat_purchase_90d for every test row, in input order.
- `outputs/spending_predictions.csv`: ID, repeat_purchase_90d and spend_next_90d for predicted returners only.
- `outputs/expected_spending.csv`: every ID, return probability, conditional spending and probability times conditional spending.

The batch path refreshes and rereads intermediate CSVs, retaining the existing numerical boundaries. Expected spending is calculated even below the decision threshold. Summing overlapping 90-day forecasts for the same customer can double count revenue.

A single-purchase JSON must include `Total a Pagar`, may contain known purchase/history/category fields, and must not contain targets. Missing predictors are imputed by the saved pipeline. Customer attributes are joined when available; unmatched customer IDs still work. The response includes probability, decision, conditional spending and expected spending. Gated spending is null for a negative decision.

Run `python main.py validation-importance` after `train` to produce [validation permutation importance](reports/validation_importance.md). The command fits six temporary pipelines on the cleaned training data and scores individual features and groups in three later periods. Positive values show ROC AUC lost or additional MAE in euros after shuffling. The JSON includes within-period standard deviations across five shuffles.

The `explain` command writes training-row permutation importance (individual and grouped) and local SHAP files under `outputs/explanations/`. Logistic contributions are correlation-aware log-odds; apply the sigmoid to the reconstructed total. Extra Trees contributions are conditional euros. See `reports/model_interpretation.md` for assumptions and limitations.

## One development workflow

```bash
python main.py clean
python main.py feature
python main.py evaluate
```

`evaluate` and the main notebook use the same functions in `src/experiments.py`. The procedure is:

1. Compare existing feature views using fixed Random Forest probes.
2. Compare five classifiers and four regressors on the selected numeric views.
3. Tune the leading family with the existing parameter grids.
4. Select the classification threshold using mean fold F1.
5. Evaluate the separately retained deployment pair.

The classifiers are Random Forest, Logistic Regression, Extra Trees, Gradient Boosting and Histogram Gradient Boosting. Regression compares the four corresponding tree families. Search results do not overwrite the retained deployment choices. We selected max_features=1.0 after the paired Extra Trees comparison.

Three expanding chronological development periods use the original strict boundary: training purchase date + 90 days must be earlier than validation start. Preprocessing is fitted inside each training fold. Regression covers observed actual returners, and metrics are computed in euros. Fold means are unweighted; threshold tie-breaking is preserved.

Results, full-precision fold tables, selected configurations and environment metadata are written beside `reports/modeling_results.json`. The readable companion is `reports/modeling_results.md`.

## Focused supporting analyses

```bash
python main.py evaluate-customers
python main.py tune-classifier
python main.py compare-regressors
python main.py compare-scalers
python main.py compare-classifiers
python main.py analyze-business
python main.py assess-noise
```

- `evaluate-customers`: five GroupKFold splits for the retained pair only. This tests sensitivity to separating customers; it is not chronological deployment assessment or another model search.
- `compare-scalers` compares PowerTransformer and StandardScaler at 0.45. [Results](reports/scaler_comparison.md) support keeping PowerTransformer. [The geography check](reports/geography_check.md) shows that the numeric pipelines give identical predictions without the customer join.
- `compare-regressors` compares Extra Trees on identical periods and customer groups. [Results](reports/regressor_comparison.md) favor 1.0 on mean RMSE in both protocols, with lower RMSE in two of three periods and two of five customer folds. We adopted 1.0.
- `tune-classifier` uses the engineered training CSV produced by `train` and the previous 69-feature preprocessing from `classifier_trial.reference`. It compares C by mean temporal ROC AUC and thresholds by mean F1. See [the tuning table](reports/classifier_tuning.md) and [out-of-fold predictions](reports/classifier_tuning_oof.csv). C=0.1 ranked first. At this C, 0.35 improved mean F1 from 0.74645 to 0.74792 versus 0.41, raising recall and reducing precision. This established the previous reference threshold. The numeric model uses its own 0.45 cutoff. The command leaves models and submissions unchanged.
- `compare-classifiers`: reproduces the numeric classifier trial without modifying config or artifacts. Temporal and customer mean F1/AUC losses must each be at most 0.005; each temporal-period F1 loss must be at most 0.02. The customer margin is a conservative addition to the temporal acceptance criteria, declared before execution.
- `analyze-business`: compares errors for no-history, established and historically high-spending purchases. High-spend thresholds are learned from each training period only. The objective is identifying groups where forecasts need more cautious business use, without clustering or expert models.
- `assess-noise`: a paired temporal ablation of random_noise using fixed numeric Random Forest probes for both tasks. Interpret differences across periods; do not infer universal uselessness from one average.

The broad five-scaler grids, separate direct/log-target temporal runner, nested search and KMeans/GMM/mixture-of-experts experiment have been retired. Their snapshots remain historical records, not scores for the current workflow. `evaluate-temporal` and `evaluate-nested` are no longer supported commands.

## Cleaning and features

`clean` writes cleaned train/test/customer CSVs and a cleaning audit. Training-only duplicate/empty-record removal, numeric/cross-column rules and customer reconstruction are unchanged. Invalid predictor values become missing, rather than target values being fabricated. Customer IDs are validated against duplicate joins.

When clientes.csv exists, its configured geographic relationships are reconstructed only for unambiguous matches, then selected fields are joined to purchase rows. If absent, use_customers=false permits skipping it; true requires the file. This flag does not disable a customer file that exists.

`feature` retains row-wise historical ratios, window differences and calendar encodings, excluding identifiers, date, noise and targets from deployed model inputs. Features use the current purchase, its supplied history and customer data; no other test row is used to predict a purchase. Geographic reconstruction and intermediate CSV schemas remain unchanged in this scope reduction.

## Repository and study route

- `src/data.py`, `src/preprocessing.py`: loading, cleaning, customer joins and CSV boundaries.
- `src/features.py`, `src/modeling.py`: feature definitions and pipeline construction.
- `src/evaluation.py`, `src/experiments.py`: shared mechanics and the single development procedure.
- `src/terminal.py`, `src/explanations.py`: deployment and interpretation.
- `src/reporting.py`: JSON, readable summaries and configuration/runtime metadata.
- `notebooks/data_audit.ipynb`: relevant EDA and cleaning evidence.
- `notebooks/baseline_models.ipynb`: baseline/ratio evidence and the shared main workflow.
- `notebooks/baseline_categorical_ablation.ipynb`: paired categorical feature evidence.
- `reports/README.md`: current versus historical evidence.

For the defense, follow raw purchase -> cleaning -> features -> fitted preprocessing/model -> probability/conditional spending -> decision/expected spending -> explanations. Then explain validation, selection and the focused business objective. Each member should understand the full chain.

## Verification and limitations

```bash
python -m unittest discover -s tests -v
```

`reports/scope_simplification_verification.md` records before/after checks for this scope reduction. `reports/refactoring_verification.md` is the earlier structural-refactor audit. Tests for retired grid/nested behavior were replaced with tests for the active protocol and classifier acceptance guards; safeguards against leakage and retraining remain.

All development dates have previously been inspected. Their results and threshold gains are not independent final performance estimates. Customer-grouped folds answer a different question from time-ordered folds. Training-row permutation importance and SHAP describe fitted behavior, not causation or unseen performance. Historical replay must not be relabeled as an untouched holdout.

## Submission

Use `Group20_ETAI_2627.zip`, include relevant decision-making code and the final Kaggle CSV matching the current pipeline, and provide the repository link, README, configuration and requirements. `outputs/` and `models/` are ignored by Git: include required deliverables deliberately. A working local pipeline does not establish that an external Kaggle submission has been made.
