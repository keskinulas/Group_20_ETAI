# Group_20_ETAI

ETAI group project — Group 20, academic year 2026/27.

Predict whether a customer will make another purchase within 90 days of the current transaction and how much they will spend during that period.

## Project status

The main modeling workflow is `notebooks/baseline_models.ipynb`. It compares five classifiers and four regressors, selects feature views, tunes the best family per task, and searches a classification threshold. Shared feature and candidate builders are in `src/modeling.py`; experiment settings are in `config.yaml`.

Cleaning, audits and evaluation metadata are implemented. Final saved-model training, batch/single-purchase prediction and explainability are still delivery work; this simplification does not claim that those requirements are finished.

## Setup

Python 3.11 is recommended. Run the following commands from the repository root.

### macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
mkdir -p data/raw
```

### Windows (PowerShell)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
New-Item -ItemType Directory -Force data/raw
```

If PowerShell blocks activation, install dependencies with `.\.venv\Scripts\python.exe -m pip install -r requirements.txt` and use `.\.venv\Scripts\python.exe` instead of `python` in subsequent commands.

## Data and repository structure

Place `train.csv`, `test.csv`, `sample_submission.csv` and the optional `clientes.csv` in the local `data/raw/` directory. Configure file paths and column names in `config.yaml`. Raw data, virtual environments, trained models and generated outputs are excluded from Git. All configuration paths are relative to the repository root.

Repository layout:

```text
notebooks/  # Exploration and the main baseline_models.ipynb workflow
src/        # Cleaning, features, shared model builders, diagnostic evaluations
reports/    # Development results, audit and configuration/environment snapshots
data/raw/   # Supplied CSV files
data/processed/  # Cleaned and engineered data
```

## Clean train and test data

```bash
python main.py clean --config config.yaml
```

The command reads the paths in `data.train_path` and `data.batch_path` and writes to the output paths in `cleaning`. By default, the cleaned CSVs are written to `data/processed/`. If `data.customers_path` exists, the same command also creates `data/processed/clientes.csv`. Train and test use the same column rules, and test retains its original row order. The optional duplicate rule applies to identical rows in train only.

The `cleaning` section controls numeric conversion, category normalization, valid ranges, and column removal for train/test. The `train_drop_if_all_missing` list removes train rows only when every listed purchase field is blank. Set it to `[]` to disable the rule. The default fields identify training records with no purchase date or current purchase totals. Other missing values remain blank in the cleaned CSVs. Any imputation fitted during model development should use the training partition.

- The original training and test files in `data/raw/` are preserved, while cleaned copies are created in `data/processed/`.
- Exact duplicate rows were removed only from the training dataset.
- Training records with no purchase date and no value in any configured purchase-total field were removed.
- Numeric columns stored as text were converted into numeric format, while invalid values were converted into missing values.
- Categorical columns were stripped of surrounding whitespace, and empty values were identified as missing values.
- The cleaning rules are configurable through `config.yaml`, ensuring consistent processing of both datasets.
- The customer preprocessing follows `notebooks/preprocessing_clientes_etai_project.ipynb`: it reconstructs missing geographic values only when the original data provides one unambiguous match, reports duplicate rows and `customer_id` values, keeps `customer_id`, `postal_area`, `municipality`, `country_or_region` and `commercial_region`, extracts the code from each retained geographic label, and fills remaining geographic missing values with `Unknown`. `cleaning.customer_duplicate_policy` controls handling of conflicting customer records (`error` by default); exact duplicate rows are controlled by `cleaning.drop_exact_duplicate_customer_rows`.
- When `clientes.csv` exists, the cleaning command preprocesses its configured columns, left-joins them into train and test by `customer_id`, and also writes the cleaned customer table to `data/processed/clientes.csv`. The customer output columns, geographic relationships and missing-value category are configurable in `cleaning`.
- The customer file is preprocessed whenever it exists. If it is absent, preprocessing is skipped when `data.use_customers` is false and reported as an error when that flag is true.
- The cleaning audit report path is configurable with `cleaning.audit_report_path`.

## Feature engineering

Generate the cleaned train/test feature files with:

```bash
python main.py feature --config config.yaml
```

Alongside the existing features, this derives historical spend and purchase-count differences for the 30–90, 90–180 and 180–365 day windows. These candidates use purchase history available at the current purchase date and are evaluated with the temporal validation command before being selected for final models.

## Selected models and terminal workflow

The notebook `notebooks/baseline_models.ipynb` retains the model comparison,
feature selection, tuning and threshold experiments. It is not required to train
or use the fixed selected models from the terminal:

```bash
python main.py train --config config.yaml
python main.py predict-batch --config config.yaml
python main.py predict-one --config config.yaml --input purchase.json
python main.py explain --config config.yaml --input purchase.json
```

`train` starts from raw train/test/customer data, runs the configured cleaning and
feature-generation functions, and fits the two fixed selections through
`build_selected_model`. It saves each fitted pipeline, its input column order,
selected parameters, full project configuration, threshold and runtime metadata
to the configured model paths. Classification uses all available binary labels;
spending regression uses only rows classified as returning with observed
`spend_next_90d`.

`predict-batch` uses the saved pipelines without fitting them again. It refreshes
the clean/feature CSVs from the raw inputs, writes a Kaggle CSV with one binary
`repeat_purchase_90d` decision for every test row, and writes a separate
`ID,repeat_purchase_90d,spend_next_90d` CSV for predicted returners only. The
decision threshold is loaded from the saved model artifact (currently `0.41`).
The Kaggle column order is checked against `sample_submission.csv`.

`purchase.json` must be a JSON object with the `Total a Pagar` current-purchase
value and any known purchase-time history/category fields used by the models.
Fields not provided are handled by the fitted pipeline's imputation. Do not
include either target. For example:

```json
{
  "ID": "new-purchase-1",
  "customer_id": "customer-42",
  "Total a Pagar": 558.11,
  "purchase_date": "2026-10-29",
  "prior_purchase_count": 2,
  "prior_total_spend": 858.30,
  "days_since_previous_purchase": 79,
  "purchase_count_90d": 1,
  "spend_90d": 349.49
}
```

`predict-one` prints the probability, the threshold-based binary decision, the
conditional spending estimate, and `spend_next_90d` (null when the customer is
not classified as returning). Optional customer attributes are joined when a
customer ID and the configured customer file are available.

`explain` writes `outputs/explanations/global_permutation_importance.csv` and
`outputs/explanations/local_explanations.json` for both selected models. Global
importance uses ROC AUC for classification and negative MAE for regression.
Individual explanations compare the purchase prediction with predictions where
each input feature is replaced, one at a time, by the training median or mode.
They are model-behavior diagnostics, not causal effects; correlated features and
interactions mean local deltas do not sum to the prediction.

The notebook reuses its original six baseline features, ten core ratios, three
chronological development periods and five/four candidate algorithms.
`modeling` in `config.yaml` controls these experiment settings. Numeric
preprocessing is fitted only on each training period.

The development search and retained model configuration are written to `reports/modeling_results.json`, with the exact YAML and key package versions in `reports/modeling_results.metadata.json`. Selection scores are development results: these periods have already been inspected and reused to choose features/models. They are not an independent final performance estimate. The classification comparison/tuning uses ROC AUC, regression uses RMSE, and the decision threshold uses mean fold F1 with precision/recall reported. Optional geography is an ablation, not automatically part of the numeric model selection.

`src/modeling.py` is the single definition of the notebook's feature views and candidate pipelines, so future training/prediction can import the same builders. The retained pair has one definition under `modeling.selected` in the YAML. `build_selected_model` reuses the existing feature/preprocessing functions to construct it: the previous classifier (67 engineered features, median numeric imputation, PowerTransformer, categorical imputation/one-hot encoding, Logistic Regression C=0.1, threshold 0.41) and the simplified regressor (Extra Trees, pace/regularity features, 100 trees, min_samples_leaf=5, max_features=1.0). The choice follows the paired comparison in `reports/comparison_before_after.md`. The notebook's final cell evaluates this pair with the existing temporal evaluator and records it separately from the exploratory search. Rerunning the search does not overwrite the retained choice.

## Supplementary evaluations

These commands preserve previous diagnostics, using the broader engineered feature matrix rather than the notebook's selected views:

```bash
python main.py feature --config config.yaml
python main.py evaluate --config config.yaml
python main.py evaluate-temporal --config config.yaml
```

`evaluate` compares row-shuffled and customer-grouped validation with five numeric scalers. `evaluate-temporal` compares chronological folds with a 90-day gap and direct/log-transformed regression targets. Both save reports and configuration/environment metadata. They are sensitivity analyses, not a second procedure for selecting the final notebook solution. Do not compare their scores directly with the notebook without checking features, model settings and periods.

The separate `compare-window-features`, `compare-window-features-temporal`, `tune-models` and `tune-threshold` commands have been retired. Their relevant findings remain documented in `reports/README.md`; tuning and threshold selection now belong to the notebook.

`requirements-lock.txt` records the previously captured environment. Install it with `python -m pip install -r requirements-lock.txt`. Each new notebook run records the packages actually used.

## Evaluation limitations

The selected model and the `0.41` threshold were chosen after inspecting and
reusing development periods. The notebook's temporal scores therefore are not
an independent final estimate and threshold gains are not an unbiased test.
The grouped/temporal reports are sensitivity analyses with different split
protocols and feature/model choices; their scores should not be compared as if
they came from one identical experiment.

The grouped evaluation shows a material customer-split effect: classification
ROC AUC for the selected HistGradientBoosting comparison falls from about
`0.797` in shuffled row folds to about `0.783` in customer-grouped folds. The
final selection is a different Logistic Regression, so those numbers are
context, not its final score. For spend, the selected full-feature HistGradient
Boosting comparison has grouped R² around `0.244`, while the simpler final
Extra Trees model's retained temporal development R² is about `0.467`; neither
value is an independent generalization estimate.

Spending labels are observed only for a subset of purchases and evaluation is
conditional on actual returners. Grouped regression folds are also sensitive to
customers with exceptionally high spend. Explainability outputs are descriptive
of these fitted pipelines and do not resolve these evaluation limitations.
The next evaluation deliverable should be a genuinely untouched temporal
holdout, including a frozen threshold and customer-aware reporting, before
claiming final generalization performance.








## Submission

The repository is named `Group_20_ETAI`. The handbook requires the submission archive to be named `Group20_ETAI_2627.zip`; the repository name does not change this requirement. The stated deadline is 22 December 2026 at 18:00 (the document does not specify a time zone). Include the final Kaggle CSV in the submission archive and verify that it matches the output of `predict_batch.py`.

## Handbook requirements

- Targets: `repeat_purchase_90d` and `spend_next_90d`, the amount spent in the following 90 days. `ID` identifies a modelling row and its Kaggle submission entry; `customer_id` is the join key for `clientes.csv`.
- Compare at least five classification algorithms and four regression algorithms. Justify preprocessing, feature engineering and selection, hyperparameter tuning and the assessment strategy. Random Forest in the initial configuration is a starting candidate.
- Keep classification and regression predictions coherent. Report regression RMSE, MAE and R² for customers who actually returned.
- Explain both models globally and for individual customers. The client interface must support new and returning customers.
- Features must be computable at purchase time. Predict each test row using only that row, the training data and `clientes.csv`, never other test rows. Never use the regression target as a classification feature.
- Prediction must load saved pipelines without retraining. Keep configurable choices in `config.yaml`.
- Lazy Predict and similar AutoML tools are prohibited. Group members must be able to explain and defend every step included in the notebooks and code.

Source: ETAI Project - 2627, sections II–VI; the PDF is available locally and ignored by Git.
