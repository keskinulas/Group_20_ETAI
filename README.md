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

## Main modeling workflow

1. Run `python main.py clean --config config.yaml`.
2. Open `notebooks/baseline_models.ipynb` and run it from top to bottom.
3. Inspect the feature/model comparisons and the final parameter/threshold search.

The notebook reuses its original six baseline features, ten core ratios, three chronological development periods and five/four candidate algorithms. `modeling` in `config.yaml` controls the feature list, time gap, periods, seed-dependent model settings, parameter grids and thresholds. Numeric preprocessing is fitted only on each training period. Regression uses observed spending among actual returning customers.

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

## Remaining delivery requirements

- Final training from raw input to two saved pipelines, including shared feature generation.
- Batch predictions for every test row and a client interface for a new/returning customer, loading models without retraining.
- Coherent classification and conditional spending outputs.
- Global and individual explanations for both final models.
- A justified final assessment with the reuse of development data made explicit.

The model comparison, feature selection, tuning and threshold search remain in the notebook; they have not been removed to shorten the project. Optional spend intervals and additional outlier models can wait until the required solution works.

## Planned commands

Once the code is implemented and the configuration is complete:

```bash
python -m src.train --config config.yaml
python -m src.predict_batch --config config.yaml
python -m src.predict_one --config config.yaml --input purchase.json
```

`purchase.json` will contain a JSON object describing one purchase. Required fields will be documented once the data schema is verified. Single-purchase prediction will return the repeat-purchase probability, the classification decision using the configured threshold and the spending estimate.

Batch prediction will produce a Kaggle CSV with `ID,repeat_purchase_90d` for every test row and a separate spending CSV with `ID,repeat_purchase_90d,spend_next_90d` for customers predicted to return. The Kaggle output will follow the structure of `sample_submission.csv`.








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
