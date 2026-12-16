# Group_20_ETAI

ETAI group project — Group 20, academic year 2026/27.

Predict whether a customer will make another purchase within 90 days of the current transaction and how much they will spend during that period.

## Project status

The main modeling workflow is `notebooks/baseline_models.ipynb`. It compares five classifiers and four regressors, selects feature views, tunes the best family per task, and searches a classification threshold. Shared feature and candidate builders are in `src/modeling.py`; experiment settings are in `config.yaml`.

The CLI supports cleaning, feature generation, model training, batch and
single-purchase predictions, expected spending, SHAP explanations and
temporal evaluation. See the evaluation limitations before interpreting
development scores.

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
spending regression uses only actual returners with observed
`spend_next_90d`.

`predict-batch` uses the saved pipelines without fitting them again. It refreshes
the clean/feature CSVs from the raw inputs, writes a Kaggle CSV with one binary
`repeat_purchase_90d` decision for every test row, and writes a separate
`ID,repeat_purchase_90d,spend_next_90d` CSV for predicted returners only. The
decision threshold is loaded from the saved model artifact (currently `0.41`).
The Kaggle column order is checked against `sample_submission.csv`.

The additional `outputs/expected_spending.csv` preserves every test ID in
input order. Both batch and single predictions include
`expected_spend_next_90d`, the return probability multiplied by estimated
spending conditional on return. This estimate assumes zero spending without
a return and is calculated even below the classification threshold.
Rows represent purchase dates. Summing overlapping 90-day forecasts for the
same customer can double count revenue.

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

The `explain` command writes three files under `outputs/explanations/`.

- `global_permutation_importance.csv` measures individual columns.
- `grouped_permutation_importance.csv` shuffles related columns together
  using the same row permutation within a group. Both CSVs summarize five
  repeats on fitted training rows. Larger drops in ROC AUC or increases in
  spending MAE indicate greater model reliance. Groups preserve internal
  relationships but can break dependencies across groups.
- `local_explanations.json` contains SHAP values for the requested purchase.
  Add all contributions to the base value to recover `explained_output`.
  Logistic regression uses LinearExplainer with a correlation-aware Impute
  masker and 1,000 sampled permutations. Each categorical variable enters
  as its fitted one-hot logit contribution. Apply the sigmoid to the total
  log-odds to recover the probability. Extra Trees uses path-dependent
  TreeExplainer in euros conditional on returning. Missingness indicators
  can appear separately. Neither explanation attributes the combined
  expected spending estimate.

These diagnostics describe fitted model behavior. They cannot establish
causation or measure performance on unseen rows.

The notebook reuses its original six baseline features, ten core ratios, three
chronological development periods and five/four candidate algorithms.
`modeling` in `config.yaml` controls these experiment settings. Numeric
preprocessing is fitted only on each training period.

The development search and retained model configuration are written to `reports/modeling_results.json`, with the exact YAML and key package versions in `reports/modeling_results.metadata.json`. Selection scores are development results: these periods have already been inspected and reused to choose features/models. They are not an independent final performance estimate. The classification comparison/tuning uses ROC AUC, regression uses RMSE, and the decision threshold uses mean fold F1 with precision/recall reported. Optional geography is an ablation, not automatically part of the numeric model selection.

`src/modeling.py` is the single definition of the notebook's feature views and candidate pipelines, so future training/prediction can import the same builders. The retained pair has one definition under `modeling.selected` in the YAML. `build_selected_model` reuses the existing feature/preprocessing functions to construct it: the classifier (70 predictors including three historical geographic features, median numeric imputation, PowerTransformer, categorical imputation/one-hot encoding, Logistic Regression C=0.1, threshold 0.41) and the simplified regressor (Extra Trees, pace/regularity features, 100 trees, min_samples_leaf=5, max_features=0.75). The historical comparison in `reports/comparison_before_after.md` used max_features=1.0. The current setting was selected in three of four development folds in a subsequent Extra Trees experiment. Training uses uncapped observed spending. The notebook's final cell evaluates this pair with the existing temporal evaluator and records it separately from the exploratory search. Rerunning the search does not overwrite the retained choice.

## Geographic feature experiment

Run `python -m src.geography_comparison` after cleaning with `clientes.csv`
available. The retained classifier one-hot encodes the four geographic
fields and adds the combined features when `modeling.selected.Classification.geography`
is enabled. Each fitted classifier stores the training history required for
lookup. Treat the saved model as sensitive training data. A missing purchase
date leaves the three extra features missing for training-time imputation. The retained spending model uses no geographic predictors.

The experiment compares fixed models across the four development blocks,
excluding the final replay. It uses expanding histories ending at least
90 days before each row, restricted to the training block. Region and
municipality target means use 20 pseudo-observations at the historical
global mean. Unseen areas use that mean. Rows without any eligible history
use the fitted pipeline's missing-value handling. Relative spend divides
90-day spending by the smoothed commercial-region average.

In [the fold results](reports/geography_comparison.csv), `encoded` adds
both target means, `relative` adds relative spend and `combined` adds all
three. For classification, `no_geo` removes the four geographic fields and
`replace` substitutes only the two target means. At the fixed 0.41 threshold,
the combined variant raised mean F1 from 0.7419 to 0.7485. It increased
conditional spending RMSE from €1,967 to €2,097. These are exploratory
results. The combined features are enabled for classification only.

Run `python -m src.final_evaluation` for the fixed-model comparison.
See [final performance](reports/final_performance.md) for the historical
replay and delivery checks.

## Nested temporal evaluation

Run `python main.py evaluate-nested --config config.yaml` after cleaning.
The command reads the cleaned training CSV only. It writes fold dates,
selected configurations, row counts, thresholds and scores to
`reports/nested_temporal.json` and records runtime versions alongside it.
It leaves the saved models and production threshold unchanged.

The last 20% of rows by purchase date and ID (including all ties on the
boundary date) form a separate historical replay. Development ends at least
90 days before that period. Four expanding outer folds cover the last half
of development. Three expanding inner folds cover the last half of each
outer training period. Both levels enforce the same 90-day gap.

Each inner search screens the configured model families across Baseline,
All ratios and Pace and regularity, plus the configured All engineered
logistic pipeline. It tunes the winning combination on the same inner folds.
Classification maximizes mean ROC AUC, then selects the threshold by mean
inner F1 (ties favor proximity to 0.50). Regression minimizes mean RMSE in
euros on actual returners with observed spending. Preprocessing is fitted
inside each training split. Each winner is refitted on its eligible training
history before scoring the next block.

The final replay repeats the inner search on the full eligible development
history. Its scores are separate from the unweighted outer means. Earlier
experiments already examined these dates, so this measures the selection
procedure retrospectively. An independent test requires fresh labeled dates
with the protocol frozen before inspecting outcomes.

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
