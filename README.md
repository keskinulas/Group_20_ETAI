# Group_20_ETAI — 90-Day Repeat Purchase & Spend Forecast

Project for **ETAI 2026/27** (*Everything & Then Some, Ltd.*). Given a single purchase occasion, the pipeline predicts:

1. Whether the customer will make another purchase within the next 90 days (`repeat_purchase_90d`).
2. How much the customer will spend in that window, conditional on returning (`spend_next_90d`, EUR).

**Team**

- Ulas Keskin — 20260612
- Antonio Favila Vieira — 20260490
- Michele De Zotti — 20260570

**Repository:** <https://github.com/keskinulas/Group_20_ETAI>

---

## 1. Setup

**Runtime:** Python 3.12.10 with the pinned core versions. The current Windows baseline passed 42 tests; the completed suite passes 44. The handoff reports a Mac run with 42 tests. Cross-environment classifier acceptance differs; see the release caveat below.

Run every command from the repository root. Place `train.csv`, `test.csv`, `clientes.csv` and `sample_submission.csv` in `data/raw/` (originals are never modified). Paths and scientific choices live in `config.yaml`.

**Windows (PowerShell)**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-lock.txt
```

**macOS / Linux**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
grep -vi '^pywinpty==' requirements-lock.txt > .venv/requirements-local.txt
python -m pip install -r .venv/requirements-local.txt
```

`requirements-lock.txt` pins the validated package versions; `requirements.txt` lists compatible ranges. The latest execution checks were run on Windows. pywinpty is Windows-only; the Mac command excludes it. A new Mac installation was not performed on this machine.

---

## 2. Train and predict

```bash
python main.py train
python main.py predict-batch
python main.py predict-one --input examples/predict_one_existing_customer.json
python main.py predict-one --input examples/predict_one_new_customer.json
python main.py explain --input examples/predict_one_existing_customer.json
```

Add `--config path/to/config.yaml` to use another configuration.

- `train` starts from the raw CSVs, regenerates cleaned/engineered data and saves both pipelines under `models/`.
- `predict-batch`, `predict-one` and `explain` load the saved pipelines and **never retrain**.
- Scientific config changes are checked against saved model metadata: retrain deliberately after changing a retained model.

### How the outputs relate

```text
probability       = P(customer buys again within 90 days)
conditional spend = predicted EUR spend, assuming the customer returns
expected spend    = probability × conditional spend
gated spend       = conditional spend if probability ≥ 0.45, otherwise null
```

Expected spend is computed even below the threshold. Summing overlapping 90-day forecasts for the same customer can double count revenue.

### `predict-one` input

The JSON must include `Total a Pagar`, may contain any known purchase/history/category fields, and **must not contain targets** (`repeat_purchase_90d`, `spend_next_90d`). Missing predictors are imputed by the saved pipeline; unmatched customer IDs still work.

**Existing customer** (`examples/predict_one_existing_customer.json`, shortened):

```json
{
  "ID": "example-existing-001",
  "customer_id": "519184",
  "Total a Pagar": 558.11,
  "Total Bruto": 620.12,
  "Total Liquido": 558.11,
  "purchase_date": "2025-01-15",
  "days_since_previous_purchase": 79,
  "customer_tenure_days": 900,
  "prior_purchase_count": 12,
  "prior_total_spend": 5400.0,
  "prior_mean_gap_days": 45.0,
  "purchase_count_90d": 2,
  "spend_90d": 920.0,
  "spend_365d": 3600.0
}
```

**New customer** (`examples/predict_one_new_customer.json`): same structure, but with no history. Counts and spend are `0` / `0.0`, and history statistics (`days_since_previous_purchase`, `prior_mean_purchase_value`, `prior_std_purchase_value`, `prior_min_purchase_value`, `prior_max_purchase_value`, `prior_mean_gap_days`, `prior_std_gap_days`) are `null`:

```json
{
  "ID": "example-new-001",
  "customer_id": "NEW-CUSTOMER-001",
  "Total a Pagar": 558.11,
  "purchase_date": "2025-01-15",
  "days_since_previous_purchase": null,
  "customer_tenure_days": 0,
  "prior_purchase_count": 0,
  "prior_total_spend": 0.0,
  "prior_mean_gap_days": null,
  "spend_365d": 0.0
}
```

**Field groups**

| Group | Fields |
|---|---|
| Identifiers | `ID`, `customer_id` (not used as model inputs) |
| Current purchase | `Total a Pagar`, `Total Bruto`, `Total Liquido`, `Total Imp_`, `Total Portes`, `Total Desc_ Global`, `Total Desc_ Linha`, `Custo`, `N_ Detalhes`, `invoice_count_current_purchase`, `purchase_date` |
| Customer history | `days_since_previous_purchase`, `customer_tenure_days`, `prior_purchase_count`, `prior_total_spend`, `prior_mean/std/min/max_purchase_value`, `prior_mean_gap_days`, `prior_std_gap_days` |
| Rolling windows | `purchase_count_{30,90,180,365}d`, `spend_{30,90,180,365}d` |
| Categorical (optional) | `payment_type`, `salesperson`, `commercial_zone`, `transport_method`, `warehouse`, `document_series` |

The response contains probability, decision, conditional spend and expected spend; for a negative decision gated `spend_next_90d` is `null`.

---

## 3. CLI reference (`main.py`)

All workflows are controlled by `config.yaml`.

| Command | Purpose |
|---|---|
| `clean` | Cleaning rules, customer deduplication/joining (when enabled); writes `reports/cleaning_audit.json`. |
| `feature` | Row-wise engineered features; writes `data/processed/train_with_features.csv` and `test_with_features.csv`. |
| `evaluate` | Expanding-window development evaluation (feature views, 5 classifiers, 4 regressors, tuning, threshold search); writes `reports/modeling_results.json`. |
| `train` | Fits and saves the retained classification and regression pipelines to `models/`. |
| `predict-batch` | Scores `test.csv`; writes submission, conditional spend and expected spend CSVs to `outputs/`. |
| `predict-one --input <file.json>` | Scores one purchase occasion from JSON. |
| `explain --input <file.json>` | Global/grouped permutation importance and local SHAP under `outputs/explanations/`. |
| `evaluate-customers` | 5-fold customer-grouped (GroupKFold) sensitivity check of the retained pair. |
| `compare-classifiers` | Reproduces the frozen comparison against the numeric-only Logistic Regression candidate. |
| `analyze-business` | Error analysis by segment: no-history, established, high-spend. |
| `assess-noise` | Paired temporal ablation of `random_noise`. |
| `validation-importance` | Permutation importance on later validation rows. |
| `compare-regressors` | Paired comparison of the two Extra Trees max_features settings. |
| `compare-scalers` | Fixed-model PowerTransformer versus StandardScaler comparison. |
| `tune-classifier` | Reproduce tuning of the historical engineered reference. |

`evaluate-temporal` and `evaluate-nested` are **no longer supported**.

### Generated outputs

- `outputs/kaggle_submission.csv` — `ID` and binary `repeat_purchase_90d` for all 986 test rows, in input order, aligned with `sample_submission.csv`.
- `outputs/spending_predictions.csv` — predicted returners only (734 rows at threshold 0.45 in the current reproduced baseline).
- `outputs/expected_spending.csv` — all 986 rows with probability, conditional spend and expected spend.
- `outputs/explanations/` — `global_permutation_importance.csv`, `grouped_permutation_importance.csv`, `local_explanations.json`.

---

## 4. Modeling and results

Three expanding chronological development periods (2021-07-31 to 2025-02-16) with a strict 90-day gap between training and validation (`gap_days: 90`). Preprocessing is fitted inside each training fold. Seed: `42`.

### Retained production models (`config.yaml` → `modeling.selected`)

**Classification:** Logistic Regression, 17 numeric inputs (All ratios), median imputation with missingness indicators, PowerTransformer, C=0.1 and threshold **0.45**. Fitted on 6,469 rows.
Development means: ROC AUC 0.8038, F1 0.7569.

**Regression:** Extra Trees, 9 pace/regularity inputs, median imputation with missingness indicators, 100 trees, min_samples_leaf=5 and **max_features=1.0**. Fitted on 3,425 actual returners with observed amounts.
Development means: RMSE EUR 2150.01, MAE EUR 1247.70, R2 0.4818.

### Development comparisons and acceptance caveat

The main workflow compares five classifier and four regressor families before tuning; full tables are in `reports/modeling_results.md`. The retained choices match the current search configuration, but searches do not overwrite YAML automatically.

The handoff adopted numeric Logistic Regression after a Mac comparison passed seven checks against a retuned 69-input reference at threshold 0.35. The Windows replay gives customer-grouped F1 loss **0.00522496**, slightly beyond the unchanged **0.005** margin. The unchanged friend code produces the same result on the same Windows inputs. The numeric configuration remains as requested, but **the Windows acceptance gate did not pass**. This exception needs review before submission; no threshold or acceptance margin was relaxed. The 0.35 value belongs to the reference, 0.45 to deployment and 0.50 to the general search default.

Extra Trees max_features=1.0 outperformed 0.75 on mean RMSE in both temporal and customer-grouped development checks. StandardScaler was rejected; PowerTransformer remains. See the classifier, regressor and scaler comparison reports. These dates have been reused for selection and are not an independent final test.

### Development workflow

```bash
python main.py clean
python main.py feature
python main.py evaluate
```

`evaluate` and the main notebook share `src/experiments.py`: (1) compare feature views with fixed Random Forest probes, (2) compare 5 classifiers and 4 regressors, (3) tune the leading family, (4) pick the threshold by mean fold F1, (5) evaluate the retained deployment pair. Regression metrics are in euros on actual returners; fold means are unweighted.

---

## 5. Data, cleaning and leakage prevention

**Raw files:** `train.csv` (6,534 rows), `test.csv` (986), `clientes.csv` (1,143), `sample_submission.csv` (986).

- **Training-only row removal:** exact duplicates and rows where `purchase_date`, `Total a Pagar`, `Total Bruto` and `Total Liquido` are all missing.
- **Range checks** (invalid → missing): `Custo` < 0.01, negative `days_since_previous_purchase`, `prior_mean_gap_days`, `prior_std_gap_days`, and `spend_365d` outside [0, 1e8). Target values are never fabricated.
- **Consistency rules:** `prior_mean_purchase_value` is repaired as `prior_total_spend / prior_purchase_count`; contradictory `prior_max_purchase_value` or `spend_365d` become missing.
- **Customer table:** IDs are validated against duplicate joins; geographic relationships (`cleaning.customer_location_relationships`) are reconstructed only for unambiguous matches. `use_customers` is currently `false`: it permits skipping an absent file (`true` requires it) but does **not** disable a file that exists.
- **No leakage:** features use only the current purchase, its supplied history and customer data. `ID`, `purchase_date`, `random_noise` and targets are excluded from model inputs, and no test row uses another test row.

---

### Verified cleaning decisions and missing outcomes

The executed data-audit notebook reconciles 6,534 raw rows with 6,469 cleaned rows: 65 lack the date and all three required totals. Raw IDs are unique and exact duplicates number zero, so these are not duplicate exclusions. The 486 nonpositive costs and 16 negative recency values become missing predictors; purchases remain.

Of 3,621 actual returners, 3,425 have observed spending and 196 (5.41%) do not. Unknown spending is never replaced with zero. Missing-amount rates are 14.93% for no-history and 4.85% for established returners, and 0.86%, 3.53%, 11.37% in the three development periods. The 2025 rate is 48.98% among only 49 returners. Selective observation can bias complete-case regression; these data do not establish its cause. Reproducible tables are in `reports/cleaning_decisions.json` and the notebook; discussion is in `reports/cleaning_decisions.md`.

The strict temporal rule is `purchase_date + 90 days < validation_start`, excluding label windows touching validation start. Customer-disjoint folds test other IDs without chronology. Fold means weight each period equally, despite sizes 646/644/1,298. They are not pooled OOF F1 (combined confusion counts) or RMSE (all squared errors).

Business recommendations: cautious onboarding/manual review for no-history purchases; prioritize account review for established customers; human review and budget buffers for historically high spenders. New-customer spending samples are small, segments overlap, intervention uplift is unmeasured and these are not calibrated intervals. See `reports/business_error_analysis.md`.

## 6. Explainability

- **Permutation importance** (global and semantic-group, e.g. `calendar`, `current_order`): 5 repeats on fitted training rows.
- **SHAP** (local): `LinearExplainer` in log-odds for Logistic Regression (apply the sigmoid to the reconstructed total); path-dependent `TreeExplainer` in conditional euros for Extra Trees.
- **Check:** the existing-customer example and both SHAP reconstructions are documented in `reports/model_interpretation.md`; historical categorical examples are not current numeric-model explanations.

Assumptions and limits: `reports/model_interpretation.md`.

---

## 7. Repository structure

```text
Group_20_ETAI/
├── main.py                 # CLI entry point
├── config.yaml             # Paths, seed (42), cleaning rules, feature views, models, thresholds
├── requirements.txt        # Compatible dependency ranges
├── requirements-lock.txt   # Exact validated versions
├── data/
│   ├── raw/                # Original CSVs
│   └── processed/          # Cleaned and engineered CSVs (generated)
├── examples/               # Sample JSON inputs for predict-one / explain
├── models/                 # classification.joblib, regression.joblib (generated)
├── outputs/                # Submission, spending, expected spend, explanations (generated)
├── notebooks/              # data_audit, baseline_models, baseline_categorical_ablation
├── reports/                # Current evaluation records + historical snapshots (see reports/README.md)
├── src/                    # data, preprocessing, features, modeling, evaluation, experiments, terminal, explanations, reporting
└── tests/                  # Unit and integration tests
```

`reports/README.md` is the authoritative list of current vs. historical evidence. Active reports: `modeling_results.json`, `customer_sensitivity.json`, `classifier_comparison.json`, `business_error_analysis.json`, `noise_assessment.json`, `model_interpretation.md`.

---

## 8. Verification and limitations

```bash
python -m unittest discover -s tests -v
```

Current verification: `reports/handoff_completion.md`. Earlier scope/refactoring audits are historical and predate the current model pair.

- All development periods were previously inspected: scores and the 0.45 threshold are **development estimates, not an untouched final holdout**.
- Customer-grouped folds answer a different question from time-ordered folds; regression shows higher variance there because of individual high-spend customers.
- Permutation importance and SHAP describe fitted behavior, not causation or unseen performance.

---

## 9. Troubleshooting

| Problem | Likely fix |
|---|---|
| `ModuleNotFoundError` | The virtual environment is not active, or dependencies are missing: activate `.venv` and reinstall from `requirements-lock.txt`. |
| `python` not found (exit code 9009 on Windows) | `python` is not on the PATH. Use the virtual environment interpreter: `& .\.venv\Scripts\python.exe main.py ...` or activate `.venv` first. |
| File-not-found on CSVs | Check the four raw files are in `data/raw/` and that you run from the repository root. |
| PowerShell blocks `Activate.ps1` | Run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned`, then activate again. |
| Predict/explain fails (no models) | Run `python main.py train` first. |
| Config/model metadata mismatch | You changed a retained model setting: run `python main.py train` again. |
| Predictions differ after editing config | Prediction uses saved models; retrain to apply changes. |

---

## 10. Submission

**Deliverable to create:** `Group20_ETAI_2627.zip`, containing the decision-making code, relevant notebooks, README, `config.yaml`, requirements, repository link and the final Kaggle CSV matching `outputs/kaggle_submission.csv`.

`models/` and `outputs/` are Git-ignored, so include required runtime artifacts deliberately.

**Create the archive** (PowerShell, from the repository root):

```powershell
Compress-Archive -Path main.py,config.yaml,requirements.txt,requirements-lock.txt,README.md,src,tests,notebooks,examples,reports,models,outputs\kaggle_submission.csv -DestinationPath Group20_ETAI_2627.zip -Force
```

Optional additions, depending on the course instructions:

- `data\raw` and `data\processed`, if the project must be fully reproducible from the archive.
- `outputs\spending_predictions.csv` and `outputs\expected_spending.csv`, if the spending forecasts are part of the deliverable.

**Verify the archive contents:**

```powershell
Expand-Archive Group20_ETAI_2627.zip -DestinationPath zip_check -Force
Get-ChildItem zip_check -Recurse | Select-Object -First 50 FullName

$originalHash = (Get-FileHash outputs\kaggle_submission.csv -Algorithm SHA256).Hash
$archivedHash = (Get-FileHash zip_check\outputs\kaggle_submission.csv -Algorithm SHA256).Hash
if ($originalHash -eq $archivedHash) {
    Write-Output "CSV identico"
} else {
    throw "CSV dello ZIP diverso dal CSV originale"
}

Remove-Item zip_check -Recurse -Force
```

The check should print `CSV identico`. Also confirm the submission has 986 rows and the same columns as `sample_submission.csv`.

A working local pipeline does not establish that an external Kaggle submission has been made.

**Deadline: 22 December 2026, 18:00.**
## Delivery validation

`reports/handoff_completion.md` records the baseline and final checks. `reports/submission_manifest.json` lists package contents, hashes, environment and the base commit plus local changes. The prepared archive is `outputs/delivery/Group20_ETAI_2627.zip`; outputs and models are included deliberately despite Git ignore rules. Internal handoff/audit records are excluded. Publication, repository access and the actual Kaggle upload must be confirmed by the group. Compare the uploaded CSV SHA-256 with the manifest; generating it does not submit it. The package is a review candidate while the Windows classifier acceptance exception remains unresolved.
