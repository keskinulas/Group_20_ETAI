# Everything & Then Some

**Will they return, and how much will they spend?**
ETAI Group Project 2026/27, Group 20: Ulas Keskin (20260612), Antonio Favila Vieira (20260490), Michele De Zotti (20260570)

Repository: https://github.com/keskinulas/Group_20_ETAI

## Contents

1. [Overview](#1-overview)
2. [Setup](#2-setup)
3. [Usage](#3-usage)
4. [Data](#4-data)
5. [Data cleaning](#5-data-cleaning)
6. [Feature engineering](#6-feature-engineering)
7. [Preprocessing](#7-preprocessing)
8. [Validation](#8-validation)
9. [Classification](#9-classification)
10. [Regression](#10-regression)
11. [Explainability](#11-explainability)
12. [Repository structure](#12-repository-structure)

## 1. Overview

Everything & Then Some is a wholesale company whose customers buy in very different ways. After each purchase, we give the commercial team two answers:

1. Will this customer buy again within 90 days? A probability and a yes/no decision.
2. If they do, how much will they spend in those 90 days?

We also report **expected spend**, which is the return probability multiplied by the spend if returning.

| Task | Model | Features | Settings |
|---|---|---|---|
| Repeat purchase | Logistic Regression | All engineered (69 inputs) | `C=0.1`, threshold 0.41 |
| Future spend | Extra Trees | Pace and regularity (9 inputs) | fitted on returning customers only |

## 2. Setup

```bash
git clone https://github.com/keskinulas/Group_20_ETAI.git
cd Group_20_ETAI
```

### Windows (PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-lock.txt
```

### macOS / Linux

`pywinpty` is Windows-only, so we filter it out.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
```

## 3. Usage

### Run the pipeline

```bash
# Clean the raw data, build features, train and save both models
python main.py train

# Predict every row in test.csv
python main.py predict-batch

# Predict a single purchase (returning or new customer)
python main.py predict-one --input examples/predict_one_existing_customer.json
python main.py predict-one --input examples/predict_one_new_customer.json

# Explain both models for one purchase
python main.py explain --input examples/predict_one_existing_customer.json
```

Run `train` first: the other commands load the saved models and never retrain. If you change the model or enrichment settings, train again. Add `--config path/to/config.yaml` to any command to use another configuration.

### Reproduce model selection

```bash
python main.py clean
python -m jupyter nbconvert --to notebook --execute notebooks/model_selection.ipynb --inplace --ExecutePreprocessor.timeout=1200
```

### Outputs

| File | Contents |
|---|---|
| `models/classification.joblib`, `models/regression.joblib` | Saved pipelines |
| `outputs/kaggle_submission.csv` | `ID`, `repeat_purchase_90d` for every test row |
| `outputs/spending_predictions.csv` | Conditional spend for predicted returners |
| `outputs/expected_spending.csv` | Probability, conditional spend and expected spend for every test row |
| `outputs/explanations/` | Permutation importance (CSV) and local SHAP values (JSON) |

## 4. Data

Raw files live in `data/raw/` and are never overwritten. Each row is one purchase occasion.

| File | Contents |
|---|---|
| `train.csv` | 6,534 purchases with both targets |
| `test.csv` | 986 later purchases without targets |
| `clientes.csv` | Customer data, joined on `customer_id` |
| `sample_submission.csv` | Kaggle submission format |

Targets:

- `repeat_purchase_90d`: 1 if the customer buys again within 90 days, otherwise 0
- `spend_next_90d`: total spend in that period, defined only for returning customers

<<<<<<< HEAD
## 5. Data cleaning

`python main.py clean` writes the results to `data/processed/` and leaves the raw files untouched. Most rules are set in `config.yaml`.

### Purchase data

- **Placeholders and types:** placeholder tokens in numeric columns become missing, and text that is not a valid number is also set to missing
- **Invalid values:** values outside the allowed range are set to missing, clipped or flagged, depending on the rule
- **Historical average:** negative `prior_mean_purchase_value` entries are treated as sign errors, and values of 1e8 or more as missing
- **Consistency between columns:** inconsistent values are set to missing or recomputed from a ratio of related columns
- **Categories:** whitespace is trimmed, spelling variants are mapped to one label and placeholders become missing
- **Redundant columns:** columns listed in `config.yaml` are dropped
- **Rows:** exact duplicate training rows are removed, as are training rows missing all required purchase/date fields

This takes the training data from 6,534 to 6,469 labeled rows. Of these, 3,425 are returners with observed spend. Missing spend is never treated as zero.

### Customer data

- Exact duplicate records are removed, and conflicting records for the same `customer_id` are handled by the configured policy (stop with an error, or keep the first)
- Missing geographic values are reconstructed only when related fields point to a single answer
- Remaining gaps get a "missing" category, and geographic labels are reduced to their codes
- Customer data is left-joined on `customer_id`

## 6. Feature engineering

All features are computed row by row from information available at the time of purchase, so training and test data are treated the same way and no row learns from another.

IDs, raw dates, targets and `random_noise` are excluded from model inputs.

### Feature views

| View | Inputs | Used for |
|---|---:|---|
| Baseline | 6 | Both tasks, as reference |
| All engineered | 69 | Deployed classifier |
| All ratios | 17 | Benchmark comparison only; not deployed |
| Pace and regularity | 9 | Deployed regressor |

**Baseline:** amount payable, days since previous purchase, prior purchase count, prior mean purchase value, and purchase count and spend over 90 days.

### All engineered

The available predictors plus these engineered groups:

| Group | What it captures |
|---|---|
| Recent activity | 90-day share of the last year, last-year share of lifetime, average ticket over 90 and 365 days |
| Window differences | Spend and purchase counts between 30, 90, 180 and 365 days |
| Pace and recency | Time since last purchase relative to the usual gap, gap variability, purchases and spend per tenure day |
| Current order vs history | Current value compared with the historical mean and maximum, historical range and dispersion |
| Order composition | Discounts, taxes and shipping, margin, value per line, lines per invoice |
| Calendar | Month and day of week, encoded as sine and cosine |

### All ratios (benchmark only)

The baseline plus 11 features: frequency trend, spending trend, order value and basket, discounts and fees, and pace and regularity. This 17-input view is used only for model comparisons, not in the deployed models. The deployed classifier uses `All engineered` (69 inputs), and the deployed regressor uses `Pace and regularity` (9 inputs).

### Pace and regularity

The baseline plus three features:

- `relative_gap_variability`: `prior_std_gap_days / max(prior_mean_gap_days, 1)`
- `prior_spend_per_tenure_day`: `prior_total_spend / max(customer_tenure_days, 1)`
- `has_gap_history`: 1 if `prior_mean_gap_days` is available, otherwise 0

Ratio denominators are floored at 1 to avoid division by zero.## 6. Feature engineering

`python main.py feature` applies the same row-wise function to the cleaned training and test data, so both get identical features.

- IDs, raw dates, targets and `random_noise` are excluded from model inputs
- Calendar features are derived from the purchase date

We compare these feature views:

| View | Inputs | Used for |
|---|---:|---|
| Baseline | 6 | Both tasks, as reference |
| All engineered | 69 | Classification |
| All ratios | 17 | Benchmark only; not deployed |
| Pace and regularity | 9 | Regression |

**Baseline:** amount payable, days since previous purchase, prior purchase count, prior mean purchase value, and purchase count and spend over 90 days.

**Pace and regularity** adds three features to the baseline:

- `relative_gap_variability`: `prior_std_gap_days / max(prior_mean_gap_days, 1)`
- `prior_spend_per_tenure_day`: `prior_total_spend / max(customer_tenure_days, 1)`
- `has_gap_history`: 1 if `prior_mean_gap_days` is available, otherwise 0

## 7. Preprocessing

Preprocessing is part of each model pipeline, so it is fitted on training data only.

### Deployed classifier (Logistic Regression)

| Variable type | Steps |
|---|---|
| Numeric | Median imputation, then Yeo-Johnson `PowerTransformer` (standardized) |
| Categorical | Most-frequent imputation, then one-hot encoding |

Categories seen fewer than 5 times are grouped together, and categories unseen during training are ignored at prediction time.

### Deployed regressor (Extra Trees)

| Step | Detail |
|---|---|
| Imputation | Median, with an added indicator column for features that had missing values in training |
| Scaling | None, as tree splits do not need it |

## 8. Validation

We split by time into three consecutive validation windows with an expanding training set. A training row is only used if its 90-day target window ends before validation starts.

| Validation window (end exclusive) | Train rows | Validation rows | Regression train | Regression validation |
|---|---:|---:|---:|---:|
| 2021-07-31 to 2022-07-13 | 3,709 | 646 | 1,986 | 344 |
| 2022-07-13 to 2023-06-17 | 4,424 | 644 | 2,361 | 301 |
| 2023-06-17 to 2025-02-16 | 5,024 | 1,298 | 2,656 | 694 |

Scores are the unweighted mean of the three windows.

The final models are refitted on all eligible training rows. Test purchases start 98 days after the last training purchase, and each test row is predicted without using any other test row.

## 9. Classification

Threshold-dependent metrics use 0.41.

| Model | Features | ROC AUC | Avg. precision | Accuracy | F1 | Precision | Recall |
|---|---|---:|---:|---:|---:|---:|---:|
| Random Forest | Baseline | 0.7763 | 0.8195 | 0.6557 | 0.7346 | 0.6277 | 0.8874 |
| Random Forest | All | 0.8009 | 0.8402 | 0.6892 | 0.7488 | 0.6611 | 0.8649 |
| Logistic Regression | Baseline | 0.7807 | 0.8247 | 0.6459 | 0.7340 | 0.6163 | 0.9092 |
| **Logistic Regression** | **All** | **0.8016** | **0.8435** | **0.7083** | **0.7464** | **0.6982** | **0.8029** |
| Extra Trees | Baseline | 0.7829 | 0.8282 | 0.6294 | 0.7298 | 0.6014 | 0.9314 |
| Extra Trees | All | 0.8068 | 0.8452 | 0.6946 | 0.7526 | 0.6657 | 0.8672 |
| Gradient Boosting | Baseline | 0.7730 | 0.8159 | 0.6614 | 0.7375 | 0.6326 | 0.8854 |
| Gradient Boosting | All | 0.7826 | 0.8274 | 0.6897 | 0.7349 | 0.6741 | 0.8090 |
| Hist. Gradient Boosting | Baseline | 0.7679 | 0.8096 | 0.6753 | 0.7423 | 0.6477 | 0.8703 |
| Hist. Gradient Boosting | All | 0.7810 | 0.8262 | 0.6944 | 0.7357 | 0.6834 | 0.7975 |

The deployed Logistic Regression has the highest accuracy and precision. Extra Trees scores higher on ROC AUC, average precision, F1 and recall. Compared with its own baseline, Logistic Regression gains precision and accuracy but gives up recall (0.9092 to 0.8029).

## 10. Regression

| Model | Features | RMSE (EUR) | MAE (EUR) | R² |
|---|---|---:|---:|---:|
| Random Forest | Baseline | 2,377.80 | 1,460.71 | 0.3606 |
| Random Forest | All ratios | 2,232.83 | 1,286.81 | 0.4393 |
| Random Forest | Pace and regularity | 2,182.48 | 1,264.34 | 0.4651 |
| Extra Trees | Baseline | 2,262.60 | 1,375.45 | 0.4251 |
| Extra Trees | All ratios | 2,208.86 | 1,282.55 | 0.4511 |
| **Extra Trees** | **Pace and regularity** | **2,150.01** | **1,247.70** | **0.4818** |
| Gradient Boosting | Baseline | 2,407.52 | 1,466.56 | 0.3447 |
| Gradient Boosting | All ratios | 2,220.56 | 1,279.62 | 0.4463 |
| Gradient Boosting | Pace and regularity | 2,231.81 | 1,301.36 | 0.4414 |
| Hist. Gradient Boosting | Baseline | 2,494.79 | 1,527.46 | 0.2969 |
| Hist. Gradient Boosting | All ratios | 2,255.93 | 1,320.07 | 0.4290 |
| Hist. Gradient Boosting | Pace and regularity | 2,288.55 | 1,332.78 | 0.4103 |

Extra Trees with Pace and regularity has the lowest error and the highest R², so it is the deployed regressor.

## 11. Explainability

`python main.py explain` produces global permutation importance and local SHAP explanations.

- SHAP explains the classifier's log-odds and the conditional spend separately
- It does not explain expected spend directly and does not show causal effects
- Permutation importance is computed on training rows, so it describes the fitted model, not its performance on new data

## 12. Repository structure

```text
config.yaml             paths, cleaning, features, models, seed, threshold
main.py                 command-line entry point
requirements.txt        dependency ranges
requirements-lock.txt   pinned versions
data/                   raw and processed data
examples/               single-purchase JSON inputs
models/                 saved pipelines
notebooks/              data audit, model selection, categorical ablation
outputs/                predictions and explanations
src/                    pipeline code
```
=======
For Extra Trees, the final nine-input view reduces baseline RMSE by about 4.98% and improves RMSE in all three periods. It contains the six baseline variables, two engineered ratios (gap variability and historical spending per tenure day), and one history-availability indicator. This supports that feature set, without isolating each ratio's contribution or establishing independent test performance. The deployed models remain Logistic Regression and Extra Trees.

## Dependencies

`requirements.txt` lists the 10 direct dependencies needed by the pipeline and notebook commands, pinned to the validated versions. `requirements-lock.txt` keeps their 59 required packages from the tested Windows/Python 3.12 environment, including indirect dependencies. Both retain the existing numerical-library versions; the lock no longer includes unrelated packages from the larger development environment. pip resolves any additional platform-specific dependencies on macOS/Linux automatically.

JupyterLab, matplotlib, seaborn and reportlab are not required by the current code. Notebook execution through `python -m jupyter nbconvert` remains supported; a JupyterLab browser interface is optional and is not included in the required environment. The lock is a tested Windows snapshot, not proof of a clean installation on every platform.
>>>>>>> 575ac7a5053840306d7d1b713c41afcd00e940c3
