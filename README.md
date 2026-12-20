# Group_20_ETAI â€” 90-day repeat purchase and spending

Project for ETAI 2026/27, Everything & Then Some, Ltd.

Team: Ulas Keskin (20260612), Antonio Favila Vieira (20260490), Michele De Zotti (20260570).

The pipeline predicts whether a customer will purchase again within 90 days and estimates spending conditional on returning. The final configuration uses Logistic Regression with engineered numerical and categorical inputs, PowerTransformer, C=0.1 and threshold 0.35; spending uses Extra Trees with the Pace and regularity features.

## Setup

Run commands from the repository root with Python 3.12.

Windows:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-lock.txt
```

macOS/Linux:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
grep -vi '^pywinpty==' requirements-lock.txt > .venv/requirements-local.txt
python -m pip install -r .venv/requirements-local.txt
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
