# Controlled model tuning

## Protocol

The search used the first 4 expanding temporal folds for model and parameter selection. The final fold was held out from that search and scored once after selection. Each fold uses a 90-day time gap; preprocessing is fitted only on its training rows. Regression uses observed targets only and predicts directly in euros. Classification candidates are ranked by average precision; regression candidates are ranked by RMSE. The configured classification threshold (0.50) is reported for the selected classifier but was not tuned here.

## Candidate scores on selection folds

Mean ± population standard deviation of the selection metric over the first 4 folds.

| Task | Model | Parameters | Average Precision or RMSE (€) |
|---|---|---|---:|
| classification | LogisticRegression | `{'C': 0.1}` | 0.8455 ± 0.0359 |
| classification | LogisticRegression | `{'C': 1.0}` | 0.8401 ± 0.0376 |
| classification | LogisticRegression | `{'C': 10.0}` | 0.8349 ± 0.0376 |
| classification | HistGradientBoostingClassifier | `{'learning_rate': 0.05, 'max_iter': 100, 'max_leaf_nodes': 31, 'min_samples_leaf': 20}` | 0.8341 ± 0.0401 |
| classification | HistGradientBoostingClassifier | `{'learning_rate': 0.05, 'max_iter': 200, 'max_leaf_nodes': 31, 'min_samples_leaf': 20}` | 0.8284 ± 0.0417 |
| classification | HistGradientBoostingClassifier | `{'learning_rate': 0.1, 'max_iter': 100, 'max_leaf_nodes': 31, 'min_samples_leaf': 20}` | 0.8231 ± 0.0497 |
| classification | HistGradientBoostingClassifier | `{'learning_rate': 0.1, 'max_iter': 200, 'max_leaf_nodes': 31, 'min_samples_leaf': 20}` | 0.8201 ± 0.0499 |
| regression | Ridge | `{'alpha': 0.1}` | 2258.0640 ± 480.7194 |
| regression | Ridge | `{'alpha': 1.0}` | 2244.5709 ± 484.0299 |
| regression | Ridge | `{'alpha': 10.0}` | 2213.7974 ± 503.6805 |
| regression | HistGradientBoostingRegressor | `{'learning_rate': 0.05, 'max_iter': 100, 'max_leaf_nodes': 31, 'min_samples_leaf': 20}` | 2213.2904 ± 345.8558 |
| regression | HistGradientBoostingRegressor | `{'learning_rate': 0.05, 'max_iter': 200, 'max_leaf_nodes': 31, 'min_samples_leaf': 20}` | 2240.0594 ± 353.0884 |
| regression | HistGradientBoostingRegressor | `{'learning_rate': 0.1, 'max_iter': 100, 'max_leaf_nodes': 31, 'min_samples_leaf': 20}` | 2232.5961 ± 339.6214 |
| regression | HistGradientBoostingRegressor | `{'learning_rate': 0.1, 'max_iter': 200, 'max_leaf_nodes': 31, 'min_samples_leaf': 20}` | 2245.3019 ± 332.8787 |
| regression | RandomForestRegressor | `{'max_features': 0.75, 'min_samples_leaf': 2, 'n_estimators': 100}` | 2194.4573 ± 408.1676 |
| regression | RandomForestRegressor | `{'max_features': 0.75, 'min_samples_leaf': 2, 'n_estimators': 200}` | 2174.4981 ± 422.2090 |
| regression | RandomForestRegressor | `{'max_features': 0.75, 'min_samples_leaf': 5, 'n_estimators': 100}` | 2187.8390 ± 405.7606 |
| regression | RandomForestRegressor | `{'max_features': 0.75, 'min_samples_leaf': 5, 'n_estimators': 200}` | 2173.9059 ± 414.8371 |
| regression | RandomForestRegressor | `{'max_features': 1.0, 'min_samples_leaf': 2, 'n_estimators': 100}` | 2199.7948 ± 404.5811 |
| regression | RandomForestRegressor | `{'max_features': 1.0, 'min_samples_leaf': 2, 'n_estimators': 200}` | 2187.4491 ± 399.4731 |
| regression | RandomForestRegressor | `{'max_features': 1.0, 'min_samples_leaf': 5, 'n_estimators': 100}` | 2190.3150 ± 403.3487 |
| regression | RandomForestRegressor | `{'max_features': 1.0, 'min_samples_leaf': 5, 'n_estimators': 200}` | 2188.0355 ± 396.8310 |

## Reserved final temporal fold

The last chronological fold was not used to select the model or parameters. It compares default and selected settings for the winning model family.

| Task | Run | Model | Parameters | Final fold metrics |
|---|---|---|---|---|
| classification | Default | LogisticRegression | `{'C': 1.0}` | average_precision=0.8438, roc_auc=0.7705, f1_at_configured_threshold=0.7438 |
| classification | Tuned selection | LogisticRegression | `{'C': 0.1}` | average_precision=0.8518, roc_auc=0.7830, f1_at_configured_threshold=0.7547 |
| regression | Default | RandomForestRegressor | `{'n_estimators': 300, 'min_samples_leaf': 2}` | mae=1091.6307, rmse=1731.4993, r2=0.5877 |
| regression | Tuned selection | RandomForestRegressor | `{'max_features': 0.75, 'min_samples_leaf': 5, 'n_estimators': 200}` | mae=1070.6924, rmse=1691.1988, r2=0.6066 |

This is one reserved temporal block, not a separate external test set. Repeatedly changing the search after inspecting this block would turn it into development data.
