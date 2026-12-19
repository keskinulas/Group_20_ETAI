# Noise Assessment

Fixed probes, identical temporal folds; positive AUC or negative RMSE change favors noise.

## Results

| task | variant | period | metric | value |
| --- | --- | --- | --- | --- |
| Classification | Without noise | 2021-07-31 | ROC AUC | 0.8185 |
| Classification | Without noise | 2022-07-13 | ROC AUC | 0.7626 |
| Classification | Without noise | 2023-06-17 | ROC AUC | 0.7962 |
| Classification | With noise | 2021-07-31 | ROC AUC | 0.8146 |
| Classification | With noise | 2022-07-13 | ROC AUC | 0.7651 |
| Classification | With noise | 2023-06-17 | ROC AUC | 0.7984 |
| Regression | Without noise | 2021-07-31 | RMSE | 2544.9114 |
| Regression | Without noise | 2022-07-13 | RMSE | 1635.3148 |
| Regression | Without noise | 2023-06-17 | RMSE | 2367.2156 |
| Regression | With noise | 2021-07-31 | RMSE | 2528.1633 |
| Regression | With noise | 2022-07-13 | RMSE | 1656.6781 |
| Regression | With noise | 2023-06-17 | RMSE | 2387.4163 |

## Interpretation

- Compare changes in every period. A small average gain does not establish stable signal.
- This ablation assesses fixed Random Forest probes, not every possible model or an independent test.

Full precision, per-fold values and configuration are in `noise_assessment.json` and its metadata file.
