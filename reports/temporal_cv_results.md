# Validazione temporale ETAI 2026/27

## Protocollo

- Righe: 6,469; date: 2015-07-11 – 2025-02-15.
- Dataset ordinato per `purchase_date` crescente e `ID` crescente a parità di data.
- Validazione: ultimo 50% delle righe, diviso in 5 blocchi cronologici; ogni training fold usa solo righe precedenti al proprio blocco e con data ≤ inizio validation − 90 giorni.
- Le pipeline vengono create e rifittate per ogni fold. Imputazione mediana numerica, imputazione categorica `most_frequent`, `OneHotEncoder(handle_unknown="ignore", min_frequency=5)` e scaler sono nel `ColumnTransformer` della pipeline.
- Classificazione: `LogisticRegression` + `PowerTransformer`; `HistGradientBoostingClassifier` + `StandardScaler`. Soglia esplicita: 0.50.
- Regressione: `Ridge` + `QuantileTransformer`, `HistGradientBoostingRegressor` e `RandomForestRegressor` + `StandardScaler`; squared error per entrambi i modelli ad albero. RandomForestRegressor incluso; LightGBM non installato nell'ambiente.
- Per ogni fold di regressione si selezionano solo righe con `spend_next_90d` osservato in train e validation. I NaN non sono convertiti in zero. La trasformazione `log1p` è limitata al target di training; la valutazione avviene in euro dopo `expm1` e clipping a zero.
- Deviazioni standard riportate come popolazione (`ddof=0`).

## Classificazione: `repeat_purchase_90d`

Risultati fold per fold.

| Fold | Modello | Righe train | Righe validation | ROC AUC | Average Precision | Precision | Recall | F1 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | LogisticRegression |  3109 | 647 | 0.7580 | 0.8426 | 0.7771 | 0.6598 | 0.7137 |
| 2 | LogisticRegression |  3709 | 647 | 0.8246 | 0.8689 | 0.7926 | 0.7356 | 0.7630 |
| 3 | LogisticRegression |  4424 | 647 | 0.7608 | 0.7758 | 0.7122 | 0.6326 | 0.6701 |
| 4 | LogisticRegression |  5024 | 647 | 0.7946 | 0.8731 | 0.7911 | 0.7136 | 0.7503 |
| 5 | LogisticRegression |  5632 | 647 | 0.7705 | 0.8433 | 0.7520 | 0.7363 | 0.7441 |
| 1 | HistGradientBoostingClassifier |  3109 | 647 | 0.7583 | 0.8475 | 0.7853 | 0.6547 | 0.7141 |
| 2 | HistGradientBoostingClassifier |  3709 | 647 | 0.7827 | 0.8350 | 0.7107 | 0.7414 | 0.7257 |
| 3 | HistGradientBoostingClassifier |  4424 | 647 | 0.7459 | 0.7636 | 0.6764 | 0.5942 | 0.6327 |
| 4 | HistGradientBoostingClassifier |  5024 | 647 | 0.7931 | 0.8650 | 0.7957 | 0.7437 | 0.7688 |
| 5 | HistGradientBoostingClassifier |  5632 | 647 | 0.7985 | 0.8624 | 0.7863 | 0.7493 | 0.7674 |

Media ± deviazione standard sui 5 fold.

| Modello | ROC AUC | Average Precision | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| LogisticRegression | 0.7817 ± 0.0250 | 0.8407 ± 0.0348 | 0.7650 ± 0.0301 | 0.6956 ± 0.0420 | 0.7282 ± 0.0333 |
| HistGradientBoostingClassifier | 0.7757 ± 0.0203 | 0.8347 ± 0.0372 | 0.7509 ± 0.0482 | 0.6967 ± 0.0620 | 0.7217 ± 0.0496 |

## Regressione: `spend_next_90d`

Risultati fold per fold. `Righe train` e `Righe validation` contano solo target osservati.

| Fold | Modello | Trasformazione target | Righe train | Righe validation | MAE (€) | RMSE (€) | R² |
|---:|---|---|---:|---:|---:|---:|---:|
| 1 | Ridge |  log1p + expm1 | 1637 | 380 | 1210.05 | 1936.36 | 0.2682 |
| 2 | Ridge |  log1p + expm1 | 1986 | 345 | 1494.11 | 2731.59 | 0.2438 |
| 3 | Ridge |  log1p + expm1 | 2361 | 302 | 1213.09 | 2049.69 | 0.3323 |
| 4 | Ridge |  log1p + expm1 | 2656 | 380 | 1564.80 | 3032.37 | 0.3166 |
| 5 | Ridge |  log1p + expm1 | 2995 | 312 | 1124.69 | 1996.84 | 0.4516 |
| 1 | Ridge |  direct euro | 1637 | 380 | 1275.89 | 1751.95 | 0.4009 |
| 2 | Ridge |  direct euro | 1986 | 345 | 1459.40 | 2251.90 | 0.4861 |
| 3 | Ridge |  direct euro | 2361 | 302 | 1333.75 | 1979.03 | 0.3775 |
| 4 | Ridge |  direct euro | 2656 | 380 | 1560.82 | 3028.22 | 0.3185 |
| 5 | Ridge |  direct euro | 2995 | 312 | 1099.79 | 1559.95 | 0.6653 |
| 1 | HistGradientBoostingRegressor |  log1p + expm1 | 1637 | 380 | 1293.93 | 2092.96 | 0.1450 |
| 2 | HistGradientBoostingRegressor |  log1p + expm1 | 1986 | 345 | 1395.26 | 2614.02 | 0.3075 |
| 3 | HistGradientBoostingRegressor |  log1p + expm1 | 2361 | 302 | 1253.91 | 2118.23 | 0.2869 |
| 4 | HistGradientBoostingRegressor |  log1p + expm1 | 2656 | 380 | 1478.35 | 3173.37 | 0.2516 |
| 5 | HistGradientBoostingRegressor |  log1p + expm1 | 2995 | 312 | 1088.72 | 1829.74 | 0.5395 |
| 1 | HistGradientBoostingRegressor |  direct euro | 1637 | 380 | 1117.07 | 1680.21 | 0.4490 |
| 2 | HistGradientBoostingRegressor |  direct euro | 1986 | 345 | 1342.48 | 2130.05 | 0.5402 |
| 3 | HistGradientBoostingRegressor |  direct euro | 2361 | 302 | 1454.34 | 2417.01 | 0.0715 |
| 4 | HistGradientBoostingRegressor |  direct euro | 2656 | 380 | 1464.21 | 2822.76 | 0.4078 |
| 5 | HistGradientBoostingRegressor |  direct euro | 2995 | 312 | 1130.31 | 1845.79 | 0.5314 |
| 1 | RandomForestRegressor |  log1p + expm1 | 1637 | 380 | 1298.44 | 2152.25 | 0.0959 |
| 2 | RandomForestRegressor |  log1p + expm1 | 1986 | 345 | 1414.71 | 2677.07 | 0.2737 |
| 3 | RandomForestRegressor |  log1p + expm1 | 2361 | 302 | 1211.45 | 2103.00 | 0.2971 |
| 4 | RandomForestRegressor |  log1p + expm1 | 2656 | 380 | 1523.45 | 3225.83 | 0.2266 |
| 5 | RandomForestRegressor |  log1p + expm1 | 2995 | 312 | 1110.49 | 2026.65 | 0.4351 |
| 1 | RandomForestRegressor |  direct euro | 1637 | 380 | 1199.42 | 1815.30 | 0.3568 |
| 2 | RandomForestRegressor |  direct euro | 1986 | 345 | 1343.16 | 2241.93 | 0.4906 |
| 3 | RandomForestRegressor |  direct euro | 2361 | 302 | 1288.38 | 1977.47 | 0.3785 |
| 4 | RandomForestRegressor |  direct euro | 2656 | 380 | 1467.36 | 2850.94 | 0.3959 |
| 5 | RandomForestRegressor |  direct euro | 2995 | 312 | 1083.85 | 1727.94 | 0.5893 |

Media ± deviazione standard sui 5 fold.

| Modello | Trasformazione target | MAE (€) | RMSE (€) | R² |
|---|---|---:|---:|---:|
| Ridge | log1p + expm1 | 1321.35 ± 174.30 | 2349.37 ± 446.59 | 0.3225 ± 0.0720 |
| Ridge | direct euro | 1345.93 ± 157.92 | 2114.21 ± 512.07 | 0.4497 ± 0.1205 |
| HistGradientBoostingRegressor | log1p + expm1 | 1302.03 ± 132.41 | 2365.66 ± 476.84 | 0.3061 ± 0.1294 |
| HistGradientBoostingRegressor | direct euro | 1301.68 ± 151.55 | 2179.16 ± 408.24 | 0.4000 ± 0.1716 |
| RandomForestRegressor | log1p + expm1 | 1311.71 ± 145.71 | 2436.96 ± 456.27 | 0.2657 ± 0.1096 |
| RandomForestRegressor | direct euro | 1276.44 ± 129.67 | 2122.72 ± 403.97 | 0.4422 ± 0.0866 |

### Confronto target diretto vs `log1p` + `expm1`

Il confronto usa gli stessi fold, predittori e modelli. Una deviazione standard più bassa tra i fold è usata come indicatore di maggiore stabilità.

| Modello | Esito target diretto in euro |
|---|---|
| Ridge | migliora sia RMSE medio sia R² medio; nessuna deviazione standard minore su entrambe le metriche (Δ RMSE=-235.16 €, Δ R²=+0.1272; σ RMSE 446.59→512.07 €, σ R² 0.0720→0.1205) |
| HistGradientBoostingRegressor | migliora sia RMSE medio sia R² medio; deviazione standard minore solo per RMSE (Δ RMSE=-186.50 €, Δ R²=+0.0939; σ RMSE 476.84→408.24 €, σ R² 0.1294→0.1716) |
| RandomForestRegressor | migliora sia RMSE medio sia R² medio; deviazione standard minore per RMSE e R² (Δ RMSE=-314.25 €, Δ R²=+0.1766; σ RMSE 456.27→403.97 €, σ R² 0.1096→0.0866) |

La tabella determina se il target diretto migliora (o peggiora) le medie di RMSE e R² e se riduce la variabilità tra fold. Questo esperimento non include un baseline senza gap o con split casuale, quindi non attribuisce al gap un miglioramento quantitativo rispetto a tali protocolli.

## Controlli anti-leakage

- Le feature escludono ID, cliente, data grezza, rumore casuale e target.
- Per ogni fold il cutoff del training è calcolato solo dalla data iniziale della validation; nessuna osservazione più recente del cutoff entra nel training.
- Imputatori, encoder e scaler apprendono i parametri esclusivamente chiamando `fit` sul training fold.
- Per la regressione la maschera dei target osservati è applicata separatamente a training e validation dopo lo split temporale.
