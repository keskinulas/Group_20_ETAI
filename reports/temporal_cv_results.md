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
| 1 | LogisticRegression |  3109 | 647 | 0.7533 | 0.8391 | 0.7791 | 0.6675 | 0.7190 |
| 2 | LogisticRegression |  3709 | 647 | 0.8254 | 0.8696 | 0.7919 | 0.7328 | 0.7612 |
| 3 | LogisticRegression |  4424 | 647 | 0.7636 | 0.7791 | 0.7191 | 0.6134 | 0.6621 |
| 4 | LogisticRegression |  5024 | 647 | 0.7931 | 0.8726 | 0.7886 | 0.6935 | 0.7380 |
| 5 | LogisticRegression |  5632 | 647 | 0.7705 | 0.8438 | 0.7487 | 0.7389 | 0.7438 |
| 1 | HistGradientBoostingClassifier |  3109 | 647 | 0.7629 | 0.8523 | 0.7847 | 0.6803 | 0.7288 |
| 2 | HistGradientBoostingClassifier |  3709 | 647 | 0.7855 | 0.8408 | 0.7175 | 0.7443 | 0.7306 |
| 3 | HistGradientBoostingClassifier |  4424 | 647 | 0.7243 | 0.7380 | 0.6908 | 0.5783 | 0.6296 |
| 4 | HistGradientBoostingClassifier |  5024 | 647 | 0.7878 | 0.8613 | 0.7792 | 0.7538 | 0.7663 |
| 5 | HistGradientBoostingClassifier |  5632 | 647 | 0.8067 | 0.8679 | 0.7950 | 0.7493 | 0.7715 |

Media ± deviazione standard sui 5 fold.

| Modello | ROC AUC | Average Precision | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| LogisticRegression | 0.7812 ± 0.0257 | 0.8408 ± 0.0337 | 0.7655 ± 0.0278 | 0.6892 ± 0.0460 | 0.7248 ± 0.0341 |
| HistGradientBoostingClassifier | 0.7734 ± 0.0282 | 0.8321 ± 0.0479 | 0.7534 ± 0.0414 | 0.7012 ± 0.0671 | 0.7253 ± 0.0510 |

## Regressione: `spend_next_90d`

Risultati fold per fold. `Righe train` e `Righe validation` contano solo target osservati.

| Fold | Modello | Trasformazione target | Righe train | Righe validation | MAE (€) | RMSE (€) | R² |
|---:|---|---|---:|---:|---:|---:|---:|
| 1 | Ridge |  log1p + expm1 | 1637 | 380 | 1249.34 | 1945.35 | 0.2614 |
| 2 | Ridge |  log1p + expm1 | 1986 | 345 | 1473.40 | 2672.56 | 0.2761 |
| 3 | Ridge |  log1p + expm1 | 2361 | 302 | 1210.05 | 2051.52 | 0.3311 |
| 4 | Ridge |  log1p + expm1 | 2656 | 380 | 1616.74 | 3157.60 | 0.2590 |
| 5 | Ridge |  log1p + expm1 | 2995 | 312 | 1110.00 | 2019.51 | 0.4391 |
| 1 | Ridge |  direct euro | 1637 | 380 | 1310.11 | 1778.06 | 0.3830 |
| 2 | Ridge |  direct euro | 1986 | 345 | 1568.85 | 2325.29 | 0.4520 |
| 3 | Ridge |  direct euro | 2361 | 302 | 1332.67 | 1980.96 | 0.3763 |
| 4 | Ridge |  direct euro | 2656 | 380 | 1568.74 | 3036.48 | 0.3147 |
| 5 | Ridge |  direct euro | 2995 | 312 | 1101.80 | 1564.82 | 0.6632 |
| 1 | HistGradientBoostingRegressor |  log1p + expm1 | 1637 | 380 | 1249.60 | 2031.30 | 0.1947 |
| 2 | HistGradientBoostingRegressor |  log1p + expm1 | 1986 | 345 | 1336.65 | 2386.75 | 0.4227 |
| 3 | HistGradientBoostingRegressor |  log1p + expm1 | 2361 | 302 | 1221.07 | 2078.05 | 0.3137 |
| 4 | HistGradientBoostingRegressor |  log1p + expm1 | 2656 | 380 | 1466.91 | 3127.33 | 0.2731 |
| 5 | HistGradientBoostingRegressor |  log1p + expm1 | 2995 | 312 | 1110.94 | 1880.00 | 0.5139 |
| 1 | HistGradientBoostingRegressor |  direct euro | 1637 | 380 | 1194.18 | 1840.59 | 0.3388 |
| 2 | HistGradientBoostingRegressor |  direct euro | 1986 | 345 | 1342.62 | 2159.11 | 0.5275 |
| 3 | HistGradientBoostingRegressor |  direct euro | 2361 | 302 | 1353.66 | 2154.68 | 0.2621 |
| 4 | HistGradientBoostingRegressor |  direct euro | 2656 | 380 | 1433.77 | 2776.52 | 0.4270 |
| 5 | HistGradientBoostingRegressor |  direct euro | 2995 | 312 | 1093.91 | 1785.59 | 0.5615 |
| 1 | RandomForestRegressor |  log1p + expm1 | 1637 | 380 | 1304.86 | 2189.08 | 0.0647 |
| 2 | RandomForestRegressor |  log1p + expm1 | 1986 | 345 | 1422.65 | 2646.74 | 0.2900 |
| 3 | RandomForestRegressor |  log1p + expm1 | 2361 | 302 | 1201.99 | 2100.85 | 0.2985 |
| 4 | RandomForestRegressor |  log1p + expm1 | 2656 | 380 | 1522.24 | 3216.70 | 0.2310 |
| 5 | RandomForestRegressor |  log1p + expm1 | 2995 | 312 | 1107.35 | 2011.04 | 0.4438 |
| 1 | RandomForestRegressor |  direct euro | 1637 | 380 | 1176.68 | 1800.53 | 0.3673 |
| 2 | RandomForestRegressor |  direct euro | 1986 | 345 | 1335.21 | 2159.74 | 0.5273 |
| 3 | RandomForestRegressor |  direct euro | 2361 | 302 | 1262.88 | 1941.85 | 0.4007 |
| 4 | RandomForestRegressor |  direct euro | 2656 | 380 | 1480.60 | 2853.84 | 0.3947 |
| 5 | RandomForestRegressor |  direct euro | 2995 | 312 | 1091.63 | 1731.50 | 0.5877 |

Media ± deviazione standard sui 5 fold.

| Modello | Trasformazione target | MAE (€) | RMSE (€) | R² |
|---|---|---:|---:|---:|
| Ridge | log1p + expm1 | 1331.91 ± 185.50 | 2369.31 ± 472.54 | 0.3133 ± 0.0681 |
| Ridge | direct euro | 1376.43 ± 176.49 | 2137.12 ± 514.80 | 0.4379 ± 0.1208 |
| HistGradientBoostingRegressor | log1p + expm1 | 1277.03 ± 119.23 | 2300.68 ± 444.94 | 0.3436 ± 0.1125 |
| HistGradientBoostingRegressor | direct euro | 1283.63 ± 122.41 | 2143.30 ± 352.40 | 0.4234 ± 0.1123 |
| RandomForestRegressor | log1p + expm1 | 1311.82 ± 148.65 | 2432.88 ± 448.94 | 0.2656 ± 0.1225 |
| RandomForestRegressor | direct euro | 1269.40 ± 133.55 | 2097.49 ± 405.54 | 0.4555 ± 0.0861 |

### Confronto target diretto vs `log1p` + `expm1`

Il confronto usa gli stessi fold, predittori e modelli. Una deviazione standard più bassa tra i fold è usata come indicatore di maggiore stabilità.

| Modello | Esito target diretto in euro |
|---|---|
| Ridge | migliora sia RMSE medio sia R² medio; nessuna deviazione standard minore su entrambe le metriche (Δ RMSE=-232.18 €, Δ R²=+0.1245; σ RMSE 472.54→514.80 €, σ R² 0.0681→0.1208) |
| HistGradientBoostingRegressor | migliora sia RMSE medio sia R² medio; deviazione standard minore per RMSE e R² (Δ RMSE=-157.39 €, Δ R²=+0.0798; σ RMSE 444.94→352.40 €, σ R² 0.1125→0.1123) |
| RandomForestRegressor | migliora sia RMSE medio sia R² medio; deviazione standard minore per RMSE e R² (Δ RMSE=-335.39 €, Δ R²=+0.1899; σ RMSE 448.94→405.54 €, σ R² 0.1225→0.0861) |

La tabella determina se il target diretto migliora (o peggiora) le medie di RMSE e R² e se riduce la variabilità tra fold. Questo esperimento non include un baseline senza gap o con split casuale, quindi non attribuisce al gap un miglioramento quantitativo rispetto a tali protocolli.

## Controlli anti-leakage

- Le feature escludono ID, cliente, data grezza, rumore casuale e target.
- Per ogni fold il cutoff del training è calcolato solo dalla data iniziale della validation; nessuna osservazione più recente del cutoff entra nel training.
- Imputatori, encoder e scaler apprendono i parametri esclusivamente chiamando `fit` sul training fold.
- Per la regressione la maschera dei target osservati è applicata separatamente a training e validation dopo lo split temporale.
