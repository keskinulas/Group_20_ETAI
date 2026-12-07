# CV and scaler comparison results

Generato il: 2026-12-07

## Dataset e protocollo

- Train: 6,469 righe; test: 986 righe.
- Predittori: 61; righe valide classificazione: 6,469; righe valide regressione: 3,425; clienti: 607.
- Regimi confrontati: `KFold(n_splits=5, shuffle=True, random_state=42)` e `GroupKFold(n_splits=5)`.
- `KFold` mescola le righe e può collocare transazioni dello stesso cliente in training e validation. Con `GroupKFold`, ogni cliente rimane in un solo fold; la separazione è verificata per ogni fold.
- Per la regressione si usano solo righe con `spend_next_90d` osservato. Il target viene trasformato con `log1p` per il fit e le predizioni sono riportate in euro con `expm1` e clipping a zero.
- Seed dei modelli e di `QuantileTransformer`: 42. Deviazioni standard riportate come popolazione (`ddof=0`).
- Imputazione numerica (`median`), scaler numerico e imputazione/codifica categorica (`most_frequent`, `OneHotEncoder(handle_unknown="ignore", min_frequency=5)`) sono dentro la pipeline e rifittati nel training fold.
- Tutti i cinque scaler sono confrontati con entrambi i modelli di ogni task, inclusi i modelli HistGradientBoosting, come richiesto.
- Da `X` sono esclusi ID, `customer_id`, data, `random_noise` e i due target.
- La verifica sul test è stata eseguita per tutte le 20 combinazioni modello-scaler; tutte le predizioni sono finite.

## Classificazione: `repeat_purchase_90d`

Media ± deviazione standard sui 5 fold. Metrica: ROC AUC e Average Precision.

| CV | Modello | Scaler numerico | ROC AUC | Average Precision |
|---|---|---|---:|---:|
| KFold | LogisticRegression | RobustScaler | 0.7839 ± 0.0061 | 0.8348 ± 0.0049 |
| KFold | LogisticRegression | PowerTransformer | 0.7860 ± 0.0064 | 0.8373 ± 0.0061 |
| KFold | LogisticRegression | QuantileTransformer | 0.7847 ± 0.0061 | 0.8360 ± 0.0055 |
| KFold | LogisticRegression | Arcsinh + StandardScaler | 0.7851 ± 0.0056 | 0.8364 ± 0.0046 |
| KFold | LogisticRegression | StandardScaler | 0.7839 ± 0.0059 | 0.8349 ± 0.0046 |
| KFold | HistGradientBoostingClassifier | RobustScaler | 0.7959 ± 0.0086 | 0.8457 ± 0.0092 |
| KFold | HistGradientBoostingClassifier | PowerTransformer | 0.7959 ± 0.0093 | 0.8456 ± 0.0089 |
| KFold | HistGradientBoostingClassifier | QuantileTransformer | 0.7959 ± 0.0086 | 0.8457 ± 0.0092 |
| KFold | HistGradientBoostingClassifier | Arcsinh + StandardScaler | 0.7959 ± 0.0086 | 0.8457 ± 0.0093 |
| KFold | HistGradientBoostingClassifier | StandardScaler | 0.7959 ± 0.0086 | 0.8457 ± 0.0092 |
| GroupKFold | LogisticRegression | RobustScaler | 0.7604 ± 0.0343 | 0.8129 ± 0.0443 |
| GroupKFold | LogisticRegression | PowerTransformer | 0.7648 ± 0.0306 | 0.8162 ± 0.0420 |
| GroupKFold | LogisticRegression | QuantileTransformer | 0.7611 ± 0.0265 | 0.8126 ± 0.0416 |
| GroupKFold | LogisticRegression | Arcsinh + StandardScaler | 0.7637 ± 0.0312 | 0.8166 ± 0.0415 |
| GroupKFold | LogisticRegression | StandardScaler | 0.7600 ± 0.0344 | 0.8126 ± 0.0444 |
| GroupKFold | HistGradientBoostingClassifier | RobustScaler | 0.7847 ± 0.0248 | 0.8305 ± 0.0364 |
| GroupKFold | HistGradientBoostingClassifier | PowerTransformer | 0.7829 ± 0.0257 | 0.8287 ± 0.0370 |
| GroupKFold | HistGradientBoostingClassifier | QuantileTransformer | 0.7847 ± 0.0247 | 0.8305 ± 0.0364 |
| GroupKFold | HistGradientBoostingClassifier | Arcsinh + StandardScaler | 0.7847 ± 0.0248 | 0.8305 ± 0.0365 |
| GroupKFold | HistGradientBoostingClassifier | StandardScaler | 0.7847 ± 0.0247 | 0.8306 ± 0.0364 |

## Regressione: `spend_next_90d`

Il target è mancante in 3,044 righe e osservato in 3,425. I valori mancanti non vengono convertiti in zero. I risultati riportano media ± deviazione standard sui 5 fold, dopo `expm1`.

| CV | Modello | Scaler numerico | MAE (€) | RMSE (€) | R² |
|---|---|---|---:|---:|---:|
| KFold | Ridge | RobustScaler | 1299.15 ± 207.50 | 4806.24 ± 5292.20 | -7.8198 ± 16.2690 |
| KFold | Ridge | PowerTransformer | 1144.81 ± 49.03 | 1986.68 ± 135.60 | 0.4001 ± 0.0408 |
| KFold | Ridge | QuantileTransformer | 1144.98 ± 47.03 | 1983.19 ± 136.37 | 0.4026 ± 0.0359 |
| KFold | Ridge | Arcsinh + StandardScaler | 1142.75 ± 51.61 | 2022.64 ± 144.01 | 0.3790 ± 0.0315 |
| KFold | Ridge | StandardScaler | 1296.70 ± 203.90 | 4752.33 ± 5190.48 | -7.5439 ± 15.7210 |
| KFold | HistGradientBoostingRegressor | RobustScaler | 998.29 ± 48.80 | 1767.51 ± 139.60 | 0.5259 ± 0.0326 |
| KFold | HistGradientBoostingRegressor | PowerTransformer | 1001.43 ± 51.49 | 1766.32 ± 139.05 | 0.5264 ± 0.0340 |
| KFold | HistGradientBoostingRegressor | QuantileTransformer | 998.29 ± 48.80 | 1767.51 ± 139.60 | 0.5259 ± 0.0326 |
| KFold | HistGradientBoostingRegressor | Arcsinh + StandardScaler | 996.84 ± 49.49 | 1767.38 ± 139.68 | 0.5259 ± 0.0326 |
| KFold | HistGradientBoostingRegressor | StandardScaler | 998.29 ± 48.80 | 1767.51 ± 139.60 | 0.5259 ± 0.0326 |
| GroupKFold | Ridge | RobustScaler | 4862.33 ± 6942.77 | 92100.53 ± 179537.85 | -4639.9344 ± 9279.7801 |
| GroupKFold | Ridge | PowerTransformer | 1378.80 ± 317.15 | 2378.78 ± 596.30 | 0.0434 ± 0.0784 |
| GroupKFold | Ridge | QuantileTransformer | 1393.10 ± 324.66 | 2374.45 ± 598.95 | 0.0453 ± 0.1123 |
| GroupKFold | Ridge | Arcsinh + StandardScaler | 1382.93 ± 322.20 | 2434.29 ± 637.43 | 0.0066 ± 0.0650 |
| GroupKFold | Ridge | StandardScaler | 4950.15 ± 7121.25 | 94426.54 ± 184198.30 | -4882.5883 ± 9765.0976 |
| GroupKFold | HistGradientBoostingRegressor | RobustScaler | 1241.66 ± 258.20 | 2133.01 ± 515.98 | 0.2269 ± 0.0770 |
| GroupKFold | HistGradientBoostingRegressor | PowerTransformer | 1239.95 ± 259.46 | 2135.22 ± 519.85 | 0.2258 ± 0.0811 |
| GroupKFold | HistGradientBoostingRegressor | QuantileTransformer | 1241.87 ± 258.46 | 2133.23 ± 516.18 | 0.2267 ± 0.0768 |
| GroupKFold | HistGradientBoostingRegressor | Arcsinh + StandardScaler | 1241.05 ± 257.90 | 2133.60 ± 516.23 | 0.2264 ± 0.0776 |
| GroupKFold | HistGradientBoostingRegressor | StandardScaler | 1241.86 ± 258.46 | 2133.23 ± 516.18 | 0.2267 ± 0.0768 |

## Ablation dei ratio

I tre insiemi sono: tutte le feature (61), feature base senza ratio (42) e soli ratio (19). Ogni vista usa gli stessi indici dei fold del regime corrispondente; scaler e modello sono mantenuti fissi tra le viste.

Scelte fisse per modello, sulla base del confronto scaler precedente: LogisticRegression/PowerTransformer, HistGradientBoostingClassifier/StandardScaler, Ridge/QuantileTransformer e HistGradientBoostingRegressor/StandardScaler. Non viene selezionato uno scaler diverso per ciascuna vista.

### Classificazione

| Vista feature | N. feature | CV | Modello | Scaler fissato | ROC AUC | Average Precision |
|---|---:|---|---|---|---:|---:|
| Full | 61 | KFold | LogisticRegression | PowerTransformer | 0.7860 ± 0.0064 | 0.8373 ± 0.0061 |
| Full | 61 | KFold | HistGradientBoostingClassifier | StandardScaler | 0.7959 ± 0.0086 | 0.8457 ± 0.0092 |
| Base (no ratios) | 42 | KFold | LogisticRegression | PowerTransformer | 0.7843 ± 0.0041 | 0.8358 ± 0.0039 |
| Base (no ratios) | 42 | KFold | HistGradientBoostingClassifier | StandardScaler | 0.7980 ± 0.0046 | 0.8469 ± 0.0046 |
| Ratios only | 19 | KFold | LogisticRegression | PowerTransformer | 0.7688 ± 0.0055 | 0.8219 ± 0.0038 |
| Ratios only | 19 | KFold | HistGradientBoostingClassifier | StandardScaler | 0.7719 ± 0.0126 | 0.8274 ± 0.0096 |
| Full | 61 | GroupKFold | LogisticRegression | PowerTransformer | 0.7648 ± 0.0306 | 0.8162 ± 0.0420 |
| Full | 61 | GroupKFold | HistGradientBoostingClassifier | StandardScaler | 0.7847 ± 0.0247 | 0.8306 ± 0.0364 |
| Base (no ratios) | 42 | GroupKFold | LogisticRegression | PowerTransformer | 0.7623 ± 0.0310 | 0.8135 ± 0.0430 |
| Base (no ratios) | 42 | GroupKFold | HistGradientBoostingClassifier | StandardScaler | 0.7804 ± 0.0226 | 0.8267 ± 0.0329 |
| Ratios only | 19 | GroupKFold | LogisticRegression | PowerTransformer | 0.7663 ± 0.0210 | 0.8087 ± 0.0407 |
| Ratios only | 19 | GroupKFold | HistGradientBoostingClassifier | StandardScaler | 0.7615 ± 0.0209 | 0.8042 ± 0.0405 |

### Regressione

La regressione usa le 3,425 righe con target osservato e valuta gli errori in euro dopo `expm1`.

| Vista feature | N. feature | CV | Modello | Scaler fissato | MAE (€) | RMSE (€) | R² |
|---|---:|---|---|---|---:|---:|---:|
| Full | 61 | KFold | Ridge | QuantileTransformer | 1144.98 ± 47.03 | 1983.19 ± 136.37 | 0.4026 ± 0.0359 |
| Full | 61 | KFold | HistGradientBoostingRegressor | StandardScaler | 998.29 ± 48.80 | 1767.51 ± 139.60 | 0.5259 ± 0.0326 |
| Base (no ratios) | 42 | KFold | Ridge | QuantileTransformer | 1149.01 ± 45.80 | 2005.59 ± 139.53 | 0.3892 ± 0.0356 |
| Base (no ratios) | 42 | KFold | HistGradientBoostingRegressor | StandardScaler | 996.73 ± 45.46 | 1753.54 ± 143.90 | 0.5333 ± 0.0366 |
| Ratios only | 19 | KFold | Ridge | QuantileTransformer | 1256.05 ± 46.15 | 2257.39 ± 124.31 | 0.2255 ± 0.0289 |
| Ratios only | 19 | KFold | HistGradientBoostingRegressor | StandardScaler | 1071.13 ± 42.13 | 1902.35 ± 123.91 | 0.4505 ± 0.0223 |
| Full | 61 | GroupKFold | Ridge | QuantileTransformer | 1393.10 ± 324.66 | 2374.45 ± 598.95 | 0.0453 ± 0.1123 |
| Full | 61 | GroupKFold | HistGradientBoostingRegressor | StandardScaler | 1241.86 ± 258.46 | 2133.23 ± 516.18 | 0.2267 ± 0.0768 |
| Base (no ratios) | 42 | GroupKFold | Ridge | QuantileTransformer | 1390.11 ± 301.57 | 2367.51 ± 556.69 | 0.0402 ± 0.1415 |
| Base (no ratios) | 42 | GroupKFold | HistGradientBoostingRegressor | StandardScaler | 1266.06 ± 316.37 | 2223.70 ± 600.44 | 0.1744 ± 0.0245 |
| Ratios only | 19 | GroupKFold | Ridge | QuantileTransformer | 1287.05 ± 274.19 | 2276.11 ± 579.62 | 0.1278 ± 0.0714 |
| Ratios only | 19 | GroupKFold | HistGradientBoostingRegressor | StandardScaler | 1340.77 ± 378.38 | 2323.05 ± 678.63 | 0.1041 ± 0.0964 |

### Composizione dei fold di regressione

La quota maggiore indica la percentuale della spesa osservata nel fold attribuibile al cliente con spesa totale più alta.

| CV | Fold | Righe | Clienti | Somma spesa (€) | Media spesa (€) | Quota cliente maggiore |
|---|---:|---:|---:|---:|---:|---:|
| KFold | 1 | 685 | 189 | 1227282.33 | 1791.65 | 18.43% |
| KFold | 2 | 685 | 177 | 1325661.38 | 1935.27 | 17.29% |
| KFold | 3 | 685 | 182 | 1339850.19 | 1955.99 | 21.06% |
| KFold | 4 | 685 | 197 | 1316873.82 | 1922.44 | 24.04% |
| KFold | 5 | 685 | 181 | 1371578.18 | 2002.30 | 17.23% |
| GroupKFold | 1 | 685 | 59 | 1184375.29 | 1729.02 | 54.80% |
| GroupKFold | 2 | 685 | 60 | 1864566.31 | 2721.99 | 69.21% |
| GroupKFold | 3 | 685 | 62 | 1331270.05 | 1943.46 | 33.90% |
| GroupKFold | 4 | 685 | 62 | 872124.29 | 1273.17 | 17.59% |
| GroupKFold | 5 | 685 | 63 | 1328909.96 | 1940.01 | 31.43% |

## Compatibilità del test

Categorie presenti nel test ma non nel train: `payment_type`: 3, `commercial_zone`: 2, `transport_method`: 2, `warehouse`: 1, `postal_area`: 7, `municipality`: 4. `handle_unknown="ignore"` consente la trasformazione senza apprendere categorie dal test.

## Scaler confrontati

Tutti sono applicati alle sole feature numeriche dopo `SimpleImputer(strategy="median")`, all'interno del `ColumnTransformer`:

- `RobustScaler(quantile_range=(25.0, 75.0))`
- `PowerTransformer(method="yeo-johnson", standardize=True)`
- `QuantileTransformer(n_quantiles=500, output_distribution="normal", random_state=42)`
- `FunctionTransformer(np.arcsinh)` seguito da `StandardScaler()`
- `StandardScaler()` (baseline)

## Interpretazione

La differenza tra i due regimi misura quanto la validazione ottimistica può dipendere dalla presenza di clienti già visti nei fold di training. `GroupKFold` è il confronto anti-leakage a livello di cliente; `KFold` rappresenta lo split casuale per riga richiesto. Le metriche aggregate sono confrontabili all'interno dello stesso regime tra scaler e modelli.
