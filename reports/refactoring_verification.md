> Historical audit of the first structural refactor. For the current reduced scope and commands, see scope_simplification_verification.md.

# Staged refactoring verification

The refactoring preserves the current source CSVs, intermediate CSV round trips,
configuration, model families, retained models, hyperparameters and threshold.
Checks compare a frozen copy of the pre-refactor code with the implementation in
the same runtime. They do not compare against historical metrics from other environments.

## Phases

1. Baseline: all 30 existing tests passed; the original source/data were frozen outside the repository.
2. Relocation of pipeline/feature helpers and report code: all 30 tests passed; selected feature matrices matched exactly.
3. Shared evaluation engine and explicit experiment recipes: all 30 tests passed.
4. Shared data preparation and explanation calculations, keeping CSV reads/writes; consolidated notebooks and report templates.
5. Final suite: **35 tests passed, zero failures or errors**, including five new behavioral/integration tests.

## Before/after comparisons

| Check | Result |
|---|---|
| Original CSVs, config.yaml and dependency files | SHA-256 unchanged |
| Five regenerated cleaned/engineered CSVs | Byte-for-byte identical |
| All 986 test probabilities and spending predictions | Maximum absolute difference 0.0 |
| Kaggle, spending and expected-spending outputs | Byte-for-byte identical |
| Existing/new-customer examples | Identical result objects |
| Selected-model inputs and artifact metadata | Exact match, including dtypes, order and training-row counts |
| Three retained-model development periods | Every prediction and metric identical |
| Main notebook comparison, GridSearchCV and threshold search | Exact result JSON match, excluding the relocated absolute input path |
| Full grouped/scaler/feature-ablation diagnostic | Report byte-for-byte identical |
| Full temporal direct/log-target diagnostic | Report byte-for-byte identical |
| Four outer nested folds and final replay | Exact JSON match, including choices, thresholds, dates, counts and metrics |
| Global/grouped permutation and local SHAP explanations | Byte-for-byte identical outputs |
| Categorical ablation, including its original Downloads input | Identical scores and per-period gains |
| Current Markdown template renderers against original functions | Identical text/tables on controlled inputs |
| Consolidated audit and categorical notebooks | Executed successfully |

The nested selection remains independent of outer outcomes. Strict notebook
date boundaries and inclusive supplementary boundaries remain distinct.
Per-fold preprocessing, eligibility masks, target transformations, clipping,
unweighted fold aggregation and threshold tie-breaking were preserved.
Prediction routes were checked with Pipeline.fit forbidden after training.

## Size and complexity

| Code | Before | After | Reduction |
|---|---:|---:|---:|
| main.py + src/*.py | 3427 | 3070 | 10.4% |
| Notebook code cells | 1064 | 796 | 25.2% |
| Test code | 899 | 1007 | Coverage expanded |

Counts include physical lines, comments and blanks; notebook JSON and saved output
are excluded. Report text is now in 135 tracked Markdown template lines,
which are **not deleted functionality** and must be included in the submission.
The reduction is more conservative than the initial estimate: preserving all
protocols, validations and CSV boundaries took priority over a line-count target.
The main complexity improvement is one fit/predict/score execution path rather than
separate loops for every diagnostic. Model complexity and the experiment workload
have not been reduced; no training-speed improvement is claimed.

## Reproduction and limits

Run `python -m unittest discover -s tests -v`. The full comparisons additionally ran
the actual training, batch/single/explain routes, the main notebook and all three
evaluation protocols in isolated output directories. Full baseline/after artifacts,
logs and the reference runner are retained locally at `C:\Users\anton\.codex\visualizations\2026\12\18\01a289d2-5494-7a00-ac06-a9fcfadea963\etai-refactor-audit`.

The exact machine-readable checks, hashes, environment and per-period metrics are
in `refactoring_verification.json`. Audit metadata timestamps and isolated output
paths naturally differ. Historical development limitations remain unchanged.
macOS and the complete segmentation experiment were not rerun; the segmentation
implementation retains its original algorithm and only imports the relocated split helper.
