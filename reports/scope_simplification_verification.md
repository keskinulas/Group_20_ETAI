# Scope simplification verification

Verified 2026-12-18T22:20:15.387571+00:00 on Windows, Python 3.12.10.

## Outcome

The original Logistic Regression and Extra Trees selections are retained. The numeric classifier improved temporal F1 by 0.01058163 and AUC by 0.00224777, but customer-grouped F1 fell 0.00621596. It was rejected against the conservative 0.005 customer margin fixed before execution. The original temporal limits themselves passed; this customer margin was an additional safeguard, not a threshold changed after seeing results.

## Observed checks

- Baseline: 35 tests passed. Structural phase: 35 passed. Final: 36 passed, zero failures/errors.
- All 11 CSV files present before this round remain byte-identical, including historical records.
- All five regenerated intermediate CSVs and all prediction/importance CSVs match the baseline byte-for-byte.
- Both tasks' predictions for all 986 test rows and all three temporal periods have maximum absolute difference 0.0.
- Selected feature matrices match exactly, including order and dtypes. All 100 Extra Trees learned tree states match exactly.
- Single-purchase results, fold membership, local SHAP JSON and global/grouped permutation CSVs match.
- Main notebook search choices, threshold table and retained metrics match a fresh execution of the frozen pre-change notebook exactly.
- All three notebooks' code cells executed successfully. All five analysis CLI commands completed successfully.
- Dependency files and retained model configurations are unchanged. Configuration now describes the smaller research scope and explicit classifier trial.

## Size

| Measure | Before this round | After |
|---|---:|---:|
| Application Python | 3070 | 2196 |
| Test Python | 1007 | 826 |
| Notebook code cells | 796 | 744 |
| Combined | 4873 | 3766 |
| Functions over 100 lines | 4 | 2 |
| Largest function | 263 | 133 |

Counts include physical lines, comments and blanks; notebook JSON/output and generated reports are excluded. Application code fell by 874 lines (28.5%). No archived Python was introduced to inflate the reduction.

## Scope and reproducibility

The main temporal feature/model/tuning/threshold procedure is shared between the CLI and notebook. Broad scaler grids, the separate direct/log-target diagnostic, nested selection and clustering/experts were retired. A retained-pair customer check, a history-defined business error analysis and a paired noise ablation remain. Five classifier families, four regressor families, tuning, selection, deployment and explanations remain covered.

Original test cases requiring retired functionality were replaced with active protocol, customer leakage and adoption guard tests. Existing preprocessing, feature, prediction and explanation safeguards remain. The final suite includes an explicit frozen Extra Trees configuration/input contract and a check that inference does not construct an unused estimator.

The numeric classifier was not adopted, so its proposed numeric-only explanation rewrite was not applied. Geography reconstruction, raw/intermediate CSV boundaries and the existing explanation files remain intact. Historical experiment artifacts remain identifiable as historical; any source needed to substantiate a submitted historical claim must accompany it.

Detailed hashes, per-check results and limits are in `scope_simplification_verification.json`. The frozen source, reference runner, models, predictions and execution logs are retained at `C:\Users\anton\.codex\visualizations\2026\12\18\01a289d2-5494-7a00-ac06-a9fcfadea963\etai-scope-audit`. Production comparisons used isolated output directories; current pipeline outputs can be generated with the README commands. No independent new holdout or macOS execution is claimed.
