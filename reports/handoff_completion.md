# Handoff completion and release review

Base commit: `40e4cc591e691f4dd6cfa47fb733f71ea554f755` plus local completion changes. Configuration and raw inputs remain unchanged. Current Windows runtime: Python 3.12.10; core packages are recorded in the accompanying JSON. The friend adopted numeric Logistic Regression (17 inputs, threshold 0.45) and Extra Trees (9 inputs, max_features=1.0); both choices are preserved.

## Baseline and technical validation

- Rebuilt the stale local artifacts. Training uses 6,469 classification and 3,425 regression rows.
- Baseline suite: 42 tests passed. Completed suite: 44 tests passed, including renamed-target protection.
- Submission: 986 unique IDs in sample order; 734 positive decisions. Spending file has 734 rows; expected spending covers all 986 IDs.
- The three prediction CSVs and two permutation-importance CSVs remain byte-identical to the newly reproduced local baseline after completion changes. Local SHAP reconstruction remains valid.
- All baseline CLI commands, eight additional analysis commands and all three notebooks' code cells completed successfully. An extracted-package run is recorded in handoff_completion.json.
- Source changes are limited to configured-field exclusion protection and business discussion. No new model families, hyperparameters, acceptance margins, data cleaning rules or dependencies were introduced.

## Steps completed

9. Added reproducible cleaning and missing-outcome tables to data_audit.ipynb and cleaning_decisions.json/.md: 65 empty required-field purchases, 196 unknown positive spending labels, 486 invalid costs and 16 negative recencies. Compared missing amounts by year, development period and history. Unknown targets are never zero-filled.

10. Documented strict 90-day separation, customer-disjoint sensitivity and equal-weight period means versus pooled OOF metrics. Added protection and tests for configured/renamed targets entering selected inputs.

11. Refreshed business analysis. Added one action and one limitation for no-history, established and historically high-spending purchases. Segments overlap and intervention effects are not established.

16-17. Updated README/report index/interpretation, retained current decision evidence, recorded source/input hashes and prepared outputs/delivery/Group20_ETAI_2627.zip. Do not treat package generation as Kaggle submission or GitHub publication.

## Scientific acceptance exception — review before submission

The recorded Mac trial passed the customer F1 margin with a loss around 0.00491. The fresh Windows trial loses 0.00522496, exceeding the unchanged 0.005 limit by approximately 0.000225. The temporal checks and customer AUC margin pass; the customer F1 check fails. The current report correctly returns False.

This failure reproduces using unchanged friend code with the same Windows inputs and with original committed processed CSVs. It is not introduced by the target guard. The precise numerical cause of the cross-environment difference is not established. Do not loosen the margin, replace a failing report with the Mac snapshot or claim all seven Windows checks passed. The numeric configuration remains because the requested scope was to preserve the friend's choices. The team must review this exception before deciding its final scientific release; no automatic rollback or further tuning was performed.

## Optional simplification and external checks

Steps 12-15 were reviewed and deliberately deferred: splitting CSV preparation, removing compatibility paths, changing RMSE calculation or rewriting SHAP adds release risk without being needed for the mandatory fixes. Current prediction and explanation behavior is preserved.

Windows execution is verified in the existing Python 3.12.10 environment with pinned core versions. A new Mac installation cannot be verified on this Windows machine; the handoff's Mac run remains reported evidence. No external Kaggle upload, uploaded-file hash or repository-access permission was independently verified. Confirm those manually. The package is a review candidate while the scientific exception remains open.

Full logs, received artifacts and the frozen source are at `C:\Users\anton\.codex\visualizations\2026\12\18\01a289d2-5494-7a00-ac06-a9fcfadea963\etai-handoff-completion`. Internal handoff/audit guides and cache files are excluded from the delivery archive; all current source, tests, relevant notebooks, raw data, selected models and generated prediction files are included.

## Extracted-package result

The extracted archive completed help, clean, feature generation, train, all 44 tests, batch prediction, both individual examples, explain and evaluate with exit code 0. Its three prediction CSVs are byte-identical to the workspace outputs. Raw inputs, dependency files and config retain their received hashes. Source files in the tested copy match the final Python source. README and this verification were finalized afterwards; no runtime source changed.

The workspace also completed every additional analysis command and all three notebook code-cell sequences. No external publication was attempted. The scientific acceptance exception remains open despite successful technical checks.
