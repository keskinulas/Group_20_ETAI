# Report index

## Current reports

| Evidence | Source |
|---|---|
| Cleaning and feature audit | `cleaning_audit.json`, `cleaning_decisions.md` |
| Main development metrics | `modeling_results.json`, `modeling_results.md` |
| Classifier acceptance comparison | `classifier_comparison.json`, `classifier_comparison.md` |
| Customer sensitivity | `customer_sensitivity.json`, `customer_sensitivity.md` |
| Business error analysis | `business_error_analysis.json`, `business_error_analysis.md` |
| Noise assessment | `noise_assessment.json`, `noise_assessment.md` |
| Package and input manifest | `submission_manifest.json` |

The retained classifier is Logistic Regression with 69 engineered inputs and threshold 0.35. The 803 positives in the current Kaggle CSV come from threshold 0.35. Current reports describe development data and are not independent test results.

## Historical reports

Reports whose names or statements describe superseded models, thresholds, environments, or earlier audit states are historical and must not be copied into the current scorecard. In particular, `classification_threshold_results.md` may describe older threshold-selection runs and is not a current threshold report.
