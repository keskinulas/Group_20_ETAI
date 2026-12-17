# Experiment records

The main workflow is now `notebooks/baseline_models.ipynb`, configured under `modeling` in `config.yaml`. Its development search and retained configuration are saved to `modeling_results.json` and a matching metadata file. Run the notebook to regenerate it. This file records a selection, not trained deployment models.

## Current model comparison

- `model_family_comparison.md` is the current scorecard for all five configured classifiers and four regressors. Its three-period results are also displayed in the main notebook; they are development metrics, not independent final estimates.
- `modeling_results.json` and `modeling_results.metadata.json` were regenerated from the current notebook run and active config. They record the tuning search and retained-model development metrics, not trained deployment models.
- `model_interpretation.md` documents the current SHAP example and the limits of the local/global explanations.

## Historical comparisons

The following reports are retained as evidence of previous experiments, not as the current final model configuration:

- `window_delta_temporal_comparison.md` and `window_delta_grouped_comparison.md`: later comparisons with the same configuration/environment. The features slightly helped tree regression, hurt Ridge and did not give a consistent classification gain.
- `model_tuning_results.md`: a previous search with a broader feature matrix and different temporal periods. Its Logistic Regression/Random Forest choices do not automatically replace the notebook comparison.
- `classification_threshold_results.md`: threshold 0.41 was selected for that earlier Logistic Regression setup. It must not be copied to a different classifier without evaluation.

Where present, metadata JSON files preserve the configuration/environment of those runs. Dedicated runners for these historical reports were consolidated into the main notebook; their numbers are not directly comparable because the feature views and periods differ. The current tuning and threshold-search outputs are in the main notebook and its regenerated `modeling_results.json`.

The fifth temporal block was excluded from the previous parameter search, but had already been inspected during earlier feature analyses. Its score is not a completely untouched final evaluation. Likewise, the notebook periods have been reused for selection.

## Supplementary diagnostics

`grouped_cv_results.md` can be regenerated with `python main.py evaluate` after cleaning and feature generation. It is a sensitivity analysis using the broader feature matrix, not necessarily the notebook selection. An older general temporal sensitivity report was dropped because it duplicated the retained nested temporal and window-delta temporal evaluations and preserved an obsolete feature flag.

## Paired check after consolidation

The retained `comparison_before_after` files record a frozen comparison of previous and simplified solutions on identical cleaned rows and temporal folds. It evaluates notebook periods and the former five-fold protocol without retuning. This diagnostic does not change the main modeling selection or production configuration.

This bundle is a historical comparison, not a scorecard for the active configuration: its simplified classifier uses StandardScaler and threshold 0.45, whereas the active configuration uses PowerTransformer and threshold 0.41. Its regressor also predates the active `max_features: 0.75` setting. Do not present these scores as metrics for the current saved models.

`nested_temporal.json` remains a historical snapshot: its embedded configuration records Extra Trees `max_features=1.0`, while the active configuration uses 0.75. Consult `config.yaml` and the current scorecard/notebook before presenting any metric as current-model performance.
