# Experiment records

The main workflow is now `notebooks/baseline_models.ipynb`, configured under `modeling` in `config.yaml`. Its development search and retained configuration are saved to `modeling_results.json` and a matching metadata file. Run the notebook to regenerate it. This file records a selection, not trained deployment models.

## Historical comparisons

The following reports are retained as evidence of previous experiments, not as the current final model configuration:

- `window_delta_feature_comparison.md`: early temporal comparison of six historical-window differences.
- `window_delta_temporal_comparison.md` and `window_delta_grouped_comparison.md`: later comparisons with the same configuration/environment. The features slightly helped tree regression, hurt Ridge and did not give a consistent classification gain.
- `model_tuning_results.md`: a previous search with a broader feature matrix and different temporal periods. Its Logistic Regression/Random Forest choices do not automatically replace the notebook comparison.
- `classification_threshold_results.md`: threshold 0.41 was selected for that earlier Logistic Regression setup. It must not be copied to a different classifier without evaluation.

Where present, metadata JSON files preserve the configuration/environment of those runs. Dedicated runners for these historical reports were consolidated into the main notebook; the new workflow need not reproduce their numbers because the feature views and periods differ. The useful conclusions are retained, and new tuning/threshold code is executable in the notebook.

The fifth temporal block was excluded from the previous parameter search, but had already been inspected during earlier feature analyses. Its score is not a completely untouched final evaluation. Likewise, the notebook periods have been reused for selection.

## Supplementary diagnostics

`grouped_cv_results.md` and `temporal_cv_results.md` can still be regenerated with `python main.py evaluate` and `python main.py evaluate-temporal` after cleaning and feature generation. These sensitivity analyses use the broader feature matrix, not necessarily the notebook selection.

## Paired check after consolidation

`notebooks/comparison_before_after.ipynb` compares the frozen previous and simplified solutions on identical cleaned rows and temporal folds. It evaluates the notebook periods and former five-fold protocol without retuning. Outputs are `comparison_before_after.md`, per-fold CSV scores, a fold manifest and run metadata. This diagnostic does not change the main modeling selection or production configuration.

The retained pair is configured once in `modeling.selected`: the previous classification pipeline with threshold 0.41 and the simplified Extra Trees regressor. The final notebook cell constructs these with `build_selected_model` and records their metrics. The paired comparison remains frozen to the two solutions that were compared before retaining this combination.
