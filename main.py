import argparse
import logging
from pathlib import Path
from threadpoolctl import threadpool_limits

from src.data import PROJECT_ROOT, clean_csv_files, engineer_feature_csvs
from src.experiments import (compare_scalers, validation_importance, run_development_evaluation, run_customer_sensitivity,
                             compare_regressors, tune_classifier, compare_classifiers, evaluate_business_groups, assess_noise)
from src.terminal import explain_models, predict_batch, predict_one, train_selected_models


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Clean, engineer features, train/predict, explain, or evaluate models."
        )
    )
    parser.add_argument(
        "command",
        choices=[
            "clean",
            "feature",
            "evaluate",
            "validation-importance",
            "compare-scalers",
            "tune-classifier",
            "compare-regressors",
            "evaluate-customers",
            "compare-classifiers",
            "analyze-business",
            "assess-noise",
            "train",
            "predict-batch",
            "predict-one",
            "explain",
        ],
    )
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "config.yaml")
    parser.add_argument("--input", type=Path)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.command in {"predict-one", "explain"} and args.input is None:
        parser.error(f"{args.command} requires --input with a JSON purchase.")
    if args.command == "clean":
        results = clean_csv_files(args.config)
    elif args.command == "feature":
        results = engineer_feature_csvs(args.config)
    elif args.command == "compare-scalers":
        compare_scalers(args.config)
        return
    elif args.command == "validation-importance":
        validation_importance(args.config)
        return
    elif args.command == "evaluate":
        run_development_evaluation(args.config)
        return
    elif args.command == "compare-regressors":
        compare_regressors(args.config)
        return
    elif args.command == "tune-classifier":
        print(tune_classifier(args.config)["candidate"])
        return
    elif args.command == "evaluate-customers":
        run_customer_sensitivity(args.config)
        return
    elif args.command == "compare-classifiers":
        print(compare_classifiers(args.config)["adopt_numeric"])
        return
    elif args.command == "analyze-business":
        evaluate_business_groups(args.config)
        return
    elif args.command == "assess-noise":
        assess_noise(args.config)
        return
    elif args.command == "train":
        train_selected_models(args.config)
        return
    elif args.command == "predict-batch":
        predict_batch(args.config)
        return
    elif args.command == "predict-one":
        predict_one(args.config, args.input)
        return
    else:
        explain_models(args.config, args.input)
        return

    for path, rows in results.items():
        print(f"{path}: {rows} rows")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
