import argparse
import logging
from pathlib import Path

from src.data import PROJECT_ROOT, clean_csv_files
from src.evaluation import run_grouped_evaluation
from src.features import engineer_feature_csvs
from src.temporal_evaluation import run_temporal_evaluation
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
            "evaluate-temporal",
            "evaluate-nested",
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
    elif args.command == "evaluate":
        report_path = run_grouped_evaluation(args.config)
        print(f"Grouped CV results: {report_path}")
        return
    elif args.command == "evaluate-nested":
        from src.nested_evaluation import run_nested_evaluation
        print(f"Nested temporal CV results: {run_nested_evaluation(args.config)}")
        return
    elif args.command == "evaluate-temporal":
        report_path = run_temporal_evaluation(args.config)
        print(f"Temporal CV results: {report_path}")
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
    main()
