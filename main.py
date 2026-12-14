import argparse
import logging
from pathlib import Path

from src.data import PROJECT_ROOT, clean_csv_files
from src.evaluation import run_grouped_evaluation
from src.features import engineer_feature_csvs
from src.temporal_evaluation import run_temporal_evaluation
from src.window_feature_evaluation import run_window_feature_grouped_comparison


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Clean data, engineer features, or run grouped/temporal evaluation."
        )
    )
    parser.add_argument(
        "command",
        choices=[
            "clean",
            "feature",
            "evaluate",
            "evaluate-temporal",
            "compare-window-features",
        ],
    )
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "config.yaml")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.command == "clean":
        results = clean_csv_files(args.config)
    elif args.command == "feature":
        results = engineer_feature_csvs(args.config)
    elif args.command == "evaluate":
        report_path = run_grouped_evaluation(args.config)
        print(f"Grouped CV results: {report_path}")
        return
    elif args.command == "compare-window-features":
        report_path = run_window_feature_grouped_comparison(args.config)
        print(f"Window feature comparison: {report_path}")
        return
    else:
        report_path = run_temporal_evaluation(args.config)
        print(f"Temporal CV results: {report_path}")
        return

    for path, rows in results.items():
        print(f"{path}: {rows} rows")


if __name__ == "__main__":
    main()
