import argparse
import logging
from pathlib import Path

from src.data import PROJECT_ROOT, clean_csv_files
from src.evaluation import run_grouped_evaluation
from src.features import engineer_feature_csvs


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Clean data, engineer features, or run grouped evaluation."
    )
    parser.add_argument("command", choices=["clean", "feature", "evaluate"])
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "config.yaml")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.command == "clean":
        results = clean_csv_files(args.config)
    elif args.command == "feature":
        results = engineer_feature_csvs(args.config)
    else:
        report_path = run_grouped_evaluation(args.config)
        print(f"Grouped CV results: {report_path}")
        return

    for path, rows in results.items():
        print(f"{path}: {rows} rows")


if __name__ == "__main__":
    main()
