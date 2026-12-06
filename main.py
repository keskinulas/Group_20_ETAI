import argparse
import logging
from pathlib import Path

from src.data import PROJECT_ROOT, clean_csv_files
from src.features import engineer_feature_csvs


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Clean data or engineer leakage-safe features."
    )
    parser.add_argument("command", choices=["clean", "feature"])
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "config.yaml")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.command == "clean":
        results = clean_csv_files(args.config)
    else:
        results = engineer_feature_csvs(args.config)

    for path, rows in results.items():
        print(f"{path}: {rows} rows")


if __name__ == "__main__":
    main()
