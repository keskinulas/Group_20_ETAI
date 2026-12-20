"""Terminal entry point for the final purchase-prediction pipelines."""
import argparse
import logging
from pathlib import Path
from threadpoolctl import threadpool_limits

from src.data import PROJECT_ROOT, clean_csv_files, engineer_feature_csvs
from src.terminal import explain_models, predict_batch, predict_one, train_selected_models


def main():
    commands = {
        "clean": clean_csv_files,
        "feature": engineer_feature_csvs,
        "train": train_selected_models,
        "predict-batch": predict_batch,
        "predict-one": predict_one,
        "explain": explain_models,
    }
    parser = argparse.ArgumentParser(description="Train, predict and explain purchase models.")
    parser.add_argument("command", choices=commands)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "config.yaml")
    parser.add_argument("--input", type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.command in {"predict-one", "explain"}:
        if args.input is None:
            parser.error(f"{args.command} requires --input with a JSON purchase.")
        commands[args.command](args.config, args.input)
    else:
        result = commands[args.command](args.config)
        if args.command in {"clean", "feature"}:
            for path, rows in result.items():
                print(f"{path}: {rows} rows")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
