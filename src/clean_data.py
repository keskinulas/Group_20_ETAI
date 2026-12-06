import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from .data import PROJECT_ROOT, clean_csv_files
except ImportError:
    from src.data import PROJECT_ROOT, clean_csv_files


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Clean and merge train, test, and customer CSV files."
    )
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "config.yaml")
    args = parser.parse_args()

    for path, rows in clean_csv_files(args.config).items():
        print(f"{path}: {rows} rows")


if __name__ == "__main__":
    main()
