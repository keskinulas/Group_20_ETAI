"""Helpers for recording evaluation configuration and runtime versions."""

from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import platform


PACKAGES_TO_RECORD = (
    "numpy",
    "pandas",
    "scikit-learn",
    "PyYAML",
    "joblib",
)


def write_run_metadata(config_path: Path, report_path: Path) -> Path:
    """Write the exact YAML and key runtime versions beside an evaluation report."""
    config_path = Path(config_path).resolve()
    report_path = Path(report_path).resolve()
    config_bytes = config_path.read_bytes()

    package_versions = {}
    for package in PACKAGES_TO_RECORD:
        try:
            package_versions[package] = version(package)
        except PackageNotFoundError:
            package_versions[package] = None

    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "packages": package_versions,
        "config_file": config_path.name,
        "config_sha256": sha256(config_bytes).hexdigest(),
        "config_yaml": config_bytes.decode("utf-8"),
        "report_file": report_path.name,
    }

    metadata_path = report_path.with_name(
        f"{report_path.stem}.metadata.json"
    )
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return metadata_path
