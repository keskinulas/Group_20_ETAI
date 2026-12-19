"""Helpers for recording evaluation configuration and runtime versions."""
from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import platform

import pandas as pd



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


def _markdown_table(rows):
    columns = list(dict.fromkeys(key for row in rows for key in row))
    def cell(value):
        if isinstance(value, float):
            return f"{value:.4f}"
        if isinstance(value, (dict, list)):
            value = json.dumps(value, ensure_ascii=False)
        return str(value).replace("|", "\\|").replace("\n", " ")
    return "\n".join(["| " + " | ".join(columns) + " |",
                       "| " + " | ".join("---" for _ in columns) + " |",
                       *("| " + " | ".join(cell(row.get(key, "")) for key in columns) + " |" for row in rows)])


def write_results(config_path, output_path, report):
    """Keep machine-readable results and a compact readable companion together."""
    from .data import PROJECT_ROOT
    path = PROJECT_ROOT / output_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False,
                               allow_nan=False, default=lambda value: value.item()) + "\n", encoding="utf-8")
    lines = [f"# {path.stem.replace('_', ' ').title()}", ""]
    for key in ("status", "protocol", "objective", "limitation"):
        if key in report:
            lines.extend([str(report[key]), ""])
    tables = {}
    if "periods" in report:
        tables["Development periods"] = report["periods"]
    if "development_search" in report:
        tables["Development search"] = [dict(task=task, **choice) for task, choice in report["development_search"].items()]
    for task, records in report.get("model_family_results", {}).items():
        tables[f"{task} family comparison"] = pd.DataFrame(records).groupby("Model").mean(numeric_only=True).reset_index().to_dict("records")
    if "retained_development_metrics" in report:
        tables["Retained models"] = [dict(task=task, **value["mean"]) for task, value in report["retained_development_metrics"].items()]
    if "checks" in report:
        lines.extend([f"Numeric classifier passes acceptance checks: **{report['adopt_numeric']}**", ""])
        tables["Adoption checks"] = [dict(check=name, **value) for name, value in report["checks"].items()]
    results = report.get("results", [])
    if isinstance(results, list):
        tables["Results"] = results
    else:
        for name, value in results.items():
            if "mean" in value:
                tables[name] = value["folds"]
            else:
                tables[name] = [dict(protocol=protocol, **value[protocol]["mean"])
                                for protocol in ("temporal", "customer_grouped")]
    for title, rows in tables.items():
        if rows:
            lines.extend([f"## {title}", "", _markdown_table(rows), ""])
    if report.get("discussion"):
        lines.extend(["## Interpretation", "", *(f"- {item}" for item in report["discussion"]), ""])
    lines.extend([f"Full precision, per-fold values and configuration are in `{path.name}` and its metadata file.", ""])
    path.with_suffix(".md").write_text("\n".join(lines), encoding="utf-8")
    write_run_metadata(config_path, path)
    return path
