"""Verify the configured model runs before final evaluation."""

import csv
import math
from pathlib import Path
from typing import Any

import yaml

from src.models.run_selection import configured_runs

ROOT = Path(__file__).resolve().parents[1]
MAP_COLUMN = "metrics/mAP50-95(B)"


def _read_yaml(path: Path) -> dict[str, Any]:
    """Load a YAML mapping and report malformed configuration clearly."""
    with path.open(encoding="utf-8") as file:
        value = yaml.safe_load(file)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")
    return value


def _read_results(path: Path) -> list[dict[str, str]]:
    """Read non-empty epoch rows from a training results CSV."""
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as file:
        return [
            row
            for row in csv.DictReader(file)
            if any(value and value.strip() for value in row.values())
        ]


def _dataset_matches(actual: Any, expected: str) -> bool:
    """Compare relative or absolute dataset paths independent of OS separators."""
    if not isinstance(actual, str) or not actual.strip():
        return False
    normalized = actual.replace("\\", "/").removeprefix("./")
    return normalized == expected or normalized.endswith(f"/{expected}")


def verify_runs(
    root: Path = ROOT,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Return a verification row for each configured run and its failure details."""
    root = root.resolve()
    config = _read_yaml(root / "params.yaml")
    run_names = configured_runs(config)
    rows = []
    failures = []

    for run_name in run_names:
        run_config = config[run_name]
        expected_epochs = int(run_config["epochs"])
        expected_imgsz = int(run_config["imgsz"])
        expected_batch = int(run_config["batch"])
        expected_dataset = (
            "data/processed/dataset_oversampled.yaml"
            if run_config.get("oversample_rare")
            else "data/processed/dataset.yaml"
        )
        run_dir = root / "models" / run_name
        results = _read_results(run_dir / "results.csv")
        best_path = run_dir / "weights" / "best.pt"
        args_path = run_dir / "args.yaml"
        args = _read_yaml(args_path) if args_path.is_file() else {}
        last_map = results[-1].get(MAP_COLUMN, "") if results else ""
        try:
            map_is_valid = bool(last_map) and math.isfinite(float(last_map))
        except ValueError:
            map_is_valid = False

        checks = {
            "epochs": len(results) >= expected_epochs,
            "best.pt": best_path.is_file(),
            "validation mAP50-95": map_is_valid,
            "imgsz": args.get("imgsz") == expected_imgsz,
            "batch": args.get("batch") == expected_batch,
            "dataset yaml": _dataset_matches(args.get("data"), expected_dataset),
        }
        failed_checks = [name for name, passed in checks.items() if not passed]
        if failed_checks:
            failures.append(f"{run_name}: " + ", ".join(failed_checks))

        rows.append(
            {
                "run": run_name,
                "status": "PASS" if not failed_checks else "FAIL",
                "epochs": f"{len(results)}/{expected_epochs}",
                "best": "yes" if best_path.is_file() else "no",
                "mAP50-95": last_map or "N/A",
                "imgsz": f"{args.get('imgsz', 'N/A')}/{expected_imgsz}",
                "batch": f"{args.get('batch', 'N/A')}/{expected_batch}",
                "dataset": args.get("data", "N/A"),
                "expected_dataset": expected_dataset,
            }
        )
    return rows, failures


def _print_table(rows: list[dict[str, Any]]) -> None:
    """Print the verification report without deriving metric values."""
    columns = ("run", "status", "epochs", "best", "mAP50-95", "imgsz", "batch", "dataset")
    widths = {
        column: max(len(column), *(len(str(row[column])) for row in rows)) for column in columns
    }
    print(" | ".join(column.ljust(widths[column]) for column in columns))
    print("-+-".join("-" * widths[column] for column in columns))
    for row in rows:
        print(" | ".join(str(row[column]).ljust(widths[column]) for column in columns))


def main() -> None:
    """Print configured run checks and fail when any selected run is incomplete."""
    try:
        rows, failures = verify_runs()
    except (OSError, ValueError, KeyError) as error:
        print(f"FAIL: {error}")
        raise SystemExit(1) from error
    _print_table(rows)
    if failures:
        for failure in failures:
            print(f"FAIL: {failure}")
        raise SystemExit(1)
    print(f"PASS: all {len(rows)} runs in params.yaml export.runs are ready.")


if __name__ == "__main__":
    main()
