"""Helpers for selecting configured model runs."""

import csv
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

VALIDATION_MAP_COLUMN = "metrics/mAP50-95(B)"


def configured_runs(config: Mapping[str, Any]) -> tuple[str, ...]:
    """Return and validate the run names listed in ``export.runs``."""
    export = config.get("export")
    if not isinstance(export, Mapping):
        raise ValueError("params.yaml must define an export section")

    runs = export.get("runs")
    if not isinstance(runs, list) or not runs:
        raise ValueError("params.yaml export.runs must be a non-empty list")
    if any(not isinstance(name, str) or not name.strip() for name in runs):
        raise ValueError("params.yaml export.runs must contain non-empty run names")
    if len(set(runs)) != len(runs):
        raise ValueError("params.yaml export.runs must not contain duplicate run names")

    unconfigured = [name for name in runs if not isinstance(config.get(name), Mapping)]
    if unconfigured:
        raise ValueError(
            "params.yaml export.runs references missing run sections: " + ", ".join(unconfigured)
        )
    return tuple(runs)


def validation_map(results_path: Path) -> float:
    """Return the last finite validation mAP50-95 value recorded for a run."""
    if not results_path.is_file():
        raise FileNotFoundError(f"Training results are missing: {results_path}")
    last_value = None
    with results_path.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            try:
                value = float(row.get(VALIDATION_MAP_COLUMN, ""))
            except (TypeError, ValueError):
                continue
            if math.isfinite(value):
                last_value = value
    if last_value is None:
        raise ValueError(
            f"No finite validation mAP50-95 value in {results_path} "
            f"(expected column {VALIDATION_MAP_COLUMN!r})"
        )
    return last_value


def select_best_validation_run(
    root: Path,
    config: Mapping[str, Any],
) -> tuple[str, dict[str, float]]:
    """Select the configured run with the highest final validation mAP50-95."""
    scores = {
        run_name: validation_map(root / "models" / run_name / "results.csv")
        for run_name in configured_runs(config)
    }
    return max(scores, key=scores.__getitem__), scores
