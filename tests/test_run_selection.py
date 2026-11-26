"""Tests for validation-only model selection."""

import csv
from pathlib import Path
from typing import Any

import pytest

from src.models.run_selection import select_best_validation_run, validation_map


def _write_results(path: Path, values: list[str | float]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("epoch", "metrics/mAP50-95(B)"))
        for epoch, value in enumerate(values, start=1):
            writer.writerow((epoch, value))


def test_validation_map_uses_last_finite_value(tmp_path: Path) -> None:
    results = tmp_path / "results.csv"
    _write_results(results, [0.4, "nan", "", 0.6])

    assert validation_map(results) == 0.6


def test_selection_uses_only_configured_runs_and_final_validation_scores(
    tmp_path: Path,
) -> None:
    scores = {"baseline": [0.51, 0.52], "bigger": [0.56], "tuned_aug": [0.55]}
    for run_name, values in scores.items():
        _write_results(tmp_path / "models" / run_name / "results.csv", values)
    _write_results(tmp_path / "models" / "rare_boost" / "results.csv", [0.99])
    config: dict[str, Any] = {
        run_name: {"epochs": 100} for run_name in ("baseline", "bigger", "tuned_aug")
    }
    config["rare_boost"] = {"epochs": 100}
    config["export"] = {"runs": ["baseline", "bigger", "tuned_aug"]}

    selected, validation_scores = select_best_validation_run(tmp_path, config)

    assert selected == "bigger"
    assert validation_scores == {"baseline": 0.52, "bigger": 0.56, "tuned_aug": 0.55}


def test_validation_map_rejects_results_without_a_finite_metric(tmp_path: Path) -> None:
    results = tmp_path / "results.csv"
    _write_results(results, ["", "nan"])

    with pytest.raises(ValueError, match="No finite validation mAP50-95"):
        validation_map(results)
