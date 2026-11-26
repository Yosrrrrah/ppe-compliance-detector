import csv
from pathlib import Path

import pytest

from scripts.finalize_after_training import _count_epochs, _require_full_runs

RUN_NAMES = ("baseline", "bigger", "tuned_aug")


def _write_results(root: Path, run_name: str, epochs: int) -> None:
    """Write generated-looking epoch rows for preflight tests."""
    run_dir = root / "models" / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / "results.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("epoch", "metrics/precision", "metrics/mAP50-95(B)"))
        for epoch in range(epochs):
            writer.writerow((epoch, "", 0.1))


def _config(epochs: int) -> dict[str, dict[str, int] | dict[str, list[str]]]:
    config: dict[str, dict[str, int] | dict[str, list[str]]] = {
        run_name: {"epochs": epochs} for run_name in RUN_NAMES
    }
    config["rare_boost"] = {"epochs": epochs}
    config["export"] = {"runs": list(RUN_NAMES)}
    return config


def test_epoch_counter_ignores_header_and_empty_rows(tmp_path: Path) -> None:
    _write_results(tmp_path, "baseline", 3)

    assert _count_epochs(tmp_path / "models" / "baseline" / "results.csv") == 3


def test_finalizer_requires_each_run_to_complete_configured_epochs(tmp_path: Path) -> None:
    config = _config(4)
    for run_name in RUN_NAMES:
        _write_results(tmp_path, run_name, 4)

    with pytest.raises(RuntimeError, match="bigger: 3 of 4 epochs"):
        _write_results(tmp_path, "bigger", 3)
        _require_full_runs(tmp_path, config)


def test_finalizer_rejects_missing_run_results(tmp_path: Path) -> None:
    config = _config(2)

    with pytest.raises(RuntimeError, match="bigger: 0 of 2 epochs"):
        _write_results(tmp_path, "baseline", 2)
        _write_results(tmp_path, "tuned_aug", 2)
        _require_full_runs(tmp_path, config)


def test_finalizer_accepts_all_complete_runs(tmp_path: Path) -> None:
    config = _config(2)
    for run_name in RUN_NAMES:
        _write_results(tmp_path, run_name, 2)

    assert _require_full_runs(tmp_path, config) == {run_name: 2 for run_name in RUN_NAMES}
