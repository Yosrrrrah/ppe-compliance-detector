"""Tests for configured-run validation before final evaluation."""

import csv
from pathlib import Path
from typing import Any

import yaml

from scripts.verify_runs_before_final import verify_runs

RUN_NAMES = ("baseline", "bigger", "tuned_aug")


def _write_params(root: Path) -> None:
    config: dict[str, Any] = {
        run_name: {"epochs": 2, "imgsz": 640, "batch": 16} for run_name in RUN_NAMES
    }
    config["rare_boost"] = {"epochs": 2, "imgsz": 640, "batch": 16, "oversample_rare": True}
    config["export"] = {"runs": list(RUN_NAMES), "imgsz": 640, "best_run": "tuned_aug"}
    (root / "params.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")


def _write_run(root: Path, run_name: str) -> None:
    run_dir = root / "models" / run_name
    (run_dir / "weights").mkdir(parents=True)
    (run_dir / "weights" / "best.pt").write_bytes(b"fixture checkpoint")
    (run_dir / "args.yaml").write_text(
        "imgsz: 640\nbatch: 16\ndata: data/processed/dataset.yaml\n",
        encoding="utf-8",
    )
    with (run_dir / "results.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("epoch", "metrics/mAP50-95(B)"))
        writer.writerow((1, "0.5"))
        writer.writerow((2, "0.5"))


def test_three_configured_runs_pass_without_rare_boost_artifacts(tmp_path: Path) -> None:
    _write_params(tmp_path)
    for run_name in RUN_NAMES:
        _write_run(tmp_path, run_name)

    rows, failures = verify_runs(tmp_path)

    assert not failures
    assert [row["run"] for row in rows] == list(RUN_NAMES)
    assert all(row["status"] == "PASS" for row in rows)


def test_missing_configured_run_fails_clearly(tmp_path: Path) -> None:
    _write_params(tmp_path)
    for run_name in ("baseline", "tuned_aug"):
        _write_run(tmp_path, run_name)

    rows, failures = verify_runs(tmp_path)

    assert rows[1]["run"] == "bigger"
    assert rows[1]["status"] == "FAIL"
    assert failures == ["bigger: epochs, best.pt, validation mAP50-95, imgsz, batch, dataset yaml"]
