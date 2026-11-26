import csv
from pathlib import Path
from unittest.mock import Mock

import pytest

pytest.importorskip("mlflow")
pytest.importorskip("onnxconverter_common")
pytest.importorskip("ultralytics")

from src.models import evaluate  # noqa: E402


def _write_params(root: Path, epochs: int = 100) -> None:
    (root / "params.yaml").write_text(
        f"baseline:\n  epochs: {epochs}\n" "export:\n  imgsz: 640\n  runs:\n    - baseline\n",
        encoding="utf-8",
    )


def _write_results(root: Path, row_count: int) -> None:
    results_path = root / "models" / "baseline" / "results.csv"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with results_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("epoch", "metrics/mAP50-95(B)"))
        for epoch in range(1, row_count + 1):
            writer.writerow((epoch, 0.1))


def test_training_guard_rejects_fewer_than_half_configured_epochs(tmp_path: Path) -> None:
    _write_results(tmp_path, 49)
    config = {"baseline": {"epochs": 100}}

    with pytest.raises(
        RuntimeError,
        match=(
            r"This looks like a smoke-test run "
            r"\(49 of 100 epochs\)\. Retrain with the full params\.yaml settings\."
        ),
    ):
        evaluate._check_training_epochs("baseline", config, tmp_path / "models")


def test_training_guard_accepts_exactly_half_configured_epochs(tmp_path: Path) -> None:
    _write_results(tmp_path, 50)
    config = {"baseline": {"epochs": 100}}

    assert evaluate._check_training_epochs("baseline", config, tmp_path / "models") == (
        50,
        100,
    )


def test_training_guard_rejects_missing_results_with_zero_count(tmp_path: Path) -> None:
    config = {"baseline": {"epochs": 100}}

    with pytest.raises(RuntimeError, match=r"\(0 of 100 epochs\)"):
        evaluate._check_training_epochs("baseline", config, tmp_path / "models")


def test_force_overrides_missing_or_short_training_results(tmp_path: Path) -> None:
    config = {"baseline": {"epochs": 100}}

    assert evaluate._check_training_epochs(
        "baseline",
        config,
        tmp_path / "models",
        force=True,
    ) == (0, 100)

    _write_results(tmp_path, 1)
    assert evaluate._check_training_epochs(
        "baseline",
        config,
        tmp_path / "models",
        force=True,
    ) == (1, 100)


def test_test_map_guard_rejects_values_below_point_zero_five() -> None:
    with pytest.raises(RuntimeError, match=r"below the minimum 0\.05"):
        evaluate._check_test_map50_95({"mAP50_95": 0.0499})


def test_test_map_guard_accepts_threshold_and_force_override() -> None:
    assert evaluate._check_test_map50_95({"mAP50_95": 0.05}) == 0.05
    assert evaluate._check_test_map50_95({"mAP50_95": 0.01}, force=True) == 0.01


def test_test_map_guard_requires_a_computed_metric() -> None:
    with pytest.raises(ValueError, match="do not contain mAP50_95"):
        evaluate._check_test_map50_95({})


def test_metadata_uses_configured_architecture_and_training_provenance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(evaluate, "ROOT", tmp_path)
    (tmp_path / "VERSION").write_text("2.0.0", encoding="utf-8")
    production_dir = tmp_path / "models" / "production"
    production_dir.mkdir(parents=True)

    metadata = evaluate._write_metadata(
        production_dir,
        "tuned_aug",
        {"model": "yolo11s.pt"},
        trained_epochs=75,
        imgsz=640,
        variant="fp16",
        metrics={"mAP50_95": 0.6},
    )

    assert metadata["architecture"] == "yolo11s"
    assert metadata["run_name"] == "tuned_aug"
    assert metadata["trained_epochs"] == 75
    assert metadata["imgsz"] == 640
    assert metadata["trained_on"] == {
        "dataset": "Ultralytics Construction-PPE",
        "license": "CC BY 4.0",
    }
    saved_metadata = (production_dir / "metadata.json").read_text(encoding="utf-8")
    assert '"architecture": "yolo11s"' in saved_metadata


def test_smoke_abort_does_not_create_production_or_stage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _write_params(tmp_path)
    _write_results(tmp_path, 1)
    monkeypatch.setattr(evaluate, "ROOT", tmp_path)

    with pytest.raises(RuntimeError, match=r"This looks like a smoke-test run"):
        evaluate.evaluate_and_export("baseline")

    assert not (tmp_path / "models" / "production").exists()
    assert not (tmp_path / "models" / "production_staging").exists()


def test_unlisted_run_is_not_evaluated(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _write_params(tmp_path)
    monkeypatch.setattr(evaluate, "ROOT", tmp_path)

    with pytest.raises(ValueError, match="not listed in params.yaml export.runs"):
        evaluate.evaluate_and_export("rare_boost")


def test_evaluator_rejects_a_run_that_lost_on_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / "params.yaml").write_text(
        "baseline:\n  epochs: 100\n"
        "bigger:\n  epochs: 100\n"
        "export:\n  imgsz: 640\n  runs: [baseline, bigger]\n",
        encoding="utf-8",
    )
    _write_results(tmp_path, 100)
    bigger_results = tmp_path / "models" / "bigger" / "results.csv"
    bigger_results.parent.mkdir(parents=True, exist_ok=True)
    bigger_results.write_text(
        "epoch,metrics/mAP50-95(B)\n1,0.6\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(evaluate, "ROOT", tmp_path)

    with pytest.raises(ValueError, match="validation-selected run 'bigger'"):
        evaluate.evaluate_and_export("baseline")


def test_low_validation_map_abort_does_not_write_production_or_export(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _write_params(tmp_path)
    _write_results(tmp_path, 100)
    dataset_path = tmp_path / "data" / "processed" / "dataset.yaml"
    dataset_path.parent.mkdir(parents=True)
    dataset_path.write_text("path: .\ntrain: images/train\nval: images/val\ntest: images/test\n")
    weights = tmp_path / "models" / "baseline" / "weights" / "best.pt"
    weights.parent.mkdir(parents=True, exist_ok=True)
    weights.write_bytes(b"test checkpoint placeholder")
    monkeypatch.setattr(evaluate, "ROOT", tmp_path)
    monkeypatch.setattr(evaluate, "_validation_paths", lambda: [tmp_path / "val.jpg"])
    monkeypatch.setattr(
        evaluate,
        "_evaluate_pt_model",
        lambda *args, **kwargs: (
            {"precision": 0.1, "recall": 0.1, "mAP50": 0.1, "mAP50_95": 0.049},
            {},
            object(),
            object(),
        ),
    )
    write_reports = Mock()
    export_variants = Mock()
    monkeypatch.setattr(evaluate, "_write_split_reports", write_reports)
    monkeypatch.setattr(evaluate, "_export_variants", export_variants)
    production = tmp_path / "models" / "production"
    production.mkdir(parents=True)
    existing_model = production / "model.onnx"
    existing_model.write_bytes(b"existing production model")

    with pytest.raises(RuntimeError, match=r"Validation mAP50-95 .* below the minimum 0\.05"):
        evaluate.evaluate_and_export("baseline")

    assert existing_model.read_bytes() == b"existing production model"
    write_reports.assert_not_called()
    export_variants.assert_not_called()
