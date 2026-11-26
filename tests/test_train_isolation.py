from pathlib import Path
from unittest.mock import Mock

import pytest
import yaml

pytest.importorskip("mlflow")
pytest.importorskip("torch")
pytest.importorskip("ultralytics")

from src.models import evaluate, train  # noqa: E402


def _write_dataset(root: Path) -> Path:
    """Create a small directory-backed dataset for smoke path tests."""
    for split, count in (("train", 3), ("val", 2)):
        image_dir = root / "data" / "processed" / "images" / split
        label_dir = root / "data" / "processed" / "labels" / split
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)
        for index in range(count):
            image_name = f"{split}-{index}.jpg"
            (image_dir / image_name).write_bytes(b"image")
            (label_dir / f"{Path(image_name).stem}.txt").write_text(
                "0 0.5 0.5 0.2 0.2\n",
                encoding="utf-8",
            )
    dataset_yaml = root / "data" / "processed" / "dataset.yaml"
    dataset_yaml.write_text(
        yaml.safe_dump(
            {
                "path": "data/processed",
                "train": "images/train",
                "val": "images/val",
                "test": "images/val",
                "nc": 1,
                "names": ["helmet"],
            }
        ),
        encoding="utf-8",
    )
    return dataset_yaml


@pytest.mark.parametrize(
    ("params", "requested", "expected"),
    [
        ({"epochs": 4, "imgsz": 640}, False, True),
        ({"epochs": 5, "imgsz": 319}, False, True),
        ({"epochs": 5, "imgsz": 320}, False, False),
        ({"epochs": 100, "imgsz": 640}, True, True),
    ],
)
def test_smoke_run_detection(
    params: dict[str, int],
    requested: bool,
    expected: bool,
) -> None:
    assert train._is_smoke_run(params, requested) is expected


def test_smoke_dataset_is_copied_under_smoke_run_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(train, "ROOT", tmp_path)
    source_yaml = _write_dataset(tmp_path)
    run_dir = train._training_run_dir("baseline", smoke=True)

    smoke_yaml = train._build_smoke_dataset_yaml(source_yaml, run_dir)
    config = yaml.safe_load(smoke_yaml.read_text(encoding="utf-8"))

    assert smoke_yaml == tmp_path / "models" / "_smoke" / "baseline" / "dataset.yaml"
    assert config["path"] == "models/_smoke/baseline/data"
    assert len(list((run_dir / "data" / "images" / "train").glob("*.jpg"))) == 3
    assert len(list((run_dir / "data" / "images" / "val").glob("*.jpg"))) == 2
    assert ".tmp_smoke" not in smoke_yaml.read_text(encoding="utf-8")


def test_full_training_accepts_only_prepared_dataset_yamls(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(train, "ROOT", tmp_path)
    accepted = tmp_path / "data" / "processed" / "dataset.yaml"
    accepted.parent.mkdir(parents=True)
    accepted.write_text("names: []\n", encoding="utf-8")
    assert train._validate_full_training_dataset(Path("data/processed/dataset.yaml")) == accepted

    with pytest.raises(ValueError, match="Full training requires"):
        train._validate_full_training_dataset(tmp_path / "custom.yaml")


def test_training_wrapper_tees_output_and_selects_smoke_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture,
) -> None:
    monkeypatch.setattr(train, "ROOT", tmp_path)
    (tmp_path / "params.yaml").write_text(
        "data:\n  seed: 42\nbaseline:\n  model: yolov8n.pt\n  epochs: 1\n  imgsz: 640\n",
        encoding="utf-8",
    )
    train_mock = Mock(return_value={"mAP50_95": 0.0})
    monkeypatch.setattr(train, "_train", train_mock)

    with train._tee_training_output(tmp_path / "models" / "_smoke" / "baseline" / "train.log"):
        print("captured training message")

    captured = capsys.readouterr()
    assert "captured training message" in captured.out
    assert "captured training message" in (
        tmp_path / "models" / "_smoke" / "baseline" / "train.log"
    ).read_text(encoding="utf-8")

    train.train("baseline")
    train_mock.assert_called_once_with("baseline", None, resume=False, smoke=True)
    assert (tmp_path / "models" / "_smoke" / "baseline" / "train.log").is_file()


def test_evaluation_refuses_smoke_run_directories(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="Evaluation refuses runs under models/_smoke"):
        evaluate._reject_smoke_run("_smoke/baseline", tmp_path / "models")

    evaluate._reject_smoke_run("baseline", tmp_path / "models")


def test_evaluate_command_rejects_smoke_run_before_evaluation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / "params.yaml").write_text("baseline:\n  epochs: 100\n", encoding="utf-8")
    monkeypatch.setattr(evaluate, "ROOT", tmp_path)

    with pytest.raises(RuntimeError, match="Evaluation refuses runs under models/_smoke"):
        evaluate.evaluate_and_export("_smoke/baseline")
