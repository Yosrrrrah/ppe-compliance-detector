import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

pytest.importorskip("mlflow")
pytest.importorskip("torch")
pytest.importorskip("ultralytics")

from src.models import train  # noqa: E402


def test_training_model_source_uses_last_checkpoint_for_resume(tmp_path: Path) -> None:
    run_dir = tmp_path / "models" / "baseline"
    checkpoint = run_dir / "weights" / "last.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"checkpoint")

    assert train._training_model_source("yolov8n.pt", run_dir, resume=True) == str(checkpoint)


def test_resume_requires_last_checkpoint(tmp_path: Path) -> None:
    run_dir = tmp_path / "models" / "baseline"

    with pytest.raises(FileNotFoundError, match="Cannot resume baseline"):
        train._training_model_source("yolov8n.pt", run_dir, resume=True)


def test_non_resume_uses_configured_pretrained_checkpoint(tmp_path: Path) -> None:
    assert train._training_model_source("yolo11s.pt", tmp_path, resume=False) == "yolo11s.pt"


def test_model_name_comes_from_configured_architecture() -> None:
    assert train._configured_model_name({"model": "yolo11s.pt"}) == "yolo11s"


def test_cpu_warning_is_printed_only_for_long_training(capsys: pytest.CaptureFixture) -> None:
    train._warn_if_cpu_training("cpu", epochs=100)
    assert "Use a GPU for real training." in capsys.readouterr().out

    train._warn_if_cpu_training("cpu", epochs=5)
    train._warn_if_cpu_training("0", epochs=100)
    assert capsys.readouterr().out == ""


def test_cli_accepts_resume_and_forwards_it(monkeypatch: pytest.MonkeyPatch) -> None:
    train_mock = Mock()
    monkeypatch.setattr(train, "train", train_mock)
    monkeypatch.setattr(sys, "argv", ["train", "--name", "baseline", "--resume"])

    train.main()

    train_mock.assert_called_once_with("baseline", {}, resume=True, smoke=False)


def test_cli_accepts_smoke_option(monkeypatch: pytest.MonkeyPatch) -> None:
    train_mock = Mock()
    monkeypatch.setattr(train, "train", train_mock)
    monkeypatch.setattr(sys, "argv", ["train", "--name", "baseline", "--smoke"])

    train.main()

    train_mock.assert_called_once_with("baseline", {}, resume=False, smoke=True)
