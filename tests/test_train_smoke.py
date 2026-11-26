"""Opt-in YOLO training smoke test using a small prepared-data subset."""

import json
import shutil
import urllib.error
import urllib.request
from pathlib import Path

import pytest
import yaml

pytest.importorskip("mlflow")
pytest.importorskip("torch")
pytest.importorskip("ultralytics")

from ultralytics.utils import ASSETS_URL  # noqa: E402

from src.data.dataset import _ssl_context  # noqa: E402
from src.models import train as train_module  # noqa: E402
from src.models.architecture import CLASS_NAMES  # noqa: E402

pytestmark = pytest.mark.slow


def _require_weights_network() -> None:
    """Skip only when the public pretrained checkpoint cannot be reached."""
    local_weight = (
        Path("weights") / "yolov8n.pt" if (Path("weights") / "yolov8n.pt").is_file() else None
    )
    if local_weight is not None:
        return
    request = urllib.request.Request(
        f"{ASSETS_URL}/yolov8n.pt",
        method="HEAD",
        headers={"User-Agent": "PPE-Compliance-Detector-tests"},
    )
    try:
        with urllib.request.urlopen(request, context=_ssl_context(), timeout=20) as response:
            if response.status != 200:
                pytest.skip("YOLOv8n pretrained weights are unavailable")
    except (urllib.error.URLError, TimeoutError) as error:
        pytest.skip(f"Cannot reach the YOLOv8n weights: {error}")


def _make_tiny_dataset(source: Path, destination: Path) -> Path:
    """Copy twenty train images and four validation images into an isolated fixture."""
    for split, limit in (("train", 20), ("val", 4)):
        source_images = source / "images" / split
        source_labels = source / "labels" / split
        for image_path in sorted(source_images.iterdir())[:limit]:
            image_target = destination / "images" / split / image_path.name
            label_target = destination / "labels" / split / f"{image_path.stem}.txt"
            image_target.parent.mkdir(parents=True, exist_ok=True)
            label_target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(image_path, image_target)
            label_path = source_labels / label_target.name
            if label_path.exists():
                shutil.copy2(label_path, label_target)
            else:
                label_target.write_text("", encoding="utf-8")

    config = {
        "path": str(destination.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/val",
        "nc": 12,
        "names": list(CLASS_NAMES),
    }
    dataset_path = destination / "dataset.yaml"
    dataset_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return dataset_path


def test_yolo_training_writes_validation_metrics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A one-epoch, 20-image CPU run completes and writes DVC metrics."""
    _require_weights_network()
    processed_data = Path("data/processed").resolve()
    if not (processed_data / "images" / "train").is_dir():
        pytest.skip("Run the dataset download and prepare stages before this smoke test")

    dataset_path = _make_tiny_dataset(processed_data, tmp_path / "data" / "processed")
    (tmp_path / "data" / "processed" / "dataset.yaml").write_text(
        (dataset_path).read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    (tmp_path / "reports").mkdir()
    (tmp_path / "reports" / "data_summary.json").write_text(
        json.dumps(
            {
                "images_per_split": {"train": 20, "val": 4, "test": 0},
                "boxes_per_split": {"train": 20, "val": 4, "test": 0},
                "duplicates_removed": 0,
                "seed": 42,
            }
        ),
        encoding="utf-8",
    )
    params = {
        "data": {"seed": 42},
        "baseline": {
            "model": "yolov8n.pt",
            "epochs": 1,
            "imgsz": 160,
            "batch": 4,
            "patience": 1,
            "workers": 0,
        },
    }
    (tmp_path / "params.yaml").write_text(yaml.safe_dump(params, sort_keys=False), encoding="utf-8")
    monkeypatch.setattr(train_module, "ROOT", tmp_path)
    monkeypatch.setenv(
        "MLFLOW_TRACKING_URI",
        f"file:///{tmp_path.as_posix().lstrip('/')}/mlruns",
    )
    monkeypatch.setenv(
        "PARAMS_OVERRIDE",
        json.dumps({"data": str(dataset_path), "epochs": 1, "imgsz": 160}),
    )

    metrics = train_module.train("baseline")
    metrics_path = tmp_path / "metrics" / "_smoke" / "baseline.json"
    smoke_run_dir = tmp_path / "models" / "_smoke" / "baseline"
    assert metrics_path.is_file()
    assert (smoke_run_dir / "dataset.yaml").is_file()
    assert (smoke_run_dir / "train.log").is_file()
    assert not (tmp_path / "models" / "baseline").exists()
    assert ".tmp_smoke" not in (smoke_run_dir / "dataset.yaml").read_text(encoding="utf-8")
    assert {"mAP50", "mAP50_95", "precision", "recall"} <= metrics.keys()
    assert json.loads(metrics_path.read_text(encoding="utf-8")) == metrics
