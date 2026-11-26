"""Tests for Construction-PPE dataset preparation."""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

pytest.importorskip("imagehash")
pytest.importorskip("matplotlib")
pytest.importorskip("PIL")

from src.data.dataset import prepare_dataset  # noqa: E402


def _write_image(path: Path, seed: int) -> np.ndarray:
    """Create and write a deterministic synthetic color image."""
    rng = np.random.default_rng(seed)
    image = rng.integers(0, 256, size=(31 + seed % 9, 47 + seed % 11, 3), dtype=np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(path), image)
    return image


def _write_label(path: Path, class_id: int) -> None:
    """Write one valid YOLO annotation row."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"{class_id} 0.5 0.5 0.2 0.2\n", encoding="utf-8")


def _make_fixture_dataset(root: Path) -> tuple[Path, Path, Path]:
    """Create source splits, project parameters, and a cross-split duplicate."""
    raw_dir = root / "data" / "raw"
    train_images = raw_dir / "construction-ppe" / "images" / "train"
    train_labels = raw_dir / "construction-ppe" / "labels" / "train"
    val_images = raw_dir / "construction-ppe" / "images" / "val"
    val_labels = raw_dir / "construction-ppe" / "labels" / "val"

    source_images = {}
    for index in range(12):
        name = f"train_{index:02}.jpg"
        image_path = train_images / name
        source_images[name] = _write_image(image_path, index)
        _write_label(train_labels / f"{Path(name).stem}.txt", index % 12)

    duplicate_name = "train_duplicate.jpg"
    duplicate_path = train_images / duplicate_name
    cv2.imwrite(str(duplicate_path), source_images["train_00.jpg"])
    _write_label(train_labels / "train_duplicate.txt", 7)

    for index in range(3):
        name = f"val_{index:02}.jpg"
        image_path = val_images / name
        image = (
            source_images["train_00.jpg"] if index == 0 else _write_image(image_path, index + 100)
        )
        if index == 0:
            image_path.parent.mkdir(parents=True, exist_ok=True)
            assert cv2.imwrite(str(image_path), image)
        _write_label(val_labels / f"{Path(name).stem}.txt", (index + 4) % 12)

    params_path = root / "params.yaml"
    params_path.write_text(
        yaml.safe_dump(
            {
                "data": {
                    "seed": 42,
                    "test_size": 3,
                    "max_side": 64,
                    "phash_threshold": 0,
                },
                "rare_boost": {"oversample_factor": 3},
            }
        ),
        encoding="utf-8",
    )
    return raw_dir, root / "data" / "processed", params_path


def test_prepare_creates_consistent_exact_splits_and_resizes(tmp_path: Path) -> None:
    """Preparation removes a validation duplicate and writes coherent split files."""
    raw_dir, out_dir, params_path = _make_fixture_dataset(tmp_path)
    original_sizes = {
        path.name: cv2.imread(str(path)).shape[:2]
        for path in (raw_dir / "construction-ppe" / "images").rglob("*.jpg")
    }
    summary = prepare_dataset(raw_dir, out_dir, params_path)

    split_names = {}
    for split in ("train", "val", "test"):
        images_dir = out_dir / "images" / split
        labels_dir = out_dir / "labels" / split
        image_paths = list(images_dir.glob("*.jpg"))
        label_stems = {path.stem for path in labels_dir.glob("*.txt")}
        assert {path.stem for path in image_paths} == label_stems
        split_names[split] = {path.name for path in image_paths}
        for image_path in image_paths:
            image = cv2.imread(str(image_path))
            height, width = image.shape[:2]
            original_height, original_width = original_sizes[image_path.name]
            assert max(height, width) == 64
            assert abs(width / height - (original_width / original_height)) < 0.05

    assert not split_names["train"] & split_names["val"]
    assert not split_names["train"] & split_names["test"]
    assert not split_names["val"] & split_names["test"]
    assert len(split_names["test"]) == 3
    assert "train_duplicate.jpg" not in split_names["train"]
    assert summary["images_per_split"] == {
        "train": 8,
        "val": 3,
        "test": 3,
    }

    config = yaml.safe_load((out_dir / "dataset.yaml").read_text(encoding="utf-8"))
    assert config["path"] == "data/processed"
    assert config["nc"] == 12
    assert config["train"] == "images/train"
    assert all(not Path(config[key]).is_absolute() for key in ("train", "val", "test"))
    oversampled = yaml.safe_load((out_dir / "dataset_oversampled.yaml").read_text(encoding="utf-8"))
    assert oversampled["train"] == "train_oversampled.txt"
    duplicate_report = json.loads(
        (tmp_path / "reports" / "duplicates.json").read_text(encoding="utf-8")
    )
    assert duplicate_report["train_images_removed"] == [
        "train_00.jpg",
        "train_duplicate.jpg",
    ]
