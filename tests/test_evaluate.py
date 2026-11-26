"""Unit tests for evaluation metrics and production variant selection."""

import numpy as np
import pytest

pytest.importorskip("mlflow")
pytest.importorskip("onnxconverter_common")
pytest.importorskip("ultralytics")

import cv2  # noqa: E402
import yaml  # noqa: E402
from src.models.evaluate import (  # noqa: E402
    _CalibrationReader,
    _average_precision,
    _box_iou,
    _choose_production_variant,
    _image_error_score,
    _preprocess_bgr_image,
    _variant_decisions,
)


def test_preprocess_bgr_image_matches_rgb_serving_input() -> None:
    """Convert OpenCV BGR pixels to the RGB channel order used by serving."""
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    image[:] = (10, 20, 30)

    tensor, _, _ = _preprocess_bgr_image(image, image_size=32)

    np.testing.assert_allclose(tensor[0, :, 0, 0], np.array([30, 20, 10]) / 255.0)


def test_calibration_reader_loads_selected_images_lazily(tmp_path) -> None:
    """Calibration retains selected paths and loads one tensor per reader call."""
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    image_path = image_dir / "sample.jpg"
    assert cv2.imwrite(str(image_path), np.zeros((16, 24, 3), dtype=np.uint8))
    dataset_path = tmp_path / "dataset.yaml"
    dataset_path.write_text(
        yaml.safe_dump({"path": str(tmp_path), "train": "images"}),
        encoding="utf-8",
    )

    reader = _CalibrationReader(dataset_path, image_size=32, count=1, seed=42)

    assert reader.index == 0
    assert reader.samples == [image_path]
    assert reader.get_next()["images"].shape == (1, 3, 32, 32)
    assert reader.index == 1
    assert reader.get_next() is None


def test_box_iou_and_image_error_score_match_classes() -> None:
    """Image recall matching uses class IDs and one-to-one IoU matches."""
    truth = [
        {"class_id": 0, "box": [0.0, 0.0, 10.0, 10.0]},
        {"class_id": 1, "box": [20.0, 20.0, 30.0, 30.0]},
    ]
    predictions = [
        {"class_id": 0, "box": [0.0, 0.0, 10.0, 10.0], "confidence": 0.9},
        {"class_id": 0, "box": [0.0, 0.0, 10.0, 10.0], "confidence": 0.8},
    ]

    assert _box_iou(np.asarray(truth[0]["box"]), np.asarray(predictions[0]["box"])) == 1.0
    assert _image_error_score(truth, predictions) == (0.5, 1)


def test_interpolated_ap_is_one_for_perfect_ranked_predictions() -> None:
    """The AP integrator reports full AP for perfectly ranked matches."""
    ap, recall, precision = _average_precision(
        np.asarray([1.0, 1.0]),
        np.asarray([0.0, 0.0]),
        target_count=2,
    )

    assert ap == 1.0
    assert recall == 1.0
    assert precision == 1.0


def test_variant_selection_requires_five_percent_speed_gain() -> None:
    """A sufficiently faster eligible CPU artifact wins; CUDA is never selected."""
    rows = [
        {"variant": "fp32", "provider": "cpu", "mAP50_95": 0.8, "latency_p50_ms": 10.0},
        {"variant": "fp16", "provider": "cpu", "mAP50_95": 0.79, "latency_p50_ms": 7.0},
        {"variant": "int8", "provider": "cpu", "mAP50_95": 0.78, "latency_p50_ms": 4.0},
        {"variant": "int8", "provider": "cuda", "mAP50_95": 0.8, "latency_p50_ms": 1.0},
    ]

    assert _choose_production_variant(rows) == "fp16"


def test_variant_decisions_explain_accuracy_rejection_and_latency_choice() -> None:
    rows = [
        {"variant": "fp32", "provider": "cpu", "mAP50_95": 0.8, "latency_p50_ms": 10.0},
        {"variant": "fp16", "provider": "cpu", "mAP50_95": 0.79, "latency_p50_ms": 12.0},
        {"variant": "int8", "provider": "cpu", "mAP50_95": 0.78, "latency_p50_ms": 4.0},
    ]

    selected, decisions = _variant_decisions(rows)

    assert selected == "fp32"
    assert "eligible, but p50 latency" in decisions["fp16"]
    assert "drop 0.020000 exceeds the 0.0150 maximum" in decisions["int8"]


def test_variant_selection_prefers_smaller_file_when_speed_gain_is_under_five_percent() -> None:
    rows = [
        {
            "variant": "fp32",
            "provider": "cpu",
            "mAP50_95": 0.8,
            "file_size_mb": 30,
            "latency_p50_ms": 100,
        },
        {
            "variant": "fp16",
            "provider": "cpu",
            "mAP50_95": 0.8,
            "file_size_mb": 50,
            "latency_p50_ms": 97,
        },
    ]

    assert _choose_production_variant(rows) == "fp32"


def test_variant_selection_uses_speed_when_gain_reaches_five_percent() -> None:
    rows = [
        {
            "variant": "fp32",
            "provider": "cpu",
            "mAP50_95": 0.8,
            "file_size_mb": 20,
            "latency_p50_ms": 100,
        },
        {
            "variant": "fp16",
            "provider": "cpu",
            "mAP50_95": 0.8,
            "file_size_mb": 30,
            "latency_p50_ms": 95,
        },
    ]

    assert _choose_production_variant(rows) == "fp16"
