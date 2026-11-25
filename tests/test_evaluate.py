"""Unit tests for evaluation metrics and production variant selection."""

import numpy as np

from src.models.evaluate import (
    _average_precision,
    _box_iou,
    _choose_production_variant,
    _image_error_score,
)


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


def test_variant_selection_obeys_accuracy_drop_and_cpu_serving() -> None:
    """The fastest eligible CPU artifact wins; CUDA measurements are not selected."""
    rows = [
        {"variant": "fp32", "provider": "cpu", "mAP50_95": 0.8, "latency_p50_ms": 10.0},
        {"variant": "fp16", "provider": "cpu", "mAP50_95": 0.79, "latency_p50_ms": 7.0},
        {"variant": "int8", "provider": "cpu", "mAP50_95": 0.78, "latency_p50_ms": 4.0},
        {"variant": "int8", "provider": "cuda", "mAP50_95": 0.8, "latency_p50_ms": 1.0},
    ]

    assert _choose_production_variant(rows) == "fp16"
