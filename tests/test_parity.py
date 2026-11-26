import pytest

from scripts.check_parity import (
    _iou,
    _match_detections,
    _match_rate,
    validate_fp32_benchmark_parity,
)


def test_detection_matching_requires_same_class_and_over_half_iou() -> None:
    yolo = [
        {"class_id": 1, "box": [0.0, 0.0, 10.0, 10.0]},
        {"class_id": 2, "box": [0.0, 0.0, 10.0, 10.0]},
    ]
    backend = [
        {"class_id": 1, "box": [1.0, 1.0, 11.0, 11.0]},
        {"class_id": 2, "box": [8.0, 8.0, 18.0, 18.0]},
    ]

    matched, mean_iou = _match_detections(yolo, backend)

    assert matched == 1
    assert mean_iou == _iou(yolo[0]["box"], backend[0]["box"])


def test_detection_matching_does_not_double_match_a_box() -> None:
    first = [{"class_id": 0, "box": [0.0, 0.0, 10.0, 10.0]}]
    second = [
        {"class_id": 0, "box": [0.0, 0.0, 10.0, 10.0]},
        {"class_id": 0, "box": [1.0, 1.0, 9.0, 9.0]},
    ]

    matched, mean_iou = _match_detections(first, second)

    assert matched == 1
    assert mean_iou > 0.5


def test_match_rate_uses_larger_result_set_and_empty_sets_match() -> None:
    assert _match_rate(2, 2, 4) == 0.5
    assert _match_rate(0, 0, 0) == 1.0


def test_fp32_benchmark_parity_requires_agreement_within_one_point() -> None:
    assert validate_fp32_benchmark_parity(0.55, 0.56) == pytest.approx(0.01)

    with pytest.raises(RuntimeError, match="exceeding 0.0100"):
        validate_fp32_benchmark_parity(0.55, 0.561)
