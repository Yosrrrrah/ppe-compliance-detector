"""Model-free unit tests for PPE ONNX preprocessing and compliance."""

import numpy as np

from backend.app.inference import (
    compliance,
    letterbox,
    postprocess,
    preprocess,
)
from backend.app.schemas import Box, Detection

CLASS_NAMES = [
    "helmet",
    "gloves",
    "vest",
    "boots",
    "goggles",
    "Person",
    "no_helmet",
    "no_goggle",
    "no_gloves",
    "no_boots",
    "forklift",
    "no_vest",
]
VIOLATIONS = [6, 7, 8, 9, 11]


def _detection(class_id: int, x1: float, y1: float, x2: float, y2: float, confidence: float = 0.9):
    """Create a detection for compliance tests."""
    return Detection(
        class_id=class_id,
        class_name=CLASS_NAMES[class_id],
        confidence=confidence,
        bbox=Box(x1=x1, y1=y1, x2=x2, y2=y2),
    )


def test_letterbox_preserves_shape_ratio_and_padding() -> None:
    """Letterboxing is square and pads the short dimensions evenly."""
    image = np.zeros((100, 200, 3), dtype=np.uint8)
    padded, ratio, left, top = letterbox(image, 640)

    assert padded.shape == (640, 640, 3)
    assert ratio == 640 / 200
    assert left == 0.0
    assert top == (640 - 320) / 2
    assert np.all(padded[:160] == 114)
    assert np.all(padded[-160:] == 114)


def test_preprocess_returns_rgb_normalized_chw_tensor() -> None:
    """Preprocessing produces normalized RGB CHW data in a batch."""
    image = np.full((100, 200, 3), 255, dtype=np.uint8)
    tensor, ratio, left, top = preprocess(image, 640)

    assert tensor.shape == (1, 3, 640, 640)
    assert tensor.dtype == np.float32
    assert tensor.min() >= 0.0
    assert tensor.max() <= 1.0
    assert ratio == 3.2
    assert left == 0.0
    assert top == 160.0


def test_nms_removes_overlap_but_keeps_other_classes() -> None:
    """Class-wise NMS removes duplicate class 0 boxes, not class 1 boxes."""
    raw = np.zeros((1, 16, 3), dtype=np.float32)
    for prediction_index, (cx, cy, w, h, class_id) in enumerate(
        ((100, 100, 40, 40, 0), (105, 105, 40, 40, 0), (100, 100, 40, 40, 1))
    ):
        raw[0, :4, prediction_index] = (cx, cy, w, h)
        raw[0, 4 + class_id, prediction_index] = 0.9

    detections = postprocess(
        raw,
        ratio=1.0,
        left=0.0,
        top=0.0,
        width=200,
        height=200,
        class_names=CLASS_NAMES,
        conf=0.25,
        iou=0.45,
    )

    assert len(detections) == 2
    assert {detection.class_id for detection in detections} == {0, 1}


def test_coordinate_unletterbox_round_trip() -> None:
    """Decoded padded coordinates map back to original image bounds."""
    original = np.zeros((100, 200, 3), dtype=np.uint8)
    padded, ratio, left, top = letterbox(original, 640)
    padded_box = (50 * ratio + left, 50 * ratio + top, 150 * ratio + left, 80 * ratio + top)
    raw = np.zeros((1, 16, 1), dtype=np.float32)
    raw[0, :4, 0] = (
        (padded_box[0] + padded_box[2]) / 2,
        (padded_box[1] + padded_box[3]) / 2,
        padded_box[2] - padded_box[0],
        padded_box[3] - padded_box[1],
    )
    raw[0, 5, 0] = 0.9

    detections = postprocess(
        raw,
        ratio,
        left,
        top,
        200,
        100,
        CLASS_NAMES,
        conf=0.25,
        iou=0.45,
    )

    assert len(detections) == 1
    box = detections[0].bbox
    assert box.x1 == 50
    assert box.y1 == 50
    assert box.x2 == 150
    assert box.y2 == 80


def test_compliant_person() -> None:
    """A person without violation detections is compliant."""
    detections = [_detection(5, 10, 10, 100, 100)]
    result = compliance(detections, VIOLATIONS, 5)

    assert result.compliant
    assert result.persons == 1
    assert result.violations == []
    assert result.details[0].missing == []


def test_person_missing_helmet() -> None:
    """A no_helmet center inside a person marks helmet missing."""
    detections = [
        _detection(5, 10, 10, 100, 100),
        _detection(6, 40, 40, 60, 60),
    ]
    result = compliance(detections, VIOLATIONS, 5)

    assert not result.compliant
    assert result.violations == ["helmet"]
    assert result.details[0].missing == ["helmet"]


def test_violation_without_person() -> None:
    """Violation detections without persons produce a violation summary."""
    result = compliance([_detection(6, 10, 10, 20, 20)], VIOLATIONS, 5)

    assert not result.compliant
    assert result.persons == 0
    assert result.violations == ["helmet"]


def test_nothing_detected() -> None:
    """Empty detections are compliant with no persons."""
    result = compliance([], VIOLATIONS, 5)

    assert result.compliant
    assert result.persons == 0
    assert result.violations == []


def test_two_persons_only_one_violation() -> None:
    """One violation center is assigned only to its containing person."""
    detections = [
        _detection(5, 0, 0, 50, 50),
        _detection(5, 50, 0, 100, 50),
        _detection(6, 10, 10, 20, 20),
    ]
    result = compliance(detections, VIOLATIONS, 5)

    assert not result.compliant
    assert result.persons == 2
    assert result.details[0].missing == ["helmet"]
    assert result.details[1].missing == []


def test_violation_center_on_person_border_is_inside() -> None:
    """Border centers use inclusive containment."""
    detections = [
        _detection(5, 0, 0, 50, 50),
        _detection(11, 45, 20, 55, 30),
    ]
    result = compliance(detections, VIOLATIONS, 5)

    assert not result.compliant
    assert result.details[0].missing == ["vest"]
