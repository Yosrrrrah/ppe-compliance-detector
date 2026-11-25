"""Drawing helpers for detector output and side-by-side error inspection."""

from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np

Detection = dict[str, Any]
ColorMap = dict[int, tuple[int, int, int]]


def draw_boxes(
    image: np.ndarray,
    detections: Iterable[Detection],
    class_colors: ColorMap,
) -> np.ndarray:
    """Return a copy of an image annotated with boxes, classes, and confidence."""
    annotated = image.copy()
    for detection in detections:
        x1, y1, x2, y2 = (int(round(value)) for value in detection["box"])
        class_id = int(detection["class_id"])
        class_name = str(detection.get("class_name", class_id))
        confidence = float(detection.get("confidence", 0.0))
        color = class_colors.get(class_id, (0, 180, 0))
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            annotated,
            f"{class_name} {confidence:.2f}",
            (x1, max(y1 - 8, 0)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
        )
    return annotated


def side_by_side(
    ground_truth_image: np.ndarray,
    prediction_image: np.ndarray,
    labels: tuple[str, str] = ("Ground truth", "Prediction"),
) -> np.ndarray:
    """Join annotated images horizontally with a labeled header."""
    if ground_truth_image.shape[0] != prediction_image.shape[0]:
        target_height = min(ground_truth_image.shape[0], prediction_image.shape[0])
        first_width = round(
            ground_truth_image.shape[1] * target_height / ground_truth_image.shape[0]
        )
        second_width = round(prediction_image.shape[1] * target_height / prediction_image.shape[0])
        ground_truth_image = cv2.resize(
            ground_truth_image, (first_width, target_height), interpolation=cv2.INTER_AREA
        )
        prediction_image = cv2.resize(
            prediction_image, (second_width, target_height), interpolation=cv2.INTER_AREA
        )
    combined = np.concatenate((ground_truth_image, prediction_image), axis=1)
    header = np.zeros((32, combined.shape[1], 3), dtype=combined.dtype)
    cv2.putText(header, labels[0], (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1)
    cv2.putText(
        header,
        labels[1],
        (ground_truth_image.shape[1] + 10, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        1,
    )
    return np.concatenate((header, combined), axis=0)


def save_side_by_side(
    path: Path,
    ground_truth_image: np.ndarray,
    ground_truth: Iterable[Detection],
    predictions: Iterable[Detection],
    class_colors: ColorMap,
) -> None:
    """Save annotated ground-truth and prediction views to one image."""
    first = draw_boxes(ground_truth_image, ground_truth, class_colors)
    second = draw_boxes(ground_truth_image, predictions, class_colors)
    combined = side_by_side(first, second)
    path.parent.mkdir(parents=True, exist_ok=True)
    success, encoded = cv2.imencode(path.suffix or ".jpg", combined)
    if not success:
        raise ValueError(f"Could not encode side-by-side image: {path}")
    encoded.tofile(path)
