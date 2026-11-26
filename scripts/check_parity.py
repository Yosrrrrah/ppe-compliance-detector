"""Compare exported ONNX detections with Ultralytics and verify model mAP parity."""

import csv
import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app.inference import Detector  # noqa: E402


def _iou(first: list[float], second: list[float]) -> float:
    """Compute intersection-over-union for two xyxy boxes."""
    x1 = max(first[0], second[0])
    y1 = max(first[1], second[1])
    x2 = min(first[2], second[2])
    y2 = min(first[3], second[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    first_area = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
    second_area = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
    return intersection / max(first_area + second_area - intersection, 1e-12)


def _match_detections(
    first: list[dict[str, Any]],
    second: list[dict[str, Any]],
    minimum_iou: float = 0.5,
) -> tuple[int, float]:
    """Greedily match boxes by class and IoU, returning count and mean IoU."""
    candidates = []
    for first_index, first_box in enumerate(first):
        for second_index, second_box in enumerate(second):
            if first_box["class_id"] != second_box["class_id"]:
                continue
            overlap = _iou(first_box["box"], second_box["box"])
            if overlap > minimum_iou:
                candidates.append((overlap, first_index, second_index))
    candidates.sort(reverse=True)

    matched_first = set()
    matched_second = set()
    overlaps = []
    for overlap, first_index, second_index in candidates:
        if first_index in matched_first or second_index in matched_second:
            continue
        matched_first.add(first_index)
        matched_second.add(second_index)
        overlaps.append(overlap)
    return len(overlaps), float(np.mean(overlaps)) if overlaps else 0.0


def _match_rate(matched: int, first_count: int, second_count: int) -> float:
    """Return matched coverage of the larger result set (empty sets agree fully)."""
    denominator = max(first_count, second_count)
    return matched / denominator if denominator else 1.0


def _ultralytics_detections(result: Any) -> list[dict[str, Any]]:
    """Convert Ultralytics prediction boxes into the parity evaluator's format."""
    boxes = result.boxes
    if boxes is None:
        return []
    detections = []
    for box in boxes:
        coordinates = box.xyxy[0].cpu().numpy().astype(float).tolist()
        detections.append(
            {
                "class_id": int(box.cls[0].item()),
                "confidence": float(box.conf[0].item()),
                "box": coordinates,
            }
        )
    return detections


def _map50_95(
    predictions: dict[Path, list[dict[str, Any]]],
    ground_truth: dict[Path, list[dict[str, Any]]],
    image_paths: list[Path],
) -> float:
    """Compute COCO-style mAP using the repository's AP and IoU helpers."""
    from src.models import evaluate

    class_aps: dict[int, list[float]] = {
        class_id: [] for class_id in range(len(evaluate.CLASS_NAMES))
    }
    for threshold in evaluate.IOU_THRESHOLDS:
        for class_id in range(len(evaluate.CLASS_NAMES)):
            targets_by_image = {
                image_path: [
                    np.asarray(target["box"], dtype=float)
                    for target in ground_truth[image_path]
                    if target["class_id"] == class_id
                ]
                for image_path in image_paths
            }
            target_count = sum(len(targets) for targets in targets_by_image.values())
            if not target_count:
                continue

            candidates = [
                (detection["confidence"], image_path, np.asarray(detection["box"], dtype=float))
                for image_path in image_paths
                for detection in predictions[image_path]
                if detection["class_id"] == class_id
            ]
            candidates.sort(key=lambda candidate: candidate[0], reverse=True)
            matched: dict[Path, set[int]] = {image_path: set() for image_path in image_paths}
            true_positive = np.zeros(len(candidates), dtype=np.float64)
            false_positive = np.zeros(len(candidates), dtype=np.float64)
            for prediction_index, (_, image_path, prediction_box) in enumerate(candidates):
                targets = targets_by_image[image_path]
                overlaps = [
                    (
                        evaluate._box_iou(prediction_box, target_box)
                        if target_index not in matched[image_path]
                        else -1.0
                    )
                    for target_index, target_box in enumerate(targets)
                ]
                if overlaps:
                    best_index = int(np.argmax(overlaps))
                    if overlaps[best_index] >= threshold:
                        matched[image_path].add(best_index)
                        true_positive[prediction_index] = 1.0
                        continue
                false_positive[prediction_index] = 1.0
            average_precision, _, _ = evaluate._average_precision(
                true_positive,
                false_positive,
                target_count,
            )
            class_aps[class_id].append(average_precision)
    return float(np.mean([score for scores in class_aps.values() for score in scores]))


def validate_fp32_benchmark_parity(
    benchmark_map: float,
    parity_map: float,
    tolerance: float = 0.01,
) -> float:
    """Require independent FP32 test mAP evaluations to agree within one point."""
    difference = abs(benchmark_map - parity_map)
    if difference - tolerance > 1e-12:
        raise RuntimeError(
            f"FP32 benchmark mAP50-95 {benchmark_map:.6f} differs from parity "
            f"ONNX mAP50-95 {parity_map:.6f} by {difference:.6f}, "
            f"exceeding {tolerance:.4f}"
        )
    return difference


def run_parity_check(production_dir: Path | None = None) -> dict[str, float]:
    """Compare staged FP32 inference on 30 images and mAP on the validation split."""
    from src.models import evaluate

    production_dir = production_dir or ROOT / "models" / "production"
    onnx_path = production_dir / "model_fp32.onnx"
    metadata_path = production_dir / "metadata.json"
    if not onnx_path.is_file() or not metadata_path.is_file():
        raise FileNotFoundError("Run staged export first; FP32 ONNX or metadata is missing")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    run_name = str(metadata["run_name"])
    best_weights = ROOT / "models" / run_name / "weights" / "best.pt"
    if not best_weights.is_file():
        raise FileNotFoundError(f"Training checkpoint not found: {best_weights}")

    validation_images = evaluate._validation_paths()
    if len(validation_images) < 30:
        raise ValueError(
            f"Parity check requires 30 validation images; found {len(validation_images)}"
        )
    config = evaluate._read_config()
    image_size = int(config["export"]["imgsz"])
    map_confidence = float(config["export"]["map_confidence"])
    map_nms_iou = float(config["export"]["map_nms_iou"])

    from ultralytics import YOLO

    onnx_detector = Detector(model_path=onnx_path, metadata_path=metadata_path)
    yolo_onnx = YOLO(str(onnx_path))
    yolo_model = YOLO(str(best_weights))
    parity_rows = []
    total_yolo = 0
    total_backend = 0
    total_matches = 0
    matched_ious = []

    for image_path in validation_images[:30]:
        image_bgr = cv2.imread(str(image_path))
        if image_bgr is None:
            raise ValueError(f"Could not read test image: {image_path}")
        yolo_results = yolo_onnx.predict(
            source=image_bgr,
            imgsz=image_size,
            conf=0.25,
            iou=0.45,
            verbose=False,
        )
        yolo_detections = _ultralytics_detections(yolo_results[0])
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        response = onnx_detector.predict(image_rgb, conf=0.25, iou=0.45)
        backend_detections = [
            {
                "class_id": detection.class_id,
                "confidence": detection.confidence,
                "box": [
                    detection.bbox.x1,
                    detection.bbox.y1,
                    detection.bbox.x2,
                    detection.bbox.y2,
                ],
            }
            for detection in response.detections
        ]
        matched_count, mean_iou = _match_detections(yolo_detections, backend_detections)
        total_yolo += len(yolo_detections)
        total_backend += len(backend_detections)
        total_matches += matched_count
        if matched_count:
            matched_ious.append(mean_iou)
        parity_rows.append(
            {
                "image": image_path.name,
                "ultralytics_onnx_detections": len(yolo_detections),
                "backend_detections": len(backend_detections),
                "matched_boxes": matched_count,
                "matched_percentage": _match_rate(
                    matched_count,
                    len(yolo_detections),
                    len(backend_detections),
                ),
                "mean_matched_iou": mean_iou,
                "pytorch_mAP50_95": "",
                "onnx_mAP50_95": "",
                "map_difference": "",
            }
        )

    match_rate = _match_rate(total_matches, total_yolo, total_backend)
    mean_iou = float(np.mean(matched_ious)) if matched_ious else 0.0
    full_ground_truth = {
        image_path: evaluate._read_ground_truth(image_path) for image_path in validation_images
    }
    pytorch_predictions = {}
    onnx_predictions = {}
    for image_path in validation_images:
        pytorch_result = yolo_model.predict(
            source=str(image_path),
            imgsz=image_size,
            conf=map_confidence,
            iou=map_nms_iou,
            verbose=False,
        )[0]
        pytorch_predictions[image_path] = _ultralytics_detections(pytorch_result)

        image_bgr = cv2.imread(str(image_path))
        if image_bgr is None:
            raise ValueError(f"Could not read test image: {image_path}")
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        backend_result = onnx_detector.predict(
            image_rgb,
            conf=map_confidence,
            iou=map_nms_iou,
        )
        onnx_predictions[image_path] = [
            {
                "class_id": detection.class_id,
                "confidence": detection.confidence,
                "box": [
                    detection.bbox.x1,
                    detection.bbox.y1,
                    detection.bbox.x2,
                    detection.bbox.y2,
                ],
            }
            for detection in backend_result.detections
        ]

    pytorch_map = _map50_95(pytorch_predictions, full_ground_truth, validation_images)
    onnx_map = _map50_95(onnx_predictions, full_ground_truth, validation_images)
    map_difference = abs(pytorch_map - onnx_map)
    parity_rows.append(
        {
            "image": "SUMMARY",
            "ultralytics_onnx_detections": total_yolo,
            "backend_detections": total_backend,
            "matched_boxes": total_matches,
            "matched_percentage": match_rate,
            "mean_matched_iou": mean_iou,
            "pytorch_mAP50_95": pytorch_map,
            "onnx_mAP50_95": onnx_map,
            "map_difference": map_difference,
        }
    )
    report_path = production_dir / "parity.csv"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(parity_rows[0]))
        writer.writeheader()
        writer.writerows(parity_rows)

    print(
        json.dumps(
            {
                "matched_box_rate": match_rate,
                "mean_matched_iou": mean_iou,
                "pytorch_mAP50_95": pytorch_map,
                "onnx_mAP50_95": onnx_map,
                "mAP_difference": map_difference,
                "report": report_path.as_posix(),
            },
            indent=2,
        )
    )
    if match_rate < 0.95:
        raise RuntimeError(f"Matched boxes {match_rate:.1%} is below required 95%")
    if map_difference > 0.01:
        raise RuntimeError(f"mAP50-95 differs by {map_difference:.4f}, greater than 0.01")
    return {
        "matched_box_rate": match_rate,
        "mean_matched_iou": mean_iou,
        "pytorch_mAP50_95": pytorch_map,
        "onnx_mAP50_95": onnx_map,
        "mAP_difference": map_difference,
    }


if __name__ == "__main__":
    run_parity_check()
