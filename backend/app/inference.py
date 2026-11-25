"""Import-light ONNX inference implementation for PPE detection."""

import time
from pathlib import Path
from typing import Any
import cv2
import numpy as np
import onnxruntime as ort

from .schemas import (
    Box,
    Compliance,
    Detection,
    PersonComplianceDetail,
    PredictResponse,
)

CLASS_NAMES = (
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
)
VIOLATION_NAMES = ("no_helmet", "no_goggle", "no_gloves", "no_boots", "no_vest")
MISSING_EQUIPMENT = {
    "no_helmet": "helmet",
    "no_goggle": "goggles",
    "no_gloves": "gloves",
    "no_boots": "boots",
    "no_vest": "vest",
}


def letterbox(
    image: np.ndarray,
    size: int,
) -> tuple[np.ndarray, float, float, float]:
    """Resize with aspect ratio, then pad an RGB/BGR image to a square."""
    height, width = image.shape[:2]
    ratio = min(size / height, size / width)
    resized_width = int(round(width * ratio))
    resized_height = int(round(height * ratio))
    resized = cv2.resize(
        image,
        (resized_width, resized_height),
        interpolation=cv2.INTER_LINEAR,
    )
    left = (size - resized_width) / 2.0
    top = (size - resized_height) / 2.0
    left_int = int(round(left - 0.1))
    right_int = int(round(left + 0.1))
    top_int = int(round(top - 0.1))
    bottom_int = int(round(top + 0.1))
    padded = cv2.copyMakeBorder(
        resized,
        top_int,
        bottom_int,
        left_int,
        right_int,
        cv2.BORDER_CONSTANT,
        value=(114, 114, 114),
    )
    return padded, ratio, left, top


def preprocess(
    image_rgb: np.ndarray,
    size: int,
) -> tuple[np.ndarray, float, float, float]:
    """Convert RGB image to Ultralytics-style normalized CHW float32 tensor."""
    padded, ratio, left, top = letterbox(image_rgb, size)
    tensor = padded.astype(np.float32) / 255.0
    tensor = np.ascontiguousarray(tensor.transpose(2, 0, 1)[None])
    return tensor, ratio, left, top


def postprocess(
    raw: np.ndarray,
    ratio: float,
    left: float,
    top: float,
    width: int,
    height: int,
    class_names: list[str],
    conf: float = 0.25,
    iou: float = 0.45,
) -> list[Detection]:
    """Decode YOLO output, run class-wise NMS, and restore original coordinates."""
    predictions = np.asarray(raw, dtype=np.float32)
    if predictions.ndim == 3:
        predictions = predictions[0]
    if predictions.shape[0] == 4 + len(class_names):
        predictions = predictions.T
    if predictions.ndim != 2 or predictions.shape[1] < 5:
        return []

    xywh = predictions[:, :4]
    scores = predictions[:, 4:]
    class_ids = np.argmax(scores, axis=1)
    confidences = scores[np.arange(len(scores)), class_ids]
    keep_confidence = confidences >= conf
    xywh = xywh[keep_confidence]
    confidences = confidences[keep_confidence]
    class_ids = class_ids[keep_confidence]
    if len(confidences) == 0:
        return []

    xyxy = np.empty_like(xywh)
    xyxy[:, 0] = xywh[:, 0] - xywh[:, 2] / 2.0
    xyxy[:, 1] = xywh[:, 1] - xywh[:, 3] / 2.0
    xyxy[:, 2] = xywh[:, 0] + xywh[:, 2] / 2.0
    xyxy[:, 3] = xywh[:, 1] + xywh[:, 3] / 2.0

    detections = []
    for class_id in np.unique(class_ids):
        indexes = np.flatnonzero(class_ids == class_id)
        class_boxes = xyxy[indexes]
        nms_boxes = [
            [
                float(box[0]),
                float(box[1]),
                float(box[2] - box[0]),
                float(box[3] - box[1]),
            ]
            for box in class_boxes
        ]
        kept = cv2.dnn.NMSBoxes(
            nms_boxes,
            confidences[indexes].astype(float).tolist(),
            conf,
            iou,
        )
        for local_index in np.asarray(kept).reshape(-1):
            box = class_boxes[local_index].copy()
            box[0] = np.clip((box[0] - left) / ratio, 0.0, width)
            box[1] = np.clip((box[1] - top) / ratio, 0.0, height)
            box[2] = np.clip((box[2] - left) / ratio, 0.0, width)
            box[3] = np.clip((box[3] - top) / ratio, 0.0, height)
            detections.append(
                Detection(
                    class_id=int(class_id),
                    class_name=class_names[int(class_id)],
                    confidence=float(confidences[indexes[local_index]]),
                    bbox=Box(
                        x1=float(box[0]),
                        y1=float(box[1]),
                        x2=float(box[2]),
                        y2=float(box[3]),
                    ),
                )
            )
    return sorted(detections, key=lambda detection: detection.confidence, reverse=True)


def compliance(
    detections: list[Detection],
    violation_class_ids: list[int],
    person_class_id: int,
) -> Compliance:
    """Apply a center-in-person box heuristic to determine PPE violations.

    This heuristic does not account for occlusion or overlapping workers. It can
    only associate a violation box with a person in whose bounding box its center lies.
    """
    person_boxes = [detection for detection in detections if detection.class_id == person_class_id]
    violation_boxes = [
        detection for detection in detections if detection.class_id in violation_class_ids
    ]

    if not person_boxes:
        if violation_boxes:
            violations = sorted(
                {
                    MISSING_EQUIPMENT.get(detection.class_name, detection.class_name)
                    for detection in violation_boxes
                }
            )
            return Compliance(
                compliant=False,
                persons=0,
                violations=violations,
                details=[],
            )
        return Compliance(compliant=True, persons=0, violations=[], details=[])

    all_missing = set()
    details = []
    for person_index, person in enumerate(person_boxes):
        missing = set()
        for violation in violation_boxes:
            violation_center_x = (violation.bbox.x1 + violation.bbox.x2) / 2.0
            violation_center_y = (violation.bbox.y1 + violation.bbox.y2) / 2.0
            inside = (
                person.bbox.x1 <= violation_center_x <= person.bbox.x2
                and person.bbox.y1 <= violation_center_y <= person.bbox.y2
            )
            if inside:
                missing.add(MISSING_EQUIPMENT.get(violation.class_name, violation.class_name))
        ordered_missing = sorted(missing)
        all_missing.update(ordered_missing)
        details.append(
            PersonComplianceDetail(
                person_index=person_index,
                missing=ordered_missing,
            )
        )
    return Compliance(
        compliant=not all_missing,
        persons=len(person_boxes),
        violations=sorted(all_missing),
        details=details,
    )


def preprocess_image(
    image_rgb: np.ndarray,
    size: int = 640,
) -> tuple[np.ndarray, float, tuple[float, float]]:
    """Compatibility wrapper for evaluation and calibration code."""
    tensor, ratio, left, top = preprocess(image_rgb, size)
    return tensor, ratio, (left, top)


def postprocess_yolo_output(
    output: np.ndarray,
    original_shape: tuple[int, int],
    ratio: float,
    padding: tuple[float, float],
    confidence: float = 0.001,
    iou_threshold: float = 0.7,
) -> list[dict[str, Any]]:
    """Compatibility wrapper returning dictionary detections for evaluation."""
    detections = postprocess(
        output,
        ratio,
        padding[0],
        padding[1],
        original_shape[1],
        original_shape[0],
        CLASS_NAMES,
        confidence,
        iou_threshold,
    )
    return [
        {
            "class_id": detection.class_id,
            "class_name": detection.class_name,
            "confidence": detection.confidence,
            "box": [
                detection.bbox.x1,
                detection.bbox.y1,
                detection.bbox.x2,
                detection.bbox.y2,
            ],
        }
        for detection in detections
    ]


class Detector:
    """Load production ONNX metadata and perform PPE inference."""

    def __init__(
        self,
        model_path: Path | str = Path("models/production/model.onnx"),
        metadata_path: Path | str = Path("models/production/metadata.json"),
    ) -> None:
        self.model_path = Path(model_path)
        self.metadata_path = Path(metadata_path)
        if not self.metadata_path.is_file():
            raise FileNotFoundError(f"Model metadata not found: {self.metadata_path}")
        import json

        with self.metadata_path.open(encoding="utf-8") as file:
            metadata = json.load(file)
        self.metadata = metadata
        self.class_names = list(metadata["classes"])
        self.person_class_id = int(metadata["person_class_id"])
        self.violation_class_ids = list(metadata["violation_class_ids"])
        self.imgsz = int(metadata["imgsz"])
        self.model_version = str(metadata["version"])
        if not self.model_path.is_file():
            raise FileNotFoundError(f"ONNX model not found: {self.model_path}")

        available = ort.get_available_providers()
        providers = [
            provider
            for provider in ("CUDAExecutionProvider", "CPUExecutionProvider")
            if provider in available
        ]
        self.session = ort.InferenceSession(str(self.model_path), providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        input_shape = self.session.get_inputs()[0].shape
        if len(input_shape) >= 4 and isinstance(input_shape[2], int):
            self.imgsz = input_shape[2]

    @property
    def loaded(self) -> bool:
        """Return whether the ONNX session is available."""
        return self.session is not None

    def predict(
        self,
        image_rgb: np.ndarray,
        conf: float = 0.25,
        iou: float = 0.45,
    ) -> PredictResponse:
        """Run inference and return schemas with separate timing phases."""
        if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
            raise ValueError("image_rgb must be an RGB image with three channels")
        height, width = image_rgb.shape[:2]

        preprocess_started = time.perf_counter()
        tensor, ratio, left, top = preprocess(image_rgb, self.imgsz)
        preprocess_ms = (time.perf_counter() - preprocess_started) * 1000.0

        inference_started = time.perf_counter()
        raw = self.session.run(None, {self.input_name: tensor})[0]
        inference_ms = (time.perf_counter() - inference_started) * 1000.0

        postprocess_started = time.perf_counter()
        detections = postprocess(
            raw,
            ratio,
            left,
            top,
            width,
            height,
            self.class_names,
            conf,
            iou,
        )
        compliance_result = compliance(
            detections,
            self.violation_class_ids,
            self.person_class_id,
        )
        postprocess_ms = (time.perf_counter() - postprocess_started) * 1000.0

        return PredictResponse(
            detections=detections,
            compliance=compliance_result,
            inference_ms=inference_ms,
            preprocess_ms=preprocess_ms,
            postprocess_ms=postprocess_ms,
            image_width=width,
            image_height=height,
            model_version=self.model_version,
        )

    def draw(self, image_rgb: np.ndarray, response: PredictResponse) -> np.ndarray:
        """Annotate an RGB image with green/red/blue/orange PPE colors."""
        annotated = image_rgb.copy()
        for detection in response.detections:
            class_id = detection.class_id
            if class_id == 5:
                color = (50, 100, 255)
            elif class_id == 10:
                color = (255, 165, 0)
            elif detection.class_name.startswith("no_"):
                color = (255, 50, 50)
            else:
                color = (50, 220, 50)
            x1 = int(round(detection.bbox.x1))
            y1 = int(round(detection.bbox.y1))
            x2 = int(round(detection.bbox.x2))
            y2 = int(round(detection.bbox.y2))
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            label = f"{detection.class_name} {detection.confidence:.2f}"
            cv2.putText(
                annotated,
                label,
                (x1, max(y1 - 8, 0)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                1,
            )
        return annotated

    @staticmethod
    def decode_image(contents: bytes) -> np.ndarray | None:
        """Decode uploaded image bytes into an OpenCV RGB/BGR-neutral array."""
        encoded = np.frombuffer(contents, dtype=np.uint8)
        return cv2.imdecode(encoded, cv2.IMREAD_COLOR)


InferenceEngine = Detector
