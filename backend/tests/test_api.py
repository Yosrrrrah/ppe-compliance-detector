"""API contract tests with an injected fake detector."""

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.schemas import (
    Box,
    Compliance,
    Detection,
    PredictResponse,
)


class FakeDetector:
    """Minimal in-memory detector used by API contract tests."""

    loaded = True
    model_version = "test"
    metadata = {
        "name": "ppe-detector",
        "architecture": "yolov8n",
        "run_name": "baseline",
        "trained_epochs": 100,
        "version": "test",
        "imgsz": 640,
        "classes": ["helmet", "gloves", "vest", "boots", "goggles", "Person"],
        "violation_class_ids": [6, 7, 8, 9, 11],
        "person_class_id": 5,
        "variant": "fp32",
        "metrics": {"mAP50_95": 0.1},
        "trained_on": {"dataset": "test", "license": "CC BY 4.0"},
        "git_commit": "uncommitted",
        "evaluation_run": "baseline",
        "created_at": "2026-11-25T00:00:00+00:00",
    }

    def __init__(self) -> None:
        self.last_conf = None
        self.last_iou = None

    def predict(self, image, conf=0.25, iou=0.45) -> PredictResponse:
        """Return a schema-valid response and record thresholds."""
        self.last_conf = conf
        self.last_iou = iou
        detection = Detection(
            class_id=5,
            class_name="Person",
            confidence=0.91,
            bbox=Box(x1=10, y1=20, x2=100, y2=120),
        )
        return PredictResponse(
            detections=[detection],
            compliance=Compliance(
                compliant=True,
                persons=1,
                violations=[],
                details=[],
            ),
            inference_ms=12.5,
            preprocess_ms=1.2,
            postprocess_ms=2.3,
            image_width=int(image.shape[1]),
            image_height=int(image.shape[0]),
            model_version="test",
        )

    def draw(self, image, response):
        """Return a copy with a simple annotation."""
        annotated = image.copy()
        cv2.rectangle(annotated, (10, 20), (100, 120), (50, 100, 255), 2)
        return annotated


def _jpeg_bytes(width: int = 64, height: int = 48) -> bytes:
    """Generate a JPEG image in memory."""
    image = np.full((height, width, 3), 128, dtype=np.uint8)
    success, encoded = cv2.imencode(".jpg", image)
    assert success
    return encoded.tobytes()


@pytest.fixture
def loaded_client():
    """Create a test client with a fake loaded detector."""
    detector = FakeDetector()
    app.state.detector = detector
    with TestClient(app) as client:
        yield client, detector
    app.state.detector = None


@pytest.fixture
def unloaded_client():
    """Create a test client with no detector."""
    app.state.detector = None
    with TestClient(app) as client:
        yield client
    app.state.detector = None


def test_health_with_model(loaded_client) -> None:
    """Health reports the loaded state and model version."""
    client, _ = loaded_client
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["model_loaded"] is True
    assert response.json()["model_version"] == "test"


def test_health_without_model(unloaded_client) -> None:
    """Health remains available in degraded mode."""
    response = unloaded_client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "degraded"
    assert response.json()["model_loaded"] is False


def test_metadata_with_model(loaded_client) -> None:
    """Metadata returns architecture and training provenance."""
    client, _ = loaded_client
    response = client.get("/model/metadata")
    assert response.status_code == 200
    body = response.json()
    assert body["name"] == "ppe-detector"
    assert body["architecture"] == "yolov8n"
    assert body["run_name"] == "baseline"
    assert body["trained_epochs"] == 100
    assert body["trained_on"] == {"dataset": "test", "license": "CC BY 4.0"}
    assert body["git_commit"] == "uncommitted"


def test_metadata_without_model(unloaded_client) -> None:
    """Metadata returns 503 if no model is loaded."""
    response = unloaded_client.get("/model/metadata")
    assert response.status_code == 503


def test_metadata_uses_fallback_for_legacy_git_provenance(loaded_client) -> None:
    """Older metadata without a commit remains readable with an explicit fallback."""
    client, detector = loaded_client
    detector.metadata["git_commit"] = None

    response = client.get("/model/metadata")

    assert response.status_code == 200
    assert response.json()["git_commit"] == "unknown (metadata predates provenance tracking)"


def test_valid_predict_returns_schema_fields(loaded_client) -> None:
    """A valid JPEG produces a complete prediction response."""
    client, _ = loaded_client
    response = client.post(
        "/predict",
        files={"file": ("image.jpg", _jpeg_bytes(), "image/jpeg")},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["compliance"]["persons"] == 1
    assert body["detections"][0]["bbox"]["x1"] == 10
    assert body["image_width"] == 64
    assert body["image_height"] == 48
    assert body["model_version"] == "test"


def test_text_file_is_rejected(loaded_client) -> None:
    """Text content is rejected by upload content type."""
    client, _ = loaded_client
    response = client.post(
        "/predict",
        files={"file": ("notes.txt", b"hello", "text/plain")},
    )
    assert response.status_code == 400


def test_empty_file_is_rejected(loaded_client) -> None:
    """An empty JPEG upload is not accepted."""
    client, _ = loaded_client
    response = client.post(
        "/predict",
        files={"file": ("empty.jpg", b"", "image/jpeg")},
    )
    assert response.status_code == 400


def test_wrong_content_type_is_rejected(loaded_client) -> None:
    """A mismatched content type is rejected even with image bytes."""
    client, _ = loaded_client
    response = client.post(
        "/predict",
        files={"file": ("image.jpg", _jpeg_bytes(), "application/octet-stream")},
    )
    assert response.status_code == 400


def test_oversized_file_is_rejected(loaded_client) -> None:
    """Uploads larger than 10 MB return 413."""
    client, _ = loaded_client
    response = client.post(
        "/predict",
        files={"file": ("large.jpg", b"x" * (10 * 1024 * 1024 + 1), "image/jpeg")},
    )
    assert response.status_code == 413


def test_missing_model_returns_503(unloaded_client) -> None:
    """A valid upload cannot run when no detector is available."""
    response = unloaded_client.post(
        "/predict",
        files={"file": ("image.jpg", _jpeg_bytes(), "image/jpeg")},
    )
    assert response.status_code == 503


def test_confidence_out_of_range_is_422(loaded_client) -> None:
    """FastAPI validates confidence thresholds."""
    client, _ = loaded_client
    response = client.post(
        "/predict?conf=1.5",
        files={"file": ("image.jpg", _jpeg_bytes(), "image/jpeg")},
    )
    assert response.status_code == 422


def test_visualize_returns_png(loaded_client) -> None:
    """The visualization endpoint returns PNG magic bytes."""
    client, _ = loaded_client
    response = client.post(
        "/predict/visualize",
        files={"file": ("image.jpg", _jpeg_bytes(), "image/jpeg")},
    )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("image/png")
    assert response.content[:8] == b"\x89PNG\r\n\x1a\n"
    assert response.headers["x-compliant"] == "true"


def test_conf_and_iou_are_forwarded(loaded_client) -> None:
    """The detector receives query thresholds unchanged."""
    client, detector = loaded_client
    response = client.post(
        "/predict?conf=0.6&iou=0.7",
        files={"file": ("image.jpg", _jpeg_bytes(), "image/jpeg")},
    )
    assert response.status_code == 200
    assert detector.last_conf == 0.6
    assert detector.last_iou == 0.7
