"""FastAPI service for PPE detection, compliance checks, and visualization."""

import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from fastapi import Depends, FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response, StreamingResponse
from starlette.concurrency import run_in_threadpool

from .inference import Detector
from .schemas import (
    ErrorResponse,
    HealthResponse,
    ModelMetadata,
    PredictResponse,
)

ROOT = Path(__file__).resolve().parents[2]
logger = logging.getLogger("ppe-api")
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/webp"}


def _read_version() -> str:
    """Read the API version from the repository VERSION file."""
    version_path = ROOT / "VERSION"
    if version_path.is_file():
        return version_path.read_text(encoding="utf-8").strip()
    return "1.0.0"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the ONNX detector once when the service starts."""
    injected_detector = getattr(app.state, "detector", None)
    if injected_detector is not None:
        yield
        return
    model_path = os.environ.get("MODEL_PATH", "/app/models/model.onnx")
    metadata_path = os.environ.get("META_PATH", "/app/models/metadata.json")
    try:
        app.state.detector = Detector(model_path=model_path, metadata_path=metadata_path)
        logger.info(
            json.dumps(
                {
                    "event": "model_loaded",
                    "model_path": model_path,
                    "model_version": app.state.detector.model_version,
                }
            )
        )
    except Exception as error:
        app.state.detector = None
        logger.error(
            json.dumps(
                {
                    "event": "model_load_failed",
                    "model_path": model_path,
                    "error": str(error),
                }
            )
        )
    yield


app = FastAPI(
    title="PPE Compliance API",
    version=_read_version(),
    description=(
        "Detect PPE in worker images, classify image-level PPE compliance, and "
        "return annotated PNG visualizations. Upload JPEG, PNG, or WebP files up "
        "to 10 MB; confidence and IoU thresholds default to 0.25 and 0.45."
    ),
    lifespan=lifespan,
)

origins = [
    origin.strip() for origin in os.environ.get("ALLOWED_ORIGINS", "*").split(",") if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def request_logging(request, call_next):
    """Attach a request ID and emit JSON-ish method, path, status, and latency logs."""
    request_id = request.headers.get("x-request-id", str(uuid.uuid4()))
    started = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    response.headers["x-request-id"] = request_id
    logger.info(
        json.dumps(
            {
                "request_id": request_id,
                "method": request.method,
                "path": request.url.path,
                "status": response.status_code,
                "latency_ms": round(elapsed_ms, 3),
            }
        )
    )
    return response


def get_detector():
    """Return the loaded detector or a 503 response."""
    detector = getattr(app.state, "detector", None)
    if detector is None or not detector.loaded:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return detector


async def read_image(file: UploadFile) -> np.ndarray:
    """Validate and decode an uploaded JPEG, PNG, or WebP image."""
    if file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(status_code=400, detail="File is not a valid image")
    contents = await file.read()
    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File exceeds 10 MB")
    if not contents:
        raise HTTPException(status_code=400, detail="File is not a valid image")
    encoded = np.frombuffer(contents, dtype=np.uint8)
    decoded_bgr = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if decoded_bgr is None or decoded_bgr.size == 0:
        raise HTTPException(status_code=400, detail="File is not a valid image")
    return cv2.cvtColor(decoded_bgr, cv2.COLOR_BGR2RGB)


try:
    from prometheus_client import Counter, Histogram
    from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

    PREDICTION_COUNTER = Counter(
        "ppe_predictions_total",
        "Number of completed PPE prediction requests",
    )
    PREDICTION_LATENCY = Histogram(
        "ppe_prediction_latency_seconds",
        "PPE prediction request latency",
    )
except ImportError:
    PREDICTION_COUNTER = None
    PREDICTION_LATENCY = None


@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["service"],
    summary="Service and model health",
    description="Returns service status even when no ONNX model is loaded.",
)
def health() -> HealthResponse:
    """Report service readiness and runtime GPU availability."""
    detector = getattr(app.state, "detector", None)
    loaded = detector is not None and detector.loaded
    return HealthResponse(
        status="ok" if loaded else "degraded",
        gpu_available="CUDAExecutionProvider" in ort.get_available_providers(),
        model_loaded=loaded,
        model_version=detector.model_version if loaded else None,
    )


@app.get(
    "/model/metadata",
    response_model=ModelMetadata,
    responses={503: {"model": ErrorResponse}},
    tags=["model"],
    summary="Production model metadata",
)
def model_metadata(detector=Depends(get_detector)) -> ModelMetadata:
    """Return the loaded model metadata.json payload."""
    metadata = dict(detector.metadata)
    if not metadata.get("git_commit"):
        metadata["git_commit"] = "unknown (metadata predates provenance tracking)"
    return ModelMetadata.model_validate(metadata)


@app.post(
    "/predict",
    response_model=PredictResponse,
    responses={
        400: {"model": ErrorResponse},
        413: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
    tags=["prediction"],
    summary="Detect PPE and assess compliance",
)
async def predict(
    file: UploadFile = File(..., description="JPEG, PNG, or WebP image"),
    conf: float = Query(0.25, ge=0.0, le=1.0, description="Detection confidence threshold"),
    iou: float = Query(0.45, ge=0.0, le=1.0, description="Class-wise NMS IoU threshold"),
    detector=Depends(get_detector),
) -> PredictResponse:
    """Run image PPE inference and return detections plus compliance details."""
    image_rgb = await read_image(file)
    started = time.perf_counter()
    response = await run_in_threadpool(detector.predict, image_rgb, conf, iou)
    elapsed = time.perf_counter() - started
    if PREDICTION_COUNTER is not None:
        PREDICTION_COUNTER.inc()
        PREDICTION_LATENCY.observe(elapsed)
    return response


@app.post(
    "/predict/visualize",
    tags=["prediction"],
    summary="Return an annotated PNG",
    responses={
        200: {"content": {"image/png": {}}, "description": "Annotated PPE image"},
        400: {"model": ErrorResponse},
        413: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
)
async def predict_visualize(
    file: UploadFile = File(..., description="JPEG, PNG, or WebP image"),
    conf: float = Query(0.25, ge=0.0, le=1.0, description="Detection confidence threshold"),
    iou: float = Query(0.45, ge=0.0, le=1.0, description="Class-wise NMS IoU threshold"),
    detector=Depends(get_detector),
) -> StreamingResponse:
    """Return a PNG and timing/compliance headers for the annotated result."""
    image_rgb = await read_image(file)
    response = await run_in_threadpool(detector.predict, image_rgb, conf, iou)
    annotated_rgb = await run_in_threadpool(detector.draw, image_rgb, response)
    success, encoded = cv2.imencode(".png", cv2.cvtColor(annotated_rgb, cv2.COLOR_RGB2BGR))
    if not success:
        raise HTTPException(status_code=500, detail="Could not encode annotated image")
    violations = ",".join(response.compliance.violations)
    return StreamingResponse(
        BytesIO(encoded.tobytes()),
        media_type="image/png",
        headers={
            "X-Inference-Ms": f"{response.inference_ms:.3f}",
            "X-Compliant": str(response.compliance.compliant).lower(),
            "X-Violations": violations,
        },
    )


if PREDICTION_COUNTER is not None:

    @app.get(
        "/metrics",
        tags=["service"],
        summary="Prometheus metrics",
        include_in_schema=True,
    )
    def metrics() -> Response:
        """Expose Prometheus counters and prediction latency histogram."""
        return Response(
            content=generate_latest(),
            media_type=CONTENT_TYPE_LATEST,
        )
