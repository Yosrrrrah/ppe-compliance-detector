"""Pydantic v2 response schemas for the PPE detection API."""

from typing import Any

from pydantic import BaseModel, Field


class Box(BaseModel):
    """Bounding box in original image coordinates."""

    x1: float
    y1: float
    x2: float
    y2: float


class Detection(BaseModel):
    """One detector result."""

    class_id: int
    class_name: str
    confidence: float = Field(ge=0.0, le=1.0)
    bbox: Box


class PersonComplianceDetail(BaseModel):
    """Missing protective equipment for one detected person."""

    person_index: int
    missing: list[str]


class Compliance(BaseModel):
    """Image-level PPE compliance summary."""

    compliant: bool
    persons: int
    violations: list[str]
    details: list[PersonComplianceDetail]


class PredictResponse(BaseModel):
    """Prediction payload and timing information."""

    detections: list[Detection]
    compliance: Compliance
    inference_ms: float
    preprocess_ms: float
    postprocess_ms: float
    image_width: int
    image_height: int
    model_version: str


class HealthResponse(BaseModel):
    """Service and model health status."""

    status: str
    gpu_available: bool
    model_loaded: bool
    model_version: str | None = None


class ModelMetadata(BaseModel):
    """Metadata exposed from the production metadata.json file."""

    name: str
    architecture: str
    run_name: str
    trained_epochs: int = Field(ge=0)
    version: str
    imgsz: int
    classes: list[str]
    violation_class_ids: list[int]
    person_class_id: int
    variant: str
    metrics: dict[str, Any]
    trained_on: dict[str, str]
    git_commit: str
    evaluation_run: str | None = None
    created_at: str


class ErrorResponse(BaseModel):
    """API error payload."""

    detail: str
