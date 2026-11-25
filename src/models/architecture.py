"""Model construction and descriptive metadata helpers."""

from pathlib import Path
from typing import Any

from ultralytics import YOLO
from ultralytics.utils.torch_utils import get_flops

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
VIOLATION_CLASS_IDS = frozenset({6, 7, 8, 9, 11})


def build_model(model_name: str) -> YOLO:
    """Create an Ultralytics YOLO model from a checkpoint or model definition."""
    return YOLO(model_name)


def describe_model(model: YOLO) -> dict[str, Any]:
    """Return model identity, parameter count, GFLOPs, and class count."""
    torch_model = model.model
    if torch_model is None:
        raise ValueError("The YOLO model has not been initialized")

    checkpoint = getattr(model, "ckpt_path", None)
    model_yaml = getattr(torch_model, "yaml", {})
    model_name = Path(checkpoint or model_yaml.get("yaml_file", "unknown")).stem
    parameters = sum(parameter.numel() for parameter in torch_model.parameters())
    names = getattr(model, "names", None)
    if names is None:
        names = model_yaml.get("names", {})
    classes = len(names) if names else int(model_yaml.get("nc", 0))

    return {
        "name": model_name,
        "parameters": parameters,
        "gflops": float(get_flops(torch_model, imgsz=640)),
        "classes": classes,
    }
