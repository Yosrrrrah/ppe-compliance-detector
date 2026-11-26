"""Evaluate trained PPE models, export production ONNX variants, and benchmark them."""

import argparse
import csv
import gc
import hashlib
import json
import os
import random
import shutil
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import yaml
from onnxconverter_common import float16
from onnxruntime.quantization import (
    CalibrationMethod,
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process
from ultralytics import YOLO

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib.pyplot as plt  # noqa: E402

from backend.app.inference import postprocess_yolo_output, preprocess_image  # noqa: E402
from src.models.architecture import CLASS_NAMES, VIOLATION_CLASS_IDS  # noqa: E402
from src.models.run_selection import (  # noqa: E402
    configured_runs,
    select_best_validation_run,
)
from src.utils.visualize import save_side_by_side  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
IOU_THRESHOLDS = np.arange(0.5, 0.96, 0.05)
COLORS = {
    class_id: tuple(
        int(value)
        for value in cv2.cvtColor(
            np.uint8([[[class_id * 179 // len(CLASS_NAMES), 220, 230]]]),
            cv2.COLOR_HSV2BGR,
        )[0, 0]
    )
    for class_id in range(len(CLASS_NAMES))
}


def _read_config() -> dict[str, Any]:
    """Load pipeline parameters from the repository root."""
    with (ROOT / "params.yaml").open(encoding="utf-8") as file:
        return yaml.safe_load(file)


def _git_commit() -> str:
    """Return HEAD or an explicit fallback when Git provenance is unavailable."""
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    if commit.returncode == 0 and commit.stdout.strip():
        return commit.stdout.strip()
    return "uncommitted (git metadata unavailable)"


def _check_training_epochs(
    name: str,
    config: dict[str, Any],
    models_dir: Path,
    force: bool = False,
) -> tuple[int, int]:
    """Reject missing or smoke-test training results unless explicitly overridden."""
    configured_epochs = int(config[name]["epochs"])
    results_path = models_dir / name / "results.csv"
    trained_epochs = 0
    if results_path.is_file():
        with results_path.open(newline="", encoding="utf-8") as file:
            trained_epochs = sum(
                1
                for row in csv.DictReader(file)
                if any(value and value.strip() for value in row.values())
            )
    if trained_epochs < configured_epochs * 0.5 and not force:
        raise RuntimeError(
            "This looks like a smoke-test run "
            f"({trained_epochs} of {configured_epochs} epochs). "
            "Retrain with the full params.yaml settings."
        )
    return trained_epochs, configured_epochs


def _reject_smoke_run(name: str, models_dir: Path) -> None:
    """Prevent any run stored in the dedicated smoke directory from evaluation."""
    run_path = (models_dir / name).resolve()
    smoke_root = (models_dir / "_smoke").resolve()
    if run_path == smoke_root or smoke_root in run_path.parents:
        raise RuntimeError("Evaluation refuses runs under models/_smoke")


def _check_test_map50_95(metrics: dict[str, float], force: bool = False) -> float:
    """Reject test mAP50-95 below the production floor unless forced."""
    return _check_evaluation_map50_95(metrics, split="test", force=force)


def _check_evaluation_map50_95(
    metrics: dict[str, float],
    split: str,
    force: bool = False,
) -> float:
    """Reject an evaluation mAP50-95 below the production floor unless forced."""
    if "mAP50_95" not in metrics:
        raise ValueError(f"{split.capitalize()} metrics do not contain mAP50_95")
    map50_95 = float(metrics["mAP50_95"])
    if map50_95 < 0.05 and not force:
        raise RuntimeError(
            f"{split.capitalize()} mAP50-95 ({map50_95:.4f}) is below the minimum 0.05. "
            "Retrain or pass --force to override."
        )
    return map50_95


def _split_paths(split: str) -> list[Path]:
    """Resolve image paths for a configured dataset split."""
    dataset_file = ROOT / "data" / "processed" / "dataset.yaml"
    with dataset_file.open(encoding="utf-8") as file:
        dataset_config = yaml.safe_load(file)
    dataset_root = Path(dataset_config.get("path", "."))
    if not dataset_root.is_absolute():
        dataset_root = ROOT / dataset_root
    split_entry = dataset_config.get(split)
    if not split_entry:
        raise ValueError(f"No {split} split configured in {dataset_file}")
    test_path = Path(split_entry)
    if not test_path.is_absolute():
        test_path = dataset_root / test_path
    if test_path.is_dir():
        paths = sorted(
            path
            for path in test_path.iterdir()
            if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
        )
    elif test_path.is_file() and test_path.suffix.lower() == ".txt":
        paths = [
            Path(line.strip())
            for line in test_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    else:
        raise FileNotFoundError(f"Configured {split} images were not found: {test_path}")
    if not paths:
        raise ValueError(f"No {split} images found in {test_path}")
    return paths


def _test_paths() -> list[Path]:
    """Resolve the configured test image paths."""
    return _split_paths("test")


def _validation_paths() -> list[Path]:
    """Resolve the configured validation image paths."""
    return _split_paths("val")


def _label_path(image_path: Path) -> Path:
    """Translate a processed image path to its YOLO label path."""
    parts = list(image_path.parts)
    try:
        images_index = len(parts) - 1 - parts[::-1].index("images")
    except ValueError as error:
        raise ValueError(f"Expected an images folder in path {image_path}") from error
    parts[images_index] = "labels"
    return Path(*parts).with_suffix(".txt")


def _read_ground_truth(image_path: Path) -> list[dict[str, Any]]:
    """Read normalized YOLO rows and convert them to absolute xyxy boxes."""
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Could not read test image {image_path}")
    height, width = image.shape[:2]
    label_file = _label_path(image_path)
    ground_truth = []
    if not label_file.exists():
        return ground_truth
    for line_number, row in enumerate(label_file.read_text(encoding="utf-8").splitlines(), start=1):
        fields = row.split()
        if not fields:
            continue
        if len(fields) < 5:
            raise ValueError(f"Malformed YOLO annotation at {label_file}:{line_number}")
        class_id = int(fields[0])
        center_x, center_y, box_width, box_height = map(float, fields[1:5])
        ground_truth.append(
            {
                "class_id": class_id,
                "class_name": CLASS_NAMES[class_id],
                "confidence": 1.0,
                "box": [
                    (center_x - box_width / 2) * width,
                    (center_y - box_height / 2) * height,
                    (center_x + box_width / 2) * width,
                    (center_y + box_height / 2) * height,
                ],
            }
        )
    return ground_truth


def _preprocess_bgr_image(
    image: np.ndarray,
    image_size: int,
) -> tuple[np.ndarray, float, tuple[float, float]]:
    """Convert OpenCV's BGR image to serving RGB before model preprocessing."""
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return preprocess_image(image_rgb, image_size)


def _validation_metrics(results: Any) -> tuple[dict[str, float], dict[int, float]]:
    """Convert Ultralytics validation results into overall and per-class AP."""
    box = results.box
    metrics = {
        "precision": float(box.mp),
        "recall": float(box.mr),
        "mAP50": float(box.map50),
        "mAP50_95": float(box.map),
    }
    per_class = {
        class_id: float(box.maps[class_id])
        for class_id in range(min(len(CLASS_NAMES), len(box.maps)))
    }
    return metrics, per_class


def _write_split_reports(
    results: Any,
    metrics: dict[str, float],
    per_class: dict[int, float],
    figures_dir: Path,
    output_dir: Path,
    split: str,
) -> None:
    """Write measured split metrics and copy standard Ultralytics plots."""
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_with_ap = {
        **metrics,
        **{f"AP_{CLASS_NAMES[class_id]}": ap for class_id, ap in per_class.items()},
    }
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics_with_ap, indent=2),
        encoding="utf-8",
    )
    with (output_dir / f"{split}_per_class.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(file, fieldnames=("class_id", "class_name", "AP"))
        writer.writeheader()
        for class_id, average_precision in per_class.items():
            writer.writerow(
                {
                    "class_id": class_id,
                    "class_name": CLASS_NAMES[class_id],
                    "AP": average_precision,
                }
            )

    figures_dir.mkdir(parents=True, exist_ok=True)
    result_dir = Path(results.save_dir)
    for source_name, target_name in (
        ("confusion_matrix.png", "confusion_matrix.png"),
        ("BoxPR_curve.png", "pr_curve.png"),
    ):
        source = result_dir / source_name
        if not source.is_file():
            alternatives = {
                "BoxPR_curve.png": ("boxpr_curve.png", "PR_curve.png"),
                "confusion_matrix.png": ("confusion_matrix_normalized.png",),
            }
            source = next(
                (
                    result_dir / name
                    for name in alternatives[source_name]
                    if (result_dir / name).is_file()
                ),
                source,
            )
        if source.is_file():
            shutil.copy2(source, figures_dir / target_name)


def _evaluate_pt_model(
    run_name: str,
    weights: Path,
    dataset_path: Path,
    imgsz: int,
    figures_dir: Path,
    split: str = "val",
) -> tuple[dict[str, float], dict[int, float], Any, YOLO]:
    """Run Ultralytics evaluation on the selected dataset split."""
    model = YOLO(str(weights))
    results = model.val(
        data=str(dataset_path),
        split=split,
        imgsz=imgsz,
        plots=True,
        project=str(figures_dir / "runs"),
        name=f"{run_name}_{split}",
        exist_ok=True,
    )
    metrics, per_class = _validation_metrics(results)
    observed_classes = {
        target["class_id"]
        for image_path in _split_paths(split)
        for target in _read_ground_truth(image_path)
    }
    per_class = {
        class_id: average_precision
        for class_id, average_precision in per_class.items()
        if class_id in observed_classes
    }
    return metrics, per_class, results, model


def _write_comparison(
    rows: list[dict[str, Any]],
    figures_dir: Path,
    reports_dir: Path | None = None,
) -> None:
    """Persist all run metrics and plot mAP comparison with a per-class heatmap."""
    reports_dir = reports_dir or ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    columns = ["run", "precision", "recall", "mAP50", "mAP50_95"] + [
        f"AP_{name}" for name in CLASS_NAMES
    ]
    with (reports_dir / "comparison.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    figure, (bar_axis, heat_axis) = plt.subplots(
        2, 1, figsize=(max(9, len(rows) * 2), 10), gridspec_kw={"height_ratios": [1, 2]}
    )
    run_names = [row["run"] for row in rows]
    scores = [float(row["mAP50_95"]) for row in rows]
    bar_axis.bar(run_names, scores, color="#2878B5")
    bar_axis.set_ylabel("mAP50-95")
    bar_axis.set_title("Test-set model comparison")
    matrix = np.array(
        [
            [
                (
                    float(row[f"AP_{class_name}"])
                    if row.get(f"AP_{class_name}") not in (None, "")
                    else np.nan
                )
                for class_name in CLASS_NAMES
            ]
            for row in rows
        ]
    )
    heatmap = heat_axis.imshow(
        np.ma.masked_invalid(matrix),
        aspect="auto",
        cmap="viridis",
        vmin=0.0,
        vmax=1.0,
    )
    heat_axis.set_yticks(range(len(run_names)), run_names)
    heat_axis.set_xticks(range(len(CLASS_NAMES)), CLASS_NAMES, rotation=35, ha="right")
    heat_axis.set_title("Per-class AP")
    figure.colorbar(heatmap, ax=heat_axis, label="AP")
    figure.tight_layout()
    figures_dir.mkdir(parents=True, exist_ok=True)
    figure.savefig(figures_dir / "comparison_map.png", dpi=150)
    plt.close(figure)


def _box_iou(first: np.ndarray, second: np.ndarray) -> float:
    """Calculate intersection-over-union for two xyxy boxes."""
    x1 = max(first[0], second[0])
    y1 = max(first[1], second[1])
    x2 = min(first[2], second[2])
    y2 = min(first[3], second[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
    area_b = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
    return intersection / max(area_a + area_b - intersection, 1e-12)


def _image_error_score(
    ground_truth: list[dict[str, Any]], predictions: list[dict[str, Any]]
) -> tuple[float, int]:
    """Return per-image recall and unmatched prediction count at IoU 0.5."""
    matched = set()
    true_positives = 0
    for prediction in sorted(
        predictions, key=lambda detection: detection["confidence"], reverse=True
    ):
        candidates = [
            (_box_iou(np.asarray(prediction["box"]), np.asarray(target["box"])), index)
            for index, target in enumerate(ground_truth)
            if target["class_id"] == prediction["class_id"] and index not in matched
        ]
        if candidates:
            overlap, target_index = max(candidates)
            if overlap >= 0.5:
                matched.add(target_index)
                true_positives += 1
    recall = true_positives / len(ground_truth) if ground_truth else 1.0
    return recall, len(predictions) - true_positives


def _model_detections(model: YOLO, image_path: Path) -> list[dict[str, Any]]:
    """Run the trained PyTorch model for error visualization."""
    result = model.predict(str(image_path), conf=0.001, iou=0.7, verbose=False)[0]
    if result.boxes is None:
        return []
    detections = []
    for box in result.boxes:
        class_id = int(box.cls.item())
        detections.append(
            {
                "class_id": class_id,
                "class_name": CLASS_NAMES[class_id],
                "confidence": float(box.conf.item()),
                "box": [float(value) for value in box.xyxy[0].tolist()],
            }
        )
    return detections


def _write_error_analysis(model: YOLO, test_images: list[Path], figures_dir: Path) -> None:
    """Save side-by-side ground-truth and prediction views for the 12 worst images."""
    ranked = []
    for image_path in test_images:
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Could not read test image {image_path}")
        ground_truth = _read_ground_truth(image_path)
        predictions = _model_detections(model, image_path)
        recall, false_positives = _image_error_score(ground_truth, predictions)
        ranked.append((recall, -false_positives, image_path.name, image, ground_truth, predictions))

    error_dir = figures_dir / "errors"
    error_dir.mkdir(parents=True, exist_ok=True)
    for recall, negative_false_positives, name, image, ground_truth, predictions in sorted(ranked)[
        :12
    ]:
        filename = Path(name).stem + "_comparison.jpg"
        save_side_by_side(
            error_dir / filename,
            image,
            ground_truth,
            predictions,
            COLORS,
        )
        with (error_dir / (Path(name).stem + ".json")).open("w", encoding="utf-8") as file:
            json.dump(
                {"image": name, "recall": recall, "false_positives": -negative_false_positives},
                file,
                indent=2,
            )


class _CalibrationReader(CalibrationDataReader):
    """Provide deterministic letterboxed training images to static quantization."""

    def __init__(self, dataset_path: Path, image_size: int, count: int, seed: int) -> None:
        dataset = yaml.safe_load(dataset_path.read_text(encoding="utf-8"))
        dataset_root = Path(dataset.get("path", "."))
        if not dataset_root.is_absolute():
            dataset_root = ROOT / dataset_root
        train_entry = Path(dataset["train"])
        if train_entry.suffix.lower() == ".txt":
            train_list = train_entry if train_entry.is_absolute() else dataset_root / train_entry
            train_images = [
                (train_list.parent / line.strip()).resolve()
                for line in train_list.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        else:
            train_dir = train_entry if train_entry.is_absolute() else dataset_root / train_entry
            train_images = sorted(
                path
                for path in train_dir.iterdir()
                if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
            )
        if not train_images:
            raise ValueError(f"No training images available for calibration in {train_entry}")
        self.image_size = image_size
        rng = random.Random(seed)
        self.samples = rng.sample(train_images, min(count, len(train_images)))
        self.index = 0

    def get_next(self) -> dict[str, np.ndarray] | None:
        """Return the next preprocessed calibration tensor."""
        if self.index >= len(self.samples):
            return None
        image_path = self.samples[self.index]
        self.index += 1
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Could not read calibration image {image_path}")
        tensor, _, _ = _preprocess_bgr_image(image, self.image_size)
        return {"images": tensor}

    def rewind(self) -> None:
        """Restart iteration for calibration passes."""
        self.index = 0


def _export_variants(
    weights: Path,
    production_dir: Path,
    dataset_path: Path,
    test_images: list[Path],
    config: dict[str, Any],
) -> dict[str, Path]:
    """Export FP32, converted FP16, and statically quantized INT8 ONNX files."""
    export_params = config["export"]
    imgsz = int(export_params["imgsz"])
    export_weights = production_dir / "_export_source.pt"
    shutil.copy2(weights, export_weights)
    try:
        model = YOLO(str(export_weights))
        exported_path = Path(
            model.export(
                format="onnx",
                imgsz=imgsz,
                opset=int(export_params["opset"]),
                simplify=True,
                dynamic=False,
            )
        )
        fp32 = production_dir / "model_fp32.onnx"
        shutil.copy2(exported_path, fp32)
    finally:
        export_weights.unlink(missing_ok=True)
    if exported_path != fp32:
        exported_path.unlink(missing_ok=True)

    fp16_path = production_dir / "model_fp16.onnx"
    fp16_model = float16.convert_float_to_float16(
        onnx.load(str(fp32)),
        keep_io_types=True,
        op_block_list=["Resize"],
    )
    fp16_nodes = list(fp16_model.graph.node)
    for resize in fp16_nodes:
        if resize.op_type != "Resize":
            continue
        resize_input_name = resize.input[0]
        resize_output_name = resize.output[0]
        input_cast = next(
            (
                node
                for node in fp16_nodes
                if node.op_type == "Cast" and resize_input_name in node.output
            ),
            None,
        )
        output_cast = next(
            (
                node
                for node in fp16_nodes
                if node.op_type == "Cast" and resize_output_name in node.input
            ),
            None,
        )
        if input_cast is not None:
            resize.input[0] = input_cast.input[0]
            fp16_model.graph.node.remove(input_cast)
            fp16_nodes.remove(input_cast)
        if output_cast is not None:
            resize.output[0] = output_cast.output[0]
            fp16_model.graph.node.remove(output_cast)
            fp16_nodes.remove(output_cast)
    value_infos = {}
    for value_info in fp16_model.graph.value_info:
        value_infos.setdefault(value_info.name, value_info)
    del fp16_model.graph.value_info[:]
    fp16_model.graph.value_info.extend(value_infos.values())
    onnx.checker.check_model(fp16_model)
    onnx.save(fp16_model, str(fp16_path))
    ort.InferenceSession(str(fp16_path), providers=["CPUExecutionProvider"])

    int8_path = production_dir / "model_int8.onnx"
    _run_int8_experiments(
        fp32,
        int8_path,
        dataset_path,
        test_images,
        imgsz,
        config,
        production_dir,
    )
    if not int8_path.is_file():
        raise FileNotFoundError(f"INT8 quantization did not produce an artifact: {int8_path}")
    for path in (fp32, fp16_path):
        onnx.checker.check_model(str(path))
    return {"fp32": fp32, "fp16": fp16_path, "int8": int8_path}


def _average_precision(
    tp: np.ndarray, fp: np.ndarray, target_count: int
) -> tuple[float, float, float]:
    """Compute interpolated AP, final recall, and final precision."""
    if target_count == 0:
        return 0.0, 0.0, 0.0
    cumulative_tp = np.cumsum(tp)
    cumulative_fp = np.cumsum(fp)
    recall = cumulative_tp / target_count
    precision = cumulative_tp / np.maximum(cumulative_tp + cumulative_fp, 1e-12)
    recall_curve = np.concatenate(([0.0], recall, [1.0]))
    precision_curve = np.concatenate(([0.0], precision, [0.0]))
    for index in range(len(precision_curve) - 2, -1, -1):
        precision_curve[index] = max(precision_curve[index], precision_curve[index + 1])
    recall_changes = np.where(recall_curve[1:] != recall_curve[:-1])[0]
    ap = float(
        sum(
            (recall_curve[index + 1] - recall_curve[index]) * precision_curve[index + 1]
            for index in recall_changes
        )
    )
    final_recall = float(recall[-1]) if len(recall) else 0.0
    final_precision = float(precision[-1]) if len(precision) else 0.0
    return ap, final_recall, final_precision


def _evaluate_onnx(
    model_path: Path,
    test_images: list[Path],
    image_size: int,
    provider: str = "CPUExecutionProvider",
    confidence: float = 0.001,
    nms_iou: float = 0.6,
) -> dict[str, Any]:
    """Evaluate an ONNX variant with COCO-style AP at the configured score/NMS thresholds."""
    session = ort.InferenceSession(str(model_path), providers=[provider, "CPUExecutionProvider"])
    model_input = session.get_inputs()[0]
    all_predictions: dict[Path, list[dict[str, Any]]] = {}
    all_ground_truth: dict[Path, list[dict[str, Any]]] = {}
    for image_path in test_images:
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Could not read test image {image_path}")
        tensor, scale, padding = _preprocess_bgr_image(image, image_size)
        output = session.run(None, {model_input.name: tensor})[0]
        all_predictions[image_path] = postprocess_yolo_output(
            output,
            image.shape[:2],
            scale,
            padding,
            confidence=confidence,
            iou_threshold=nms_iou,
        )
        all_ground_truth[image_path] = _read_ground_truth(image_path)

    class_aps: dict[int, list[float]] = {class_id: [] for class_id in range(len(CLASS_NAMES))}
    precision_at_50 = []
    recall_at_50 = []
    for threshold in IOU_THRESHOLDS:
        threshold_tp = 0
        threshold_fp = 0
        threshold_targets = 0
        for class_id in range(len(CLASS_NAMES)):
            targets_by_image = {
                path: [
                    np.asarray(target["box"], dtype=float)
                    for target in all_ground_truth[path]
                    if target["class_id"] == class_id
                ]
                for path in test_images
            }
            target_count = sum(map(len, targets_by_image.values()))
            if not target_count:
                continue
            candidates = [
                (float(prediction["confidence"]), path, np.asarray(prediction["box"], dtype=float))
                for path in test_images
                for prediction in all_predictions[path]
                if prediction["class_id"] == class_id
            ]
            candidates.sort(key=lambda candidate: candidate[0], reverse=True)
            matched: dict[Path, set[int]] = {path: set() for path in test_images}
            true_positive = np.zeros(len(candidates), dtype=np.float64)
            false_positive = np.zeros(len(candidates), dtype=np.float64)
            for index, (_, path, prediction_box) in enumerate(candidates):
                targets = targets_by_image[path]
                overlaps = [
                    (
                        _box_iou(prediction_box, target_box)
                        if target_index not in matched[path]
                        else -1.0
                    )
                    for target_index, target_box in enumerate(targets)
                ]
                if overlaps:
                    best_index = int(np.argmax(overlaps))
                    if overlaps[best_index] >= threshold:
                        matched[path].add(best_index)
                        true_positive[index] = 1.0
                        continue
                false_positive[index] = 1.0
            ap, _, _ = _average_precision(true_positive, false_positive, target_count)
            class_aps[class_id].append(ap)
            if np.isclose(threshold, 0.5):
                threshold_tp += int(true_positive.sum())
                threshold_fp += int(false_positive.sum())
                threshold_targets += target_count
        if np.isclose(threshold, 0.5):
            recall_at_50.append(threshold_tp / max(threshold_targets, 1))
            precision_at_50.append(threshold_tp / max(threshold_tp + threshold_fp, 1))

    per_class = {
        class_id: float(np.mean(values)) if values else 0.0
        for class_id, values in class_aps.items()
    }
    map50 = float(np.mean([values[0] for values in class_aps.values() if values]))
    map50_95 = float(np.mean([value for values in class_aps.values() for value in values]))
    return {
        "precision": float(precision_at_50[0]) if precision_at_50 else 0.0,
        "recall": float(recall_at_50[0]) if recall_at_50 else 0.0,
        "mAP50": map50,
        "mAP50_95": map50_95,
        "per_class_ap": per_class,
    }


def _score_statistics(
    model_path: Path,
    test_images: list[Path],
    image_size: int,
    image_limit: int,
    thresholds: list[float],
) -> dict[str, Any]:
    """Measure raw class-score distribution before NMS on a fixed test-image sample."""
    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    score_parts = []
    images = test_images[:image_limit]
    for image_path in images:
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Could not read diagnostic image {image_path}")
        tensor, _, _ = _preprocess_bgr_image(image, image_size)
        output = np.asarray(session.run(None, {input_name: tensor})[0])
        output = output[0]
        if output.shape[0] == 4 + len(CLASS_NAMES):
            output = output.T
        if output.ndim != 2 or output.shape[1] < 5:
            raise ValueError(f"Unexpected detector output shape {output.shape} for {model_path}")
        score_parts.append(np.max(output[:, 4:], axis=1))
    scores = np.concatenate(score_parts)
    stats: dict[str, Any] = {
        "image_count": len(images),
        "candidate_count": int(scores.size),
        "score_max": float(scores.max()),
        "score_mean": float(scores.mean()),
    }
    for threshold in thresholds:
        stats[f"count_above_{threshold:g}"] = int(np.count_nonzero(scores > threshold))
    return stats


def _measure_serving_latency(
    model_path: Path,
    test_images: list[Path],
    image_size: int,
    repetitions: int,
) -> tuple[float, float]:
    """Measure median and p95 CPU latency with serving-threshold postprocessing."""
    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    warmup = cv2.imread(str(test_images[0]))
    if warmup is None:
        raise ValueError(f"Could not read benchmark image {test_images[0]}")
    warmup_tensor, _, _ = _preprocess_bgr_image(warmup, image_size)
    session.run(None, {input_name: warmup_tensor})
    timings = []
    for _ in range(repetitions):
        for image_path in test_images:
            image = cv2.imread(str(image_path))
            if image is None:
                raise ValueError(f"Could not read benchmark image {image_path}")
            tensor, scale, padding = _preprocess_bgr_image(image, image_size)
            started = time.perf_counter()
            output = session.run(None, {input_name: tensor})[0]
            postprocess_yolo_output(
                output,
                image.shape[:2],
                scale,
                padding,
                confidence=0.25,
                iou_threshold=0.45,
            )
            timings.append((time.perf_counter() - started) * 1000)
    return float(np.median(timings)), float(np.percentile(timings, 95))


def _detection_head_nodes(model_path: Path) -> list[str]:
    """Find quantizable detector-head and output-decode nodes by graph scope."""
    model = onnx.load(str(model_path))
    return [node.name for node in model.graph.node if node.name.startswith("/model.23/")]


def _run_int8_experiments(
    fp32_path: Path,
    int8_path: Path,
    dataset_path: Path,
    test_images: list[Path],
    image_size: int,
    config: dict[str, Any],
    production_dir: Path,
    attempt_names: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Compare selected INT8 recipes and persist the best measured artifact promptly."""
    export = config["export"]
    seed = int(config["data"]["seed"])
    diagnostic_limit = int(export["int8_diagnostic_images"])
    confidence = float(export["map_confidence"])
    nms_iou = float(export["map_nms_iou"])
    repetitions = int(export["latency_repetitions"])
    thresholds = [float(value) for value in export["int8_score_thresholds"]]
    attempts_path = production_dir / "int8_attempts.csv"
    rows: list[dict[str, Any]] = []
    if attempts_path.is_file():
        with attempts_path.open(newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
    initial_best_score = float("-inf")
    if int8_path.is_file():
        fp32_scores = _score_statistics(
            fp32_path, test_images, image_size, diagnostic_limit, thresholds
        )
        int8_scores = _score_statistics(
            int8_path, test_images, image_size, diagnostic_limit, thresholds
        )
        print(
            json.dumps(
                {"int8_score_diagnosis": {"fp32": fp32_scores, "int8": int8_scores}},
                indent=2,
            )
        )
        existing_metrics = _evaluate_onnx(
            int8_path, test_images, image_size, confidence=confidence, nms_iou=nms_iou
        )
        existing_p50, existing_p95 = _measure_serving_latency(
            int8_path, test_images[:diagnostic_limit], image_size, repetitions
        )
        rows.append(
            {
                "attempt": "existing_int8_before_requantization",
                "calibration_method": "previously recorded MinMax",
                "calibration_images": "previously recorded 100",
                "quant_format": "QDQ",
                "excluded_head_nodes": 0,
                "preprocessed": False,
                "status": "measured",
                "mAP50_95": existing_metrics["mAP50_95"],
                "file_size_mb": int8_path.stat().st_size / (1024 * 1024),
                "latency_p50_ms": existing_p50,
                "latency_p95_ms": existing_p95,
                "score_max": int8_scores["score_max"],
                "score_mean": int8_scores["score_mean"],
                "scores_above_0.25": int8_scores.get("count_above_0.25", ""),
                "scores_above_0.001": int8_scores.get("count_above_0.001", ""),
                "error": "",
            }
        )
        initial_best_score = float(existing_metrics["mAP50_95"])

    recipes = [
        {
            "attempt": "exclude_detection_head_minmax_qdq_100",
            "method": CalibrationMethod.MinMax,
            "images": int(export["calib_images"]),
            "format": QuantFormat.QDQ,
            "exclude_head": True,
            "preprocess": False,
        },
        {
            "attempt": "percentile_qdq_100",
            "method": CalibrationMethod.Percentile,
            "images": int(export["calib_images"]),
            "format": QuantFormat.QDQ,
            "exclude_head": False,
            "preprocess": False,
        },
        {
            "attempt": "entropy_qdq_100",
            "method": CalibrationMethod.Entropy,
            "images": int(export["calib_images"]),
            "format": QuantFormat.QDQ,
            "exclude_head": False,
            "preprocess": False,
        },
        {
            "attempt": "percentile_qdq_300",
            "method": CalibrationMethod.Percentile,
            "images": int(export["int8_experiment_calib_images"]),
            "format": QuantFormat.QDQ,
            "exclude_head": False,
            "preprocess": False,
        },
        {
            "attempt": "percentile_qoperator_300",
            "method": CalibrationMethod.Percentile,
            "images": int(export["int8_experiment_calib_images"]),
            "format": QuantFormat.QOperator,
            "exclude_head": False,
            "preprocess": False,
        },
        {
            "attempt": "percentile_qoperator_preprocessed_300",
            "method": CalibrationMethod.Percentile,
            "images": int(export["int8_experiment_calib_images"]),
            "format": QuantFormat.QOperator,
            "exclude_head": False,
            "preprocess": True,
        },
    ]
    if attempt_names is not None:
        recipes = [recipe for recipe in recipes if recipe["attempt"] in attempt_names]
        if not recipes:
            raise ValueError(f"No configured INT8 recipes match {sorted(attempt_names)}")
    best_candidate: Path | None = None
    best_rank: tuple[float, float] | None = None
    with tempfile.TemporaryDirectory(prefix="ppe-int8-attempts-") as temporary:
        temporary_dir = Path(temporary)
        for recipe in recipes:
            output_path = temporary_dir / f"{recipe['attempt']}.onnx"
            quantization_input = fp32_path
            preprocessed_path = temporary_dir / f"{recipe['attempt']}-preprocessed.onnx"
            row: dict[str, Any] = {
                "attempt": recipe["attempt"],
                "calibration_method": recipe["method"].name,
                "calibration_images": recipe["images"],
                "quant_format": recipe["format"].name,
                "excluded_head_nodes": 0,
                "preprocessed": recipe["preprocess"],
                "status": "failed",
                "mAP50_95": "",
                "file_size_mb": "",
                "latency_p50_ms": "",
                "latency_p95_ms": "",
                "score_max": "",
                "score_mean": "",
                "scores_above_0.25": "",
                "scores_above_0.001": "",
                "error": "",
            }
            try:
                if recipe["preprocess"]:
                    quant_pre_process(
                        input_model=str(fp32_path),
                        output_model_path=str(preprocessed_path),
                    )
                    quantization_input = preprocessed_path
                calibration_reader = _CalibrationReader(
                    dataset_path, image_size, int(recipe["images"]), seed
                )
                excluded_nodes = _detection_head_nodes(fp32_path) if recipe["exclude_head"] else []
                row["excluded_head_nodes"] = len(excluded_nodes)
                quantize_static(
                    str(quantization_input),
                    str(output_path),
                    calibration_data_reader=calibration_reader,
                    quant_format=recipe["format"],
                    per_channel=True,
                    activation_type=QuantType.QUInt8,
                    weight_type=QuantType.QInt8,
                    calibrate_method=recipe["method"],
                    nodes_to_exclude=excluded_nodes or None,
                )
                onnx.checker.check_model(str(output_path))
                metrics = _evaluate_onnx(
                    output_path,
                    test_images,
                    image_size,
                    confidence=confidence,
                    nms_iou=nms_iou,
                )
                latency_p50, latency_p95 = _measure_serving_latency(
                    output_path,
                    test_images[:diagnostic_limit],
                    image_size,
                    repetitions,
                )
                score_stats = _score_statistics(
                    output_path, test_images, image_size, diagnostic_limit, thresholds
                )
                row.update(
                    {
                        "status": "measured",
                        "mAP50_95": metrics["mAP50_95"],
                        "file_size_mb": output_path.stat().st_size / (1024 * 1024),
                        "latency_p50_ms": latency_p50,
                        "latency_p95_ms": latency_p95,
                        "score_max": score_stats["score_max"],
                        "score_mean": score_stats["score_mean"],
                        "scores_above_0.25": score_stats.get("count_above_0.25", ""),
                        "scores_above_0.001": score_stats.get("count_above_0.001", ""),
                    }
                )
                rank = (float(metrics["mAP50_95"]), -latency_p50)
                if float(metrics["mAP50_95"]) > initial_best_score and (
                    best_rank is None or rank > best_rank
                ):
                    best_rank = rank
                    best_candidate = output_path
                    shutil.copy2(best_candidate, int8_path)
            except Exception as error:
                row["error"] = f"{type(error).__name__}: {error}"
            existing_index = next(
                (
                    index
                    for index, previous in enumerate(rows)
                    if previous["attempt"] == row["attempt"]
                ),
                None,
            )
            if existing_index is None:
                rows.append(row)
            else:
                rows[existing_index] = row
            with attempts_path.open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            print(json.dumps({"int8_attempt": row}, indent=2))
            gc.collect()

        if best_candidate is not None:
            shutil.copy2(best_candidate, int8_path)
    if not int8_path.is_file():
        raise RuntimeError("No measured INT8 quantization recipe produced a model artifact")
    return rows


def _benchmark(
    variants: dict[str, Path],
    test_images: list[Path],
    image_size: int,
    metrics_by_variant: dict[str, dict[str, Any]],
    repetitions: int = 3,
) -> list[dict[str, Any]]:
    """Measure test mAP and 3-repeat serving-path latency by provider."""
    providers = ["CPUExecutionProvider"]
    available = ort.get_available_providers()
    if "CUDAExecutionProvider" in available:
        providers.insert(0, "CUDAExecutionProvider")
    rows = []
    for variant, model_path in variants.items():
        accuracy = metrics_by_variant[variant]
        for requested_provider in providers:
            session = ort.InferenceSession(
                str(model_path),
                providers=[requested_provider, "CPUExecutionProvider"],
            )
            input_name = session.get_inputs()[0].name
            actual_provider = (
                "CUDAExecutionProvider"
                if "CUDAExecutionProvider" in session.get_providers()
                and requested_provider == "CUDAExecutionProvider"
                else "CPUExecutionProvider"
            )
            warmup_image = cv2.imread(str(test_images[0]))
            if warmup_image is None:
                raise ValueError(f"Could not read benchmark image {test_images[0]}")
            warmup_tensor, warmup_scale, warmup_padding = _preprocess_bgr_image(
                warmup_image, image_size
            )
            for _ in range(repetitions):
                output = session.run(None, {input_name: warmup_tensor})[0]
                postprocess_yolo_output(
                    output,
                    warmup_image.shape[:2],
                    warmup_scale,
                    warmup_padding,
                    confidence=0.25,
                    iou_threshold=0.45,
                )
            timings = []
            for _ in range(repetitions):
                for image_path in test_images:
                    image = cv2.imread(str(image_path))
                    if image is None:
                        raise ValueError(f"Could not read benchmark image {image_path}")
                    tensor, scale, padding = _preprocess_bgr_image(image, image_size)
                    started = time.perf_counter()
                    output = session.run(None, {input_name: tensor})[0]
                    postprocess_yolo_output(
                        output,
                        image.shape[:2],
                        scale,
                        padding,
                        confidence=0.25,
                        iou_threshold=0.45,
                    )
                    timings.append((time.perf_counter() - started) * 1000)
            p50 = float(np.percentile(timings, 50))
            p95 = float(np.percentile(timings, 95))
            rows.append(
                {
                    "variant": variant,
                    "provider": "cuda" if actual_provider == "CUDAExecutionProvider" else "cpu",
                    "file_size_mb": model_path.stat().st_size / (1024 * 1024),
                    "mAP50_95": accuracy["mAP50_95"],
                    "latency_p50_ms": p50,
                    "latency_p95_ms": p95,
                    "throughput_fps": 1000.0 / p50 if p50 else 0.0,
                }
            )
    return rows


def _write_benchmark(rows: list[dict[str, Any]], figures_dir: Path) -> None:
    """Save benchmark metrics and a speed-versus-accuracy scatter plot."""
    report_path = figures_dir.parent / "benchmark.csv"
    with report_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    figure, axis = plt.subplots(figsize=(8, 6))
    for row in rows:
        axis.scatter(
            row["latency_p50_ms"], row["mAP50_95"], label=f"{row['variant']} ({row['provider']})"
        )
    axis.set_xlabel("p50 latency (ms)")
    axis.set_ylabel("Test mAP50-95")
    axis.set_title("ONNX speed versus accuracy")
    axis.legend()
    axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(figures_dir / "speed_vs_accuracy.png", dpi=150)
    plt.close(figure)


def _variant_decisions(
    rows: list[dict[str, Any]],
    max_map_drop: float = 0.015,
    min_speedup: float = 0.05,
) -> tuple[str, dict[str, str]]:
    """Choose a sufficiently faster eligible CPU variant, otherwise the smallest file."""
    cpu_rows = [row for row in rows if row["provider"] == "cpu"]
    fp32 = next((row for row in cpu_rows if row["variant"] == "fp32"), None)
    if fp32 is None:
        raise ValueError("CPU benchmark results must include the fp32 baseline")
    accuracy_floor = float(fp32["mAP50_95"]) - max_map_drop
    eligible = [row for row in cpu_rows if float(row["mAP50_95"]) >= accuracy_floor]
    if not eligible:
        raise RuntimeError("No ONNX variant meets the allowed FP32 accuracy drop")
    by_latency = sorted(eligible, key=lambda row: float(row["latency_p50_ms"]))
    fastest = by_latency[0]
    faster_enough = len(by_latency) == 1 or (
        float(fastest["latency_p50_ms"])
        <= (1.0 - min_speedup) * float(by_latency[1]["latency_p50_ms"])
    )
    selected = (
        fastest if faster_enough else min(eligible, key=lambda row: float(row["file_size_mb"]))
    )
    decisions = {}
    for row in cpu_rows:
        variant = str(row["variant"])
        drop = float(fp32["mAP50_95"]) - float(row["mAP50_95"])
        if float(row["mAP50_95"]) < accuracy_floor:
            decisions[variant] = (
                f"Rejected: mAP50-95 drop {drop:.6f} exceeds the " f"{max_map_drop:.4f} maximum."
            )
        elif variant == selected["variant"]:
            if faster_enough:
                decisions[variant] = (
                    f"Selected: at least {min_speedup:.0%} faster than the next eligible candidate "
                    f"and within the {max_map_drop:.4f} mAP50-95 drop limit."
                )
            else:
                decisions[variant] = (
                    "Selected: smallest file among eligible candidates because the "
                    "fastest candidate is less than 5% faster than the next."
                )
        elif not faster_enough:
            decisions[variant] = (
                f"Not selected: eligible, but file size {float(row['file_size_mb']):.4f} MB "
                f"exceeds {float(selected['file_size_mb']):.4f} MB for {selected['variant']}."
            )
        else:
            decisions[variant] = (
                f"Not selected: eligible, but p50 latency "
                f"{float(row['latency_p50_ms']):.4f} ms exceeds "
                f"{float(selected['latency_p50_ms']):.4f} ms for {selected['variant']}."
            )
    return str(selected["variant"]), decisions


def _choose_production_variant(rows: list[dict[str, Any]]) -> str:
    """Choose a sufficiently faster CPU variant, otherwise the smaller eligible file."""
    selected, _ = _variant_decisions(rows)
    return selected


def _write_metadata(
    production_dir: Path,
    run_name: str,
    run_params: dict[str, Any],
    trained_epochs: int,
    imgsz: int,
    variant: str,
    metrics: dict[str, float],
    model_sha256: str | None = None,
    evaluation_split: str = "validation",
) -> dict[str, Any]:
    """Write production model metadata for serving and audit."""
    version_path = ROOT / "VERSION"
    if not version_path.is_file():
        raise FileNotFoundError(f"Missing model version file: {version_path}")
    metadata = {
        "name": "ppe-detector",
        "architecture": Path(str(run_params["model"])).stem,
        "run_name": run_name,
        "trained_epochs": trained_epochs,
        "version": version_path.read_text(encoding="utf-8").strip(),
        "imgsz": imgsz,
        "classes": list(CLASS_NAMES),
        "violation_class_ids": sorted(VIOLATION_CLASS_IDS),
        "person_class_id": 5,
        "variant": variant,
        "metrics": metrics,
        "evaluation_split": evaluation_split,
        "trained_on": {"dataset": "Ultralytics Construction-PPE", "license": "CC BY 4.0"},
        "git_commit": _git_commit(),
        "evaluation_run": run_name,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    if model_sha256 is not None:
        metadata["model_sha256"] = model_sha256
    (production_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def _file_sha256(path: Path) -> str:
    """Hash a model file incrementally for artifact integrity metadata."""
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def evaluate_and_export(
    name: str | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Evaluate the validation-selected run and build all deployable files in staging."""
    models_dir = ROOT / "models"
    if name is not None:
        _reject_smoke_run(name, models_dir)
    config = _read_config()
    run_names = configured_runs(config)
    if name is not None and name not in run_names:
        raise ValueError(
            f"Run {name!r} is not listed in params.yaml export.runs and will not be evaluated"
        )
    best_validation_run, _ = select_best_validation_run(ROOT, config)
    if name is None:
        name = best_validation_run
    elif name != best_validation_run:
        raise ValueError(
            f"Run {name!r} is not the validation-selected run "
            f"{best_validation_run!r}; model selection uses validation mAP50-95"
        )
    trained_epochs, _ = _check_training_epochs(name, config, models_dir, force=force)
    imgsz = int(config["export"]["imgsz"])
    dataset_path = ROOT / "data" / "processed" / "dataset.yaml"
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Prepared dataset is missing: {dataset_path}")
    validation_images = _validation_paths()
    production_dir = models_dir / "production_staging"
    marker = production_dir / ".ppe-finalization-staging"
    if production_dir.exists():
        if not marker.is_file():
            raise RuntimeError(
                f"Refusing to overwrite an unrecognized staging directory: {production_dir}"
            )
        shutil.rmtree(production_dir)
    production_dir.mkdir(parents=True)
    marker.write_text("PPE finalization staging directory\n", encoding="utf-8")
    figures_dir = production_dir / "figures"

    chosen_weights = ROOT / "models" / name / "weights" / "best.pt"
    if not chosen_weights.is_file():
        raise FileNotFoundError(f"Model weights not found for {name}: {chosen_weights}")

    metrics, per_class, results, model = _evaluate_pt_model(
        name,
        chosen_weights,
        dataset_path,
        imgsz,
        figures_dir,
        split="val",
    )
    _check_evaluation_map50_95(metrics, split="validation", force=force)
    _write_split_reports(
        results,
        metrics,
        per_class,
        figures_dir,
        production_dir,
        split="validation",
    )
    _write_error_analysis(model, validation_images, figures_dir)

    variants = _export_variants(
        chosen_weights,
        production_dir,
        dataset_path,
        validation_images,
        config,
    )
    map_confidence = float(config["export"]["map_confidence"])
    map_nms_iou = float(config["export"]["map_nms_iou"])
    onnx_metrics = {
        variant: _evaluate_onnx(
            path,
            validation_images,
            imgsz,
            confidence=map_confidence,
            nms_iou=map_nms_iou,
        )
        for variant, path in variants.items()
    }
    benchmark_rows = _benchmark(
        variants,
        validation_images,
        imgsz,
        onnx_metrics,
        repetitions=int(config["export"]["latency_repetitions"]),
    )
    chosen_variant, variant_decisions = _variant_decisions(
        benchmark_rows,
        max_map_drop=float(config["export"]["max_map_drop"]),
        min_speedup=float(config["export"]["faster_variant_margin"]),
    )
    for row in benchmark_rows:
        row["mAP_drop"] = round(
            next(
                float(baseline["mAP50_95"])
                for baseline in benchmark_rows
                if baseline["variant"] == "fp32" and baseline["provider"] == row["provider"]
            )
            - float(row["mAP50_95"]),
            6,
        )
        row["decision"] = (
            variant_decisions[str(row["variant"])]
            if row["provider"] == "cpu"
            else "Not considered: production serving targets CPU."
        )
    _write_benchmark(benchmark_rows, figures_dir)
    production_model = production_dir / "model.onnx"
    shutil.copy2(variants[chosen_variant], production_model)

    selected_metrics = {
        **metrics,
        **{f"AP_{CLASS_NAMES[class_id]}": value for class_id, value in per_class.items()},
    }
    metadata = _write_metadata(
        production_dir,
        name,
        config[name],
        trained_epochs,
        imgsz,
        chosen_variant,
        selected_metrics,
        model_sha256=_file_sha256(production_model),
        evaluation_split="validation",
    )
    marker.unlink()

    return {
        "metrics": selected_metrics,
        "benchmark": benchmark_rows,
        "production_variant": chosen_variant,
        "model_sha256": metadata["model_sha256"],
        "model_path": production_model,
        "staging_path": production_dir,
    }


def resume_staged_export(
    name: str,
    trained_epochs: int,
) -> dict[str, Any]:
    """Complete quantization and benchmarking from an interrupted validation staging run."""
    config = _read_config()
    best_run, _ = select_best_validation_run(ROOT, config)
    if name != best_run:
        raise ValueError(f"Staged run {name!r} is not validation-selected run {best_run!r}")

    production_dir = ROOT / "models" / "production_staging"
    marker = production_dir / ".ppe-finalization-staging"
    fp32_path = production_dir / "model_fp32.onnx"
    fp16_path = production_dir / "model_fp16.onnx"
    metrics_path = production_dir / "metrics.json"
    completed_paths = (
        production_dir / "metadata.json",
        production_dir / "model.onnx",
        production_dir / "benchmark.csv",
        production_dir / "parity.csv",
    )
    if all(path.is_file() and path.stat().st_size for path in completed_paths):
        metadata = json.loads(completed_paths[0].read_text(encoding="utf-8"))
        with completed_paths[2].open(newline="", encoding="utf-8") as file:
            benchmark_rows = list(csv.DictReader(file))
        numeric_columns = {
            "file_size_mb",
            "mAP50_95",
            "latency_p50_ms",
            "latency_p95_ms",
            "throughput_fps",
            "mAP_drop",
        }
        for row in benchmark_rows:
            for key in numeric_columns:
                if key in row and row[key] != "":
                    row[key] = float(row[key])
        with completed_paths[3].open(newline="", encoding="utf-8") as file:
            parity_rows = list(csv.DictReader(file))
        summary = next(
            (row for row in parity_rows if row.get("image") == "SUMMARY"),
            None,
        )
        if summary is None:
            raise RuntimeError("Completed staging parity report has no SUMMARY row")
        parity = {
            key: float(summary[key])
            for key in (
                "matched_percentage",
                "mean_matched_iou",
                "pytorch_mAP50_95",
                "onnx_mAP50_95",
                "map_difference",
            )
        }
        model_hash = _file_sha256(completed_paths[1])
        variant = str(metadata.get("variant", ""))
        variant_path = production_dir / f"model_{variant}.onnx"
        if metadata.get("run_name") != name or metadata.get("model_sha256") != model_hash:
            raise RuntimeError("Completed staging metadata does not match the selected run/model")
        if not variant_path.is_file() or _file_sha256(variant_path) != model_hash:
            raise RuntimeError("Completed staging model does not match its selected variant")
        return {
            "metrics": metadata["metrics"],
            "benchmark": benchmark_rows,
            "production_variant": variant,
            "model_sha256": model_hash,
            "model_path": completed_paths[1],
            "staging_path": production_dir,
            "parity": parity,
        }

    if not marker.is_file():
        raise RuntimeError(f"No resumable finalization marker found in {production_dir}")
    for path in (marker, fp32_path, fp16_path, metrics_path):
        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(
                f"Cannot resume incomplete staging; required artifact missing: {path}"
            )

    validation_images = _validation_paths()
    dataset_path = ROOT / "data" / "processed" / "dataset.yaml"
    int8_path = production_dir / "model_int8.onnx"
    _run_int8_experiments(
        fp32_path,
        int8_path,
        dataset_path,
        validation_images,
        int(config["export"]["imgsz"]),
        config,
        production_dir,
        attempt_names={"exclude_detection_head_minmax_qdq_100"},
    )
    variants = {
        "fp32": fp32_path,
        "fp16": fp16_path,
        "int8": int8_path,
    }
    image_size = int(config["export"]["imgsz"])
    onnx_metrics = {
        variant: _evaluate_onnx(
            path,
            validation_images,
            image_size,
            confidence=float(config["export"]["map_confidence"]),
            nms_iou=float(config["export"]["map_nms_iou"]),
        )
        for variant, path in variants.items()
    }
    benchmark_rows = _benchmark(
        variants,
        validation_images,
        image_size,
        onnx_metrics,
        repetitions=int(config["export"]["latency_repetitions"]),
    )
    chosen_variant, decisions = _variant_decisions(
        benchmark_rows,
        max_map_drop=float(config["export"]["max_map_drop"]),
        min_speedup=float(config["export"]["faster_variant_margin"]),
    )
    for row in benchmark_rows:
        baseline = next(
            item
            for item in benchmark_rows
            if item["variant"] == "fp32" and item["provider"] == row["provider"]
        )
        row["mAP_drop"] = round(
            float(baseline["mAP50_95"]) - float(row["mAP50_95"]),
            6,
        )
        row["decision"] = (
            decisions[str(row["variant"])]
            if row["provider"] == "cpu"
            else "Not considered: production serving targets CPU."
        )
    figures_dir = production_dir / "figures"
    _write_benchmark(benchmark_rows, figures_dir)

    production_model = production_dir / "model.onnx"
    shutil.copy2(variants[chosen_variant], production_model)
    selected_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    _write_metadata(
        production_dir,
        name,
        config[name],
        trained_epochs,
        image_size,
        chosen_variant,
        selected_metrics,
        model_sha256=_file_sha256(production_model),
        evaluation_split="validation",
    )
    marker.unlink()
    return {
        "metrics": selected_metrics,
        "benchmark": benchmark_rows,
        "production_variant": chosen_variant,
        "model_sha256": _file_sha256(production_model),
        "model_path": production_model,
        "staging_path": production_dir,
    }


def main() -> None:
    """Evaluate the validation-selected run and prepare production artifacts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", choices=configured_runs(_read_config()))
    parser.add_argument(
        "--force",
        action="store_true",
        help="allow smoke-test runs and test mAP50-95 below 0.05",
    )
    args = parser.parse_args()
    print(
        json.dumps(
            evaluate_and_export(args.name, force=args.force),
            indent=2,
            default=str,
        )
    )


if __name__ == "__main__":
    main()
