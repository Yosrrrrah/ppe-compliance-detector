"""Evaluate trained PPE models, export production ONNX variants, and benchmark them."""

import argparse
import csv
import json
import os
import random
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import mlflow
import numpy as np
import onnx
import onnxruntime as ort
import yaml
from mlflow.tracking import MlflowClient
from onnxconverter_common import float16
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quantize_static,
)
from ultralytics import YOLO

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib.pyplot as plt  # noqa: E402

from backend.app.inference import postprocess_yolo_output, preprocess_image  # noqa: E402
from src.models.architecture import CLASS_NAMES, VIOLATION_CLASS_IDS  # noqa: E402
from src.utils.visualize import save_side_by_side  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RUN_NAMES = ("baseline", "bigger", "tuned_aug", "rare_boost")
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
    if "mAP50_95" not in metrics:
        raise ValueError("Test metrics do not contain mAP50_95")
    map50_95 = float(metrics["mAP50_95"])
    if map50_95 < 0.05 and not force:
        raise RuntimeError(
            f"Test mAP50-95 ({map50_95:.4f}) is below the minimum 0.05. "
            "Retrain or pass --force to override."
        )
    return map50_95


def _test_paths() -> list[Path]:
    """Resolve the configured test image paths."""
    dataset_file = ROOT / "data" / "processed" / "dataset.yaml"
    with dataset_file.open(encoding="utf-8") as file:
        dataset_config = yaml.safe_load(file)
    dataset_root = Path(dataset_config.get("path", "."))
    if not dataset_root.is_absolute():
        dataset_root = ROOT / dataset_root
    test_entry = dataset_config.get("test")
    if not test_entry:
        raise ValueError(f"No test split configured in {dataset_file}")
    test_path = Path(test_entry)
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
        raise FileNotFoundError(f"Configured test images were not found: {test_path}")
    if not paths:
        raise ValueError(f"No test images found in {test_path}")
    return paths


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


def _write_test_reports(
    results: Any,
    metrics: dict[str, float],
    per_class: dict[int, float],
    figures_dir: Path,
) -> None:
    """Write JSON/CSV metrics and copy standard Ultralytics evaluation plots."""
    metrics_dir = ROOT / "metrics"
    reports_dir = ROOT / "reports"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    metrics_with_ap = {
        **metrics,
        **{f"AP_{CLASS_NAMES[class_id]}": ap for class_id, ap in per_class.items()},
    }
    (metrics_dir / "test.json").write_text(json.dumps(metrics_with_ap, indent=2), encoding="utf-8")
    with (reports_dir / "test_per_class.csv").open("w", newline="", encoding="utf-8") as file:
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
) -> tuple[dict[str, float], dict[int, float], Any, YOLO]:
    """Run Ultralytics validation on the reserved test split."""
    model = YOLO(str(weights))
    results = model.val(
        data=str(dataset_path),
        split="test",
        imgsz=imgsz,
        plots=True,
        project=str(figures_dir / "runs"),
        name=f"{run_name}_test",
        exist_ok=True,
    )
    metrics, per_class = _validation_metrics(results)
    observed_classes = {
        target["class_id"]
        for image_path in _test_paths()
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
        rng = random.Random(seed)
        chosen = rng.sample(train_images, min(count, len(train_images)))
        self.samples = []
        for image_path in chosen:
            image = cv2.imread(str(image_path))
            if image is None:
                raise ValueError(f"Could not read calibration image {image_path}")
            tensor, _, _ = preprocess_image(image, image_size)
            self.samples.append({"images": tensor})
        self.index = 0

    def get_next(self) -> dict[str, np.ndarray] | None:
        """Return the next preprocessed calibration tensor."""
        if self.index >= len(self.samples):
            return None
        sample = self.samples[self.index]
        self.index += 1
        return sample

    def rewind(self) -> None:
        """Restart iteration for calibration passes."""
        self.index = 0


def _export_variants(
    weights: Path, production_dir: Path, dataset_path: Path, config: dict[str, Any]
) -> dict[str, Path]:
    """Export FP32, converted FP16, and statically quantized INT8 ONNX files."""
    export_params = config["export"]
    imgsz = int(export_params["imgsz"])
    model = YOLO(str(weights))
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
    calibration_reader = _CalibrationReader(
        dataset_path,
        imgsz,
        int(export_params["calib_images"]),
        int(config["data"]["seed"]),
    )
    quantize_static(
        str(fp32),
        str(int8_path),
        calibration_data_reader=calibration_reader,
        quant_format=QuantFormat.QDQ,
        per_channel=True,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
    )
    for path in (fp32, fp16_path, int8_path):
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
) -> dict[str, Any]:
    """Evaluate an ONNX variant with serving preprocessing, NMS, and COCO-style AP."""
    session = ort.InferenceSession(str(model_path), providers=[provider, "CPUExecutionProvider"])
    model_input = session.get_inputs()[0]
    all_predictions: dict[Path, list[dict[str, Any]]] = {}
    all_ground_truth: dict[Path, list[dict[str, Any]]] = {}
    for image_path in test_images:
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Could not read test image {image_path}")
        tensor, scale, padding = preprocess_image(image, image_size)
        output = session.run(None, {model_input.name: tensor})[0]
        all_predictions[image_path] = postprocess_yolo_output(
            output,
            image.shape[:2],
            scale,
            padding,
            confidence=0.001,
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


def _benchmark(
    variants: dict[str, Path],
    test_images: list[Path],
    image_size: int,
    metrics_by_variant: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Measure ONNX accuracy, model size, and p50/p95 latency by provider."""
    providers = ["CPUExecutionProvider"]
    available = ort.get_available_providers()
    if "CUDAExecutionProvider" in available:
        providers.insert(0, "CUDAExecutionProvider")
    rows = []
    for variant, model_path in variants.items():
        accuracy = metrics_by_variant[variant]
        image = cv2.imread(str(test_images[0]))
        if image is None:
            raise ValueError(f"Could not read benchmark image {test_images[0]}")
        tensor, scale, padding = preprocess_image(image, image_size)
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
            for _ in range(10):
                output = session.run(None, {input_name: tensor})[0]
                postprocess_yolo_output(output, image.shape[:2], scale, padding)
            timings = []
            for _ in range(100):
                started = time.perf_counter()
                output = session.run(None, {input_name: tensor})[0]
                postprocess_yolo_output(output, image.shape[:2], scale, padding)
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
    reports_dir = ROOT / "reports"
    with (reports_dir / "benchmark.csv").open("w", newline="", encoding="utf-8") as file:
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


def _choose_production_variant(rows: list[dict[str, Any]]) -> str:
    """Choose the quickest CPU variant within 1.5 mAP points of FP32."""
    cpu_rows = [row for row in rows if row["provider"] == "cpu"]
    fp32 = next(row for row in cpu_rows if row["variant"] == "fp32")
    allowed_floor = fp32["mAP50_95"] - 0.015
    eligible = [row for row in cpu_rows if row["mAP50_95"] >= allowed_floor]
    if not eligible:
        raise RuntimeError("No ONNX variant meets the allowed FP32 accuracy drop")
    return min(eligible, key=lambda row: row["latency_p50_ms"])["variant"]


def _write_metadata(
    production_dir: Path,
    run_name: str,
    run_params: dict[str, Any],
    trained_epochs: int,
    imgsz: int,
    variant: str,
    metrics: dict[str, float],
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
        "trained_on": {"dataset": "Ultralytics Construction-PPE", "license": "CC BY 4.0"},
        "git_commit": _git_commit(),
        "evaluation_run": run_name,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    (production_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def evaluate_and_export(
    name: str,
    promote: bool = False,
    force: bool = False,
    precomputed_evaluations: (
        dict[str, tuple[dict[str, float], dict[int, float], Any, YOLO]] | None
    ) = None,
) -> dict[str, Any]:
    """Evaluate one run, compare available runs, export and register production ONNX."""
    config = _read_config()
    models_dir = ROOT / "models"
    _reject_smoke_run(name, models_dir)
    trained_epochs, _ = _check_training_epochs(name, config, models_dir, force=force)
    imgsz = int(config["export"]["imgsz"])
    dataset_path = ROOT / "data" / "processed" / "dataset.yaml"
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Prepared dataset is missing: {dataset_path}")
    test_images = _test_paths()
    reports_dir = ROOT / "reports"
    figures_dir = reports_dir / "figures"
    production_dir = ROOT / "models" / "production"

    chosen_weights = ROOT / "models" / name / "weights" / "best.pt"
    if not chosen_weights.is_file():
        raise FileNotFoundError(f"Model weights not found for {name}: {chosen_weights}")

    comparison_rows = []
    results_by_name = {}
    models_by_name = {}
    for run_name in RUN_NAMES:
        weights = ROOT / "models" / run_name / "weights" / "best.pt"
        if not weights.is_file():
            continue
        cached_evaluation = (
            precomputed_evaluations.get(run_name) if precomputed_evaluations else None
        )
        if cached_evaluation:
            overall, per_class, results, model = cached_evaluation
        else:
            overall, per_class, results, model = _evaluate_pt_model(
                run_name, weights, dataset_path, imgsz, figures_dir
            )
        row = {"run": run_name, **overall}
        row.update(
            {
                f"AP_{CLASS_NAMES[class_id]}": per_class.get(class_id, "")
                for class_id in range(len(CLASS_NAMES))
            }
        )
        comparison_rows.append(row)
        results_by_name[run_name] = (overall, per_class, results)
        models_by_name[run_name] = model
    if name not in results_by_name:
        raise RuntimeError(f"Selected model run was not evaluated: {name}")

    metrics, per_class, selected_results = results_by_name[name]
    _check_test_map50_95(metrics, force=force)
    _write_test_reports(selected_results, metrics, per_class, figures_dir)
    _write_comparison(comparison_rows, figures_dir)
    _write_error_analysis(models_by_name[name], test_images, figures_dir)

    production_dir.mkdir(parents=True, exist_ok=True)
    variants = _export_variants(chosen_weights, production_dir, dataset_path, config)
    onnx_metrics = {
        variant: _evaluate_onnx(path, test_images, imgsz) for variant, path in variants.items()
    }
    benchmark_rows = _benchmark(variants, test_images, imgsz, onnx_metrics)
    _write_benchmark(benchmark_rows, figures_dir)
    chosen_variant = _choose_production_variant(benchmark_rows)
    production_model = production_dir / "model.onnx"
    shutil.copy2(variants[chosen_variant], production_model)

    selected_metrics = {
        **metrics,
        **{f"AP_{CLASS_NAMES[class_id]}": value for class_id, value in per_class.items()},
    }
    _write_metadata(
        production_dir,
        name,
        config[name],
        trained_epochs,
        imgsz,
        chosen_variant,
        selected_metrics,
    )

    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")
    os.environ["MLFLOW_TRACKING_URI"] = tracking_uri
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("ppe-detection")
    with mlflow.start_run(run_name="evaluation"):
        mlflow.log_params({"evaluation_run": name, "production_variant": chosen_variant})
        mlflow.log_metrics(metrics)
        mlflow.log_metrics(
            {
                f"AP_{CLASS_NAMES[class_id]}": average_precision
                for class_id, average_precision in per_class.items()
            }
        )
        mlflow.log_artifact(str(reports_dir / "comparison.csv"), artifact_path="reports")
        mlflow.log_artifact(str(reports_dir / "test_per_class.csv"), artifact_path="reports")
        mlflow.log_artifact(str(reports_dir / "benchmark.csv"), artifact_path="reports")
        for artifact_dir in (figures_dir, production_dir):
            mlflow.log_artifacts(str(artifact_dir), artifact_path=artifact_dir.name)

        model_info = mlflow.onnx.log_model(
            onnx.load(str(production_model)),
            artifact_path="registered_model",
            registered_model_name="ppe-detector",
        )
    registry_client = MlflowClient(tracking_uri=tracking_uri)
    versions = registry_client.search_model_versions("name = 'ppe-detector'")
    if not versions:
        raise RuntimeError("MLflow did not create the ppe-detector model version")
    version = max(versions, key=lambda entry: int(entry.version))
    registry_client.set_registered_model_alias("ppe-detector", "staging", version.version)
    if promote:
        registry_client.set_registered_model_alias("ppe-detector", "production", version.version)

    return {
        "metrics": selected_metrics,
        "benchmark": benchmark_rows,
        "production_variant": chosen_variant,
        "model_version": version.version,
        "model_uri": getattr(model_info, "model_uri", None),
    }


def main() -> None:
    """Parse evaluation run and optional model-promotion flag."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True, choices=RUN_NAMES)
    parser.add_argument(
        "--promote",
        action="store_true",
        help="also move the MLflow production alias to this model version",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="allow smoke-test runs and test mAP50-95 below 0.05",
    )
    args = parser.parse_args()
    print(
        json.dumps(
            evaluate_and_export(args.name, promote=args.promote, force=args.force),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
