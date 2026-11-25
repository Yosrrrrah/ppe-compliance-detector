"""Train a named YOLO experiment, evaluate its validation split, and log artifacts."""

import argparse
import csv
import hashlib
import json
import math
import os
import subprocess
import warnings
from pathlib import Path
from typing import Any

import mlflow
import torch
import yaml
from ultralytics import settings

from src.models.architecture import build_model, describe_model

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENTS = ("baseline", "bigger", "tuned_aug", "rare_boost")


def _read_override(cli_overrides: dict[str, Any] | None) -> dict[str, Any]:
    """Combine JSON environment overrides with explicit CLI overrides."""
    raw_override = os.environ.get("PARAMS_OVERRIDE", "{}")
    try:
        overrides = json.loads(raw_override)
    except json.JSONDecodeError as error:
        raise ValueError("PARAMS_OVERRIDE must contain a JSON object") from error
    if not isinstance(overrides, dict):
        raise ValueError("PARAMS_OVERRIDE must contain a JSON object")
    if cli_overrides:
        overrides.update(cli_overrides)
    return overrides


def _git_commit() -> str | None:
    """Return HEAD's commit hash, or None when the repository has no commit yet."""
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip() if result.returncode == 0 else None


def _training_model_source(model_name: str, run_dir: Path, resume: bool) -> str:
    """Choose the configured pretrained model or a resumable last checkpoint."""
    if not resume:
        return model_name
    checkpoint = run_dir / "weights" / "last.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(
            f"Cannot resume {run_dir.name}: checkpoint not found at {checkpoint}"
        )
    return str(checkpoint)


def _configured_model_name(params: dict[str, Any]) -> str:
    """Return the configured architecture name, not the selected checkpoint filename."""
    return Path(str(params["model"])).stem


def _warn_if_cpu_training(device: str, epochs: int) -> None:
    """Print a prominent warning before long training jobs on CPU."""
    if device == "cpu" and epochs > 5:
        print("\n" + "!" * 76)
        print(f"WARNING: {epochs} training epochs are configured for CPU.")
        print("Use a GPU for real training.")
        print("!" * 76 + "\n")


def _log_epoch_metrics(results_path: Path) -> None:
    """Log every finite numeric training metric against its epoch."""
    if not results_path.is_file():
        raise FileNotFoundError(f"Ultralytics did not write training metrics: {results_path}")
    with results_path.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            step = int(float(row["epoch"]))
            for key, raw_value in row.items():
                if key == "epoch" or raw_value is None or not raw_value.strip():
                    continue
                try:
                    value = float(raw_value)
                except ValueError:
                    continue
                if math.isfinite(value):
                    metric_name = "".join(
                        (
                            character
                            if character.isalnum() or character in {"_", "-", ".", "/", " "}
                            else "_"
                        )
                        for character in key.strip()
                    )
                    mlflow.log_metric(metric_name, value, step=step)


def _validation_metrics(validation: Any, model: Any) -> dict[str, float]:
    """Extract aggregate and per-class AP metrics from Ultralytics validation."""
    box_metrics = validation.box
    metrics = {
        "mAP50": float(box_metrics.map50),
        "mAP50_95": float(box_metrics.map),
        "precision": float(box_metrics.mp),
        "recall": float(box_metrics.mr),
    }
    class_names = model.names
    for class_id, average_precision in enumerate(box_metrics.maps):
        if isinstance(class_names, dict):
            class_name = class_names.get(class_id, str(class_id))
        else:
            class_name = class_names[class_id]
        metric_name = "".join(
            character if character.isalnum() or character == "_" else "_"
            for character in str(class_name)
        )
        metrics[f"AP_{metric_name}"] = float(average_precision)
    return metrics


def _log_artifacts(run_dir: Path, validation_dir: Path, best_weights: Path) -> None:
    """Log training outputs, validation plots, representative batches, and weights."""
    required = {
        "results.csv": run_dir / "results.csv",
        "best.pt": best_weights,
    }
    for artifact_name, artifact_path in required.items():
        if not artifact_path.is_file():
            raise FileNotFoundError(f"Required training artifact is missing: {artifact_path}")
        mlflow.log_artifact(str(artifact_path), artifact_path="training")

    plots = []
    for search_dir in (run_dir, validation_dir):
        if search_dir.exists():
            plots.extend(
                path
                for path in search_dir.rglob("*")
                if path.suffix.lower() in {".png", ".jpg", ".jpeg"}
                and (
                    path.name.lower()
                    in {
                        "confusion_matrix.png",
                        "confusion_matrix_normalized.png",
                        "boxpr_curve.png",
                        "boxf1_curve.png",
                        "pr_curve.png",
                        "f1_curve.png",
                    }
                    or path.name.lower().startswith(("train_batch", "val_batch"))
                )
            )
    logged_paths = set()
    for plot_path in plots:
        if plot_path in logged_paths:
            continue
        logged_paths.add(plot_path)
        category = "batches" if "batch" in plot_path.name.lower() else "plots"
        mlflow.log_artifact(str(plot_path), artifact_path=category)


def train(
    name: str,
    cli_overrides: dict[str, Any] | None = None,
    resume: bool = False,
) -> dict[str, float]:
    """Train one experiment, validate on val only, and log measured results."""
    if name not in EXPERIMENTS:
        raise ValueError(f"Unknown experiment {name!r}; choose from {', '.join(EXPERIMENTS)}")

    with (ROOT / "params.yaml").open(encoding="utf-8") as file:
        config: dict[str, Any] = yaml.safe_load(file)
    section_params = config[name]
    overrides = _read_override(cli_overrides)
    params = {**section_params, **overrides}
    seed = int(config["data"]["seed"])
    device = "0" if torch.cuda.is_available() else "cpu"
    _warn_if_cpu_training(device, int(params.get("epochs", 0)))
    training_params = {
        key: value
        for key, value in params.items()
        if key not in {"model", "device", "seed", "deterministic"}
        and not key.startswith("oversample_")
    }
    data_config = training_params.pop("data", None)
    if data_config is None:
        dataset_name = (
            "dataset_oversampled.yaml" if params.get("oversample_rare", False) else "dataset.yaml"
        )
        data_config = ROOT / "data" / "processed" / dataset_name

    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")
    os.environ["MLFLOW_TRACKING_URI"] = tracking_uri
    if tracking_uri.startswith("file://"):
        os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("ppe-detection")
    settings.update({"mlflow": False})

    run_dir = ROOT / "models" / name
    model_source = _training_model_source(str(params["model"]), run_dir, resume)
    model = build_model(model_source)
    best_weights = run_dir / "weights" / "best.pt"
    with mlflow.start_run(run_name=name):
        mlflow.log_params(
            {
                key: value
                for key, value in {
                    **params,
                    "seed": seed,
                    "deterministic": True,
                    "device": device,
                    "data": str(data_config),
                    "resume": resume,
                }.items()
                if value is not None
            }
        )
        mlflow.log_artifact(str(ROOT / "params.yaml"), artifact_path="config")

        commit_hash = _git_commit()
        if commit_hash is None:
            warnings.warn("git rev-parse HEAD found no commit; logging git_commit=uncommitted")
            mlflow.set_tag("git_commit", "uncommitted")
        else:
            mlflow.set_tag("git_commit", commit_hash)

        dvc_lock = ROOT / "dvc.lock"
        if dvc_lock.is_file():
            lock_hash = hashlib.sha256(dvc_lock.read_bytes()).hexdigest()
            mlflow.set_tag("dvc_lock_sha256", lock_hash)

        summary_path = ROOT / "reports" / "data_summary.json"
        if not summary_path.is_file():
            raise FileNotFoundError(f"Dataset summary is required for training: {summary_path}")
        with summary_path.open(encoding="utf-8") as file:
            dataset_summary = json.load(file)
        mlflow.log_dict(dataset_summary, "dataset_summary.json")
        summary_params = {
            f"dataset_{split}_{metric}": count
            for split, values in dataset_summary.get("images_per_split", {}).items()
            for metric, count in (("images", values),)
        }
        summary_params.update(
            {
                f"dataset_{split}_boxes": count
                for split, count in dataset_summary.get("boxes_per_split", {}).items()
            }
        )
        if summary_params:
            mlflow.log_params(summary_params)

        if resume:
            model.train(
                resume=True,
                data=str(data_config),
                device=device,
                save_dir=str(run_dir),
                plots=True,
            )
        else:
            model.train(
                data=str(data_config),
                project=str(ROOT / "models"),
                name=name,
                exist_ok=True,
                seed=seed,
                deterministic=True,
                device=device,
                plots=True,
                **training_params,
            )
        if not best_weights.is_file():
            raise FileNotFoundError(f"Training did not produce best weights: {best_weights}")

        trained_model = build_model(str(best_weights))
        description = describe_model(trained_model)
        mlflow.log_params(
            {
                "model_name": _configured_model_name(params),
                "model_parameters": description["parameters"],
                "model_gflops": description["gflops"],
                "model_classes": description["classes"],
            }
        )
        mlflow.log_dict(description, "model_description.json")

        validation = trained_model.val(
            data=str(ROOT / "data" / "processed" / "dataset.yaml"),
            split="val",
            imgsz=int(training_params.get("imgsz", 640)),
            device=device,
            plots=True,
            project=str(ROOT / "models"),
            name=f"{name}_val",
            exist_ok=True,
        )
        metrics = _validation_metrics(validation, trained_model)
        mlflow.log_metrics(metrics)
        validation_dir = ROOT / "models" / f"{name}_val"
        _log_epoch_metrics(run_dir / "results.csv")
        _log_artifacts(
            run_dir,
            validation_dir,
            best_weights,
        )

    metrics_dir = ROOT / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    with (metrics_dir / f"{name}.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)
    return metrics


def _parse_cli_overrides(values: list[str]) -> dict[str, Any]:
    """Parse repeated key=value options with YAML scalar conversion."""
    overrides = {}
    for value in values:
        key, separator, raw_value = value.partition("=")
        if not separator or not key.strip():
            raise ValueError(f"Override must use key=value syntax: {value!r}")
        overrides[key.strip()] = yaml.safe_load(raw_value)
    return overrides


def main() -> None:
    """Parse experiment, resume option, and optional local parameter overrides."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True, choices=EXPERIMENTS)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="continue the named run from models/<name>/weights/last.pt",
    )
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override a parameter for a local run (repeatable)",
    )
    args = parser.parse_args()
    train(args.name, _parse_cli_overrides(args.override), resume=args.resume)


if __name__ == "__main__":
    main()
