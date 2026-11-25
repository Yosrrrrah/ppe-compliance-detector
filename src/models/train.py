"""Train a named YOLO experiment, evaluate its validation split, and log artifacts."""

import argparse
import csv
import contextlib
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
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


def _is_smoke_run(params: dict[str, Any], requested: bool = False) -> bool:
    """Keep explicitly tiny runs out of production model and metric directories."""
    return requested or int(params.get("epochs", 0)) < 5 or int(params.get("imgsz", 0)) < 320


def _training_run_dir(name: str, smoke: bool) -> Path:
    """Return a run directory segregated from production training artifacts."""
    models_dir = ROOT / "models"
    if smoke:
        models_dir = models_dir / "_smoke"
    return models_dir / name


def _resolve_dataset_root(dataset_config: dict[str, Any], dataset_yaml: Path) -> Path:
    """Resolve the data root declared by a dataset YAML relative to the repository."""
    configured_root = Path(str(dataset_config.get("path", ".")))
    if configured_root.is_absolute():
        return configured_root
    root_candidate = ROOT / configured_root
    if root_candidate.exists():
        return root_candidate
    return dataset_yaml.parent / configured_root


def _split_image_paths(
    dataset_config: dict[str, Any],
    dataset_root: Path,
    dataset_yaml: Path,
    split: str,
) -> list[Path]:
    """Read image paths for a directory or list-backed dataset split."""
    split_entry = Path(str(dataset_config[split]))
    if not split_entry.is_absolute():
        split_entry = dataset_root / split_entry
    if split_entry.is_dir():
        return sorted(
            path
            for path in split_entry.iterdir()
            if path.suffix.lower() in {".bmp", ".jpeg", ".jpg", ".png"}
        )
    if split_entry.is_file():
        paths = []
        for line in split_entry.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            image_path = Path(line.strip())
            if not image_path.is_absolute():
                image_path = dataset_root / image_path
            paths.append(image_path)
        return paths
    raise FileNotFoundError(f"Dataset {split} split not found: {split_entry} ({dataset_yaml})")


def _build_smoke_dataset_yaml(source_yaml: Path, run_dir: Path) -> Path:
    """Copy a small train/validation subset and write its YAML under the smoke run."""
    if not source_yaml.is_file():
        raise FileNotFoundError(f"Smoke-test dataset YAML not found: {source_yaml}")
    with source_yaml.open(encoding="utf-8") as file:
        source_config = yaml.safe_load(file)
    if not isinstance(source_config, dict):
        raise ValueError(f"Invalid dataset configuration: {source_yaml}")

    source_root = _resolve_dataset_root(source_config, source_yaml)
    dataset_dir = run_dir / "data"
    split_limits = {"train": 20, "val": 4}
    for split, limit in split_limits.items():
        image_paths = _split_image_paths(source_config, source_root, source_yaml, split)
        if not image_paths:
            raise ValueError(f"Smoke-test dataset has no {split} images: {source_yaml}")
        for image_path in image_paths[:limit]:
            image_destination = dataset_dir / "images" / split / image_path.name
            label_destination = dataset_dir / "labels" / split / f"{image_path.stem}.txt"
            image_destination.parent.mkdir(parents=True, exist_ok=True)
            label_destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(image_path, image_destination)
            source_label = source_root / "labels" / split / f"{image_path.stem}.txt"
            if source_label.is_file():
                shutil.copy2(source_label, label_destination)
            else:
                label_destination.write_text("", encoding="utf-8")

    try:
        relative_data_dir = dataset_dir.relative_to(ROOT).as_posix()
    except ValueError as error:
        raise ValueError("Smoke-test output must be located under the repository root") from error
    smoke_config = {
        "path": relative_data_dir,
        "train": "images/train",
        "val": "images/val",
        "test": "images/val",
        "nc": source_config.get("nc", len(source_config.get("names", []))),
        "names": source_config.get("names"),
    }
    dataset_yaml = run_dir / "dataset.yaml"
    dataset_yaml.parent.mkdir(parents=True, exist_ok=True)
    with dataset_yaml.open("w", encoding="utf-8") as file:
        yaml.safe_dump(smoke_config, file, sort_keys=False)
    return dataset_yaml


def _validate_full_training_dataset(dataset_yaml: Path | str) -> Path:
    """Require production runs to use one of the prepared dataset definitions."""
    candidate = Path(dataset_yaml)
    if not candidate.is_absolute():
        candidate = ROOT / candidate
    allowed = {
        (ROOT / "data" / "processed" / "dataset.yaml").resolve(),
        (ROOT / "data" / "processed" / "dataset_oversampled.yaml").resolve(),
    }
    if candidate.resolve() not in allowed:
        raise ValueError(
            "Full training requires data/processed/dataset.yaml or "
            "data/processed/dataset_oversampled.yaml"
        )
    if not candidate.is_file():
        raise FileNotFoundError(f"Prepared dataset YAML is missing: {candidate}")
    return candidate


def _dataset_yaml_argument(dataset_yaml: Path) -> str:
    """Pass and record a repository-relative dataset YAML path."""
    try:
        return dataset_yaml.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError as error:
        raise ValueError("Dataset YAML must be located under the repository root") from error


class _Tee:
    """Write console output both to the terminal and the run's training log."""

    def __init__(self, console: Any, log_file: Any) -> None:
        self.console = console
        self.log_file = log_file

    def write(self, text: str) -> int:
        self.console.write(text)
        self.log_file.write(text)
        self.flush()
        return len(text)

    def flush(self) -> None:
        self.console.flush()
        self.log_file.flush()

    def isatty(self) -> bool:
        return bool(getattr(self.console, "isatty", lambda: False)())

    @property
    def encoding(self) -> str:
        return str(getattr(self.console, "encoding", "utf-8"))

    def fileno(self) -> int:
        return int(self.console.fileno())


@contextlib.contextmanager
def _tee_training_output(log_path: Path):
    """Capture standard output and error without hiding either from the terminal."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log_file:
        tee = _Tee(sys.stdout, log_file)
        with contextlib.redirect_stdout(tee), contextlib.redirect_stderr(tee):
            yield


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
    for filename in ("args.yaml", "train.log"):
        artifact_path = run_dir / filename
        if artifact_path.is_file():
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


def _train(
    name: str,
    cli_overrides: dict[str, Any] | None = None,
    resume: bool = False,
    smoke: bool = False,
) -> dict[str, float]:
    """Train one experiment, validate on val only, and log measured results."""
    if name not in EXPERIMENTS:
        raise ValueError(f"Unknown experiment {name!r}; choose from {', '.join(EXPERIMENTS)}")

    with (ROOT / "params.yaml").open(encoding="utf-8") as file:
        config: dict[str, Any] = yaml.safe_load(file)
    section_params = config[name]
    overrides = _read_override(cli_overrides)
    params = {**section_params, **overrides}
    smoke = _is_smoke_run(params, smoke)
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
    if smoke:
        run_dir = _training_run_dir(name, smoke=True)
        data_config = _build_smoke_dataset_yaml(Path(data_config), run_dir)
    else:
        data_config = _validate_full_training_dataset(data_config)
    dataset_yaml_argument = _dataset_yaml_argument(Path(data_config))

    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")
    os.environ["MLFLOW_TRACKING_URI"] = tracking_uri
    if tracking_uri.startswith("file://"):
        os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("ppe-detection-smoke" if smoke else "ppe-detection")
    settings.update({"mlflow": False})

    run_dir = _training_run_dir(name, smoke=smoke)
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
                    "data": dataset_yaml_argument,
                    "resume": resume,
                }.items()
                if value is not None
            }
        )
        mlflow.set_tag("dataset_yaml_path", dataset_yaml_argument)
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
                data=dataset_yaml_argument,
                device=device,
                save_dir=str(run_dir),
                plots=True,
            )
        else:
            model.train(
                data=dataset_yaml_argument,
                project=str(run_dir.parent),
                name=run_dir.name,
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
            data=dataset_yaml_argument,
            split="val",
            imgsz=int(training_params.get("imgsz", 640)),
            device=device,
            plots=True,
            project=str(run_dir if smoke else ROOT / "models"),
            name="validation" if smoke else f"{name}_val",
            exist_ok=True,
        )
        metrics = _validation_metrics(validation, trained_model)
        mlflow.log_metrics(metrics)
        validation_dir = run_dir / "validation" if smoke else ROOT / "models" / f"{name}_val"
        _log_epoch_metrics(run_dir / "results.csv")
        _log_artifacts(
            run_dir,
            validation_dir,
            best_weights,
        )

    metrics_dir = ROOT / "metrics"
    if smoke:
        metrics_dir = metrics_dir / "_smoke"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    with (metrics_dir / f"{name}.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)
    return metrics


def train(
    name: str,
    cli_overrides: dict[str, Any] | None = None,
    resume: bool = False,
    smoke: bool = False,
) -> dict[str, float]:
    """Select an isolated output directory and tee the full run console log."""
    if name not in EXPERIMENTS:
        raise ValueError(f"Unknown experiment {name!r}; choose from {', '.join(EXPERIMENTS)}")
    with (ROOT / "params.yaml").open(encoding="utf-8") as file:
        config: dict[str, Any] = yaml.safe_load(file)
    params = {**config[name], **_read_override(cli_overrides)}
    smoke = _is_smoke_run(params, smoke)
    if not smoke:
        dataset_name = (
            "dataset_oversampled.yaml" if params.get("oversample_rare", False) else "dataset.yaml"
        )
        _validate_full_training_dataset(
            params.get("data", ROOT / "data" / "processed" / dataset_name)
        )
    run_dir = _training_run_dir(name, smoke=smoke)
    with _tee_training_output(run_dir / "train.log"):
        return _train(name, cli_overrides, resume=resume, smoke=smoke)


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
    """Parse experiment, smoke/resume options, and local parameter overrides."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True, choices=EXPERIMENTS)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="continue the named run from models/<name>/weights/last.pt",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="force a tiny run into models/_smoke with its own dataset subset",
    )
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override a parameter for a local run (repeatable)",
    )
    args = parser.parse_args()
    train(
        args.name,
        _parse_cli_overrides(args.override),
        resume=args.resume,
        smoke=args.smoke,
    )


if __name__ == "__main__":
    main()
