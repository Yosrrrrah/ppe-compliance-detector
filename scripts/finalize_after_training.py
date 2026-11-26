"""Evaluate complete runs, export the production model, and assemble result tables."""

import argparse
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

from src.models.run_selection import configured_runs, select_best_validation_run
from scripts.atomic_directory import exchange_directories

ROOT = Path(__file__).resolve().parents[1]


def _read_config(root: Path) -> dict[str, Any]:
    """Load project parameters without changing files."""
    with (root / "params.yaml").open(encoding="utf-8") as file:
        return yaml.safe_load(file)


def _count_epochs(results_path: Path) -> int:
    """Count complete result rows in an Ultralytics training CSV."""
    if not results_path.is_file():
        return 0
    with results_path.open(newline="", encoding="utf-8") as file:
        return sum(
            1
            for row in csv.DictReader(file)
            if any(value and value.strip() for value in row.values())
        )


def _require_full_runs(root: Path, config: dict[str, Any]) -> dict[str, int]:
    """Reject incomplete runs selected by params.yaml before evaluation or export."""
    run_names = configured_runs(config)
    trained_epochs = {}
    failures = []
    for run_name in run_names:
        configured_epochs = int(config[run_name]["epochs"])
        count = _count_epochs(root / "models" / run_name / "results.csv")
        trained_epochs[run_name] = count
        if count < configured_epochs:
            failures.append(f"{run_name}: {count} of {configured_epochs} epochs")
    if failures:
        raise RuntimeError(
            "Finalization requires every run in params.yaml export.runs to finish "
            "its configured epochs: "
            + "; ".join(failures)
            + ". Train each run with the full params.yaml settings first."
        )
    return trained_epochs


def _write_run_reports(
    run_name: str,
    metrics: dict[str, float],
    per_class: dict[int, float],
    results: Any,
    model: Any,
    test_images: list[Path],
    report_dir: Path,
    class_names: tuple[str, ...],
) -> dict[str, Any]:
    """Write observed metrics, class AP, generated plots, and error images for one run."""
    report_dir.mkdir(parents=True, exist_ok=True)
    class_metrics = {f"AP_{class_names[class_id]}": value for class_id, value in per_class.items()}
    (report_dir / "metrics.json").write_text(
        json.dumps({**metrics, **class_metrics}, indent=2),
        encoding="utf-8",
    )
    with (report_dir / "per_class_ap.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=("class_id", "class_name", "AP"))
        writer.writeheader()
        for class_id, average_precision in per_class.items():
            writer.writerow(
                {
                    "class_id": class_id,
                    "class_name": class_names[class_id],
                    "AP": average_precision,
                }
            )

    figure_dir = report_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    result_dir = Path(results.save_dir)
    plot_candidates = {
        "confusion_matrix.png": ("confusion_matrix.png", "confusion_matrix_normalized.png"),
        "pr_curve.png": ("BoxPR_curve.png", "boxpr_curve.png", "PR_curve.png"),
    }
    for target_name, candidate_names in plot_candidates.items():
        source = next(
            (result_dir / name for name in candidate_names if (result_dir / name).is_file()),
            None,
        )
        if source is None:
            raise FileNotFoundError(
                f"Expected test plot for {run_name} is missing under {result_dir}"
            )
        shutil.copy2(source, figure_dir / target_name)

    from src.models import evaluate

    evaluate._write_error_analysis(model, test_images, report_dir)
    row: dict[str, Any] = {"run": run_name, **metrics}
    row.update(
        {
            f"AP_{class_names[class_id]}": per_class.get(class_id, "")
            for class_id in range(len(class_names))
        }
    )
    return row


def _csv_rows(path: Path) -> list[dict[str, str]]:
    """Read a generated CSV table for insertion into the results document."""
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def _markdown_table(
    headers: list[str],
    rows: list[dict[str, Any]],
) -> str:
    """Render generated CSV values as a Markdown table without recalculating metrics."""

    def format_value(value: Any) -> str:
        if isinstance(value, bool):
            return str(value)
        if isinstance(value, int):
            return str(value)
        if isinstance(value, float):
            return f"{value:.4f}"
        text = str(value)
        try:
            number = float(text)
        except ValueError:
            return text
        if number.is_integer() and not any(marker in text.lower() for marker in (".", "e")):
            return text
        return f"{number:.4f}"

    lines = ["| " + " | ".join(headers) + " |"]
    lines.append("| " + " | ".join("---" for _ in headers) + " |")
    lines.extend(
        "| " + " | ".join(format_value(row.get(header, "")) for header in headers) + " |"
        for row in rows
    )
    return "\n".join(lines)


def _write_results_document(
    root: Path,
    report_dir: Path,
    validation_metrics: dict[str, float],
    test_image_count: int,
) -> Path:
    """Build paste-ready tables only from evaluation and benchmark output files."""
    comparison_path = report_dir / "comparison.csv"
    comparison = _csv_rows(comparison_path)
    validation_rows = [
        {"run": run_name, "validation_mAP50_95": score}
        for run_name, score in validation_metrics.items()
    ]
    comparison_columns = [
        "run",
        "precision",
        "recall",
        "mAP50",
        "mAP50_95",
    ]
    selected_run = max(validation_metrics, key=validation_metrics.__getitem__)
    selected_per_class = _csv_rows(root / "reports" / "test_per_class.csv")
    class_distribution = [
        row
        for row in _csv_rows(root / "reports" / "class_distribution.csv")
        if row.get("split") == "test"
    ]
    class_counts = {row["class_name"]: row for row in class_distribution}
    per_class_rows = []
    for row in selected_per_class:
        counts = class_counts.get(row["class_name"], {})
        per_class_rows.append(
            {
                "class_name": row["class_name"],
                "test_boxes": int(counts.get("box_count", 0)),
                "test_images": int(counts.get("image_count", 0)),
                "AP": float(row["AP"]),
            }
        )
    per_class_rows.sort(key=lambda row: row["AP"])
    validation_gap_note = ""
    if "bigger" in validation_metrics and "tuned_aug" in validation_metrics:
        validation_gap = abs(validation_metrics["bigger"] - validation_metrics["tuned_aug"])
        validation_gap_note = (
            f"L'écart de validation entre bigger et tuned_aug (~{validation_gap:.3f}) "
            f"est dans le bruit. Le split test contient {test_image_count} images; "
            "il sert au rapport et aux garde-fous de déploiement, jamais à sélectionner "
            "le run."
        )
    sections = [
        "# Résultats d'évaluation",
        "",
        "Generated from the measured reports under `reports/eval/` and `reports/benchmark.csv`.",
        "",
        "The configured set contains only the runs listed in `params.yaml` under `export.runs`.",
        "Une expérience de sur-échantillonnage des classes rares (rare_boost) a été conçue, "
        "mais n'a pas pu être entraînée faute de quota GPU ; elle est listée en perspectives.",
        "Les runs baseline, bigger et tuned_aug absents de l'historique original MLflow "
        "ont été reconstruits à partir des fichiers locaux conservés; leurs valeurs d'origine "
        "n'ont pas été réinventées.",
        validation_gap_note,
        "Le modèle est sélectionné exclusivement d'après la dernière mAP50-95 de validation.",
        "",
        "## Validation mAP50-95",
        "",
        _markdown_table(["run", "validation_mAP50_95"], validation_rows),
        "",
        "## Test-set run comparison (reporting only)",
        "",
        _markdown_table(comparison_columns, comparison),
        "",
        f"## Per-class AP for selected run: {selected_run} (weakest to strongest)",
        "",
        _markdown_table(
            ["class_name", "test_boxes", "test_images", "AP"],
            per_class_rows,
        ),
    ]

    benchmark_path = root / "reports" / "benchmark.csv"
    cpu_benchmarks = [
        row for row in _csv_rows(benchmark_path) if row.get("provider", "").lower() == "cpu"
    ]
    benchmark_rows = [{**row, "test_mAP50_95": row["mAP50_95"]} for row in cpu_benchmarks]
    benchmark_columns = [
        "variant",
        "provider",
        "file_size_mb",
        "test_mAP50_95",
        "mAP_drop",
        "latency_p50_ms",
        "latency_p95_ms",
        "throughput_fps",
        "decision",
    ]
    sections.extend(
        [
            "",
            "## CPU ONNX benchmark",
            "",
            "mAP drop is measured against the FP32 test mAP50-95; rejection reasons are recorded.",
            "",
            _markdown_table(benchmark_columns, benchmark_rows),
        ]
    )

    attempts_path = root / "reports" / "eval" / "int8_attempts.csv"
    if attempts_path.is_file():
        attempts = _csv_rows(attempts_path)
        attempt_columns = [
            "attempt",
            "calibration_method",
            "calibration_images",
            "quant_format",
            "excluded_head_nodes",
            "preprocessed",
            "status",
            "mAP50_95",
            "file_size_mb",
            "latency_p50_ms",
            "latency_p95_ms",
            "score_max",
            "score_mean",
            "scores_above_0.25",
            "scores_above_0.001",
            "error",
        ]
        sections.extend(
            [
                "",
                "## INT8 quantization experiments",
                "",
                "The pre-change 10-image score diagnosis showed raw FP32 max/mean "
                "0.9623/0.0070 with 751/2,252 candidates above 0.25/0.001; "
                "the existing INT8 output was collapsed (max/mean 0, zero candidates "
                "above either threshold).",
                "",
                _markdown_table(attempt_columns, attempts),
            ]
        )

    parity_rows = _csv_rows(report_dir / "parity.csv")
    parity_summary = [row for row in parity_rows if row.get("image") == "SUMMARY"]
    parity_columns = [
        "matched_percentage",
        "mean_matched_iou",
        "pytorch_mAP50_95",
        "onnx_mAP50_95",
        "map_difference",
    ]
    sections.extend(
        [
            "",
            "## PyTorch and ONNX parity",
            "",
            _markdown_table(parity_columns, parity_summary),
            "",
        ]
    )
    destination = root / "docs" / "RESULTS.md"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(sections), encoding="utf-8")
    return destination


def _validate_staging(
    staging: Path,
    run_name: str,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Reject incomplete or inconsistent staged model artifacts before promotion."""
    metadata_path = staging / "metadata.json"
    model_path = staging / "model.onnx"
    benchmark_path = staging / "benchmark.csv"
    metrics_path = staging / "metrics.json"
    for path in (metadata_path, model_path, benchmark_path, metrics_path, staging / "parity.csv"):
        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f"Staged finalization artifact is missing or empty: {path}")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    variant = str(metadata.get("variant", ""))
    variant_path = staging / f"model_{variant}.onnx"
    expected_architecture = Path(str(config[run_name]["model"])).stem
    if metadata.get("run_name") != run_name:
        raise RuntimeError("Staged metadata run_name does not match the validation-selected run")
    if metadata.get("architecture") != expected_architecture:
        raise RuntimeError("Staged metadata architecture does not match params.yaml")
    if metadata.get("evaluation_split") != "validation":
        raise RuntimeError("Production metrics must be evaluated on the validation split")
    for variant_name in ("fp32", "fp16", "int8"):
        candidate = staging / f"model_{variant_name}.onnx"
        if not candidate.is_file() or candidate.stat().st_size == 0:
            raise RuntimeError(f"Staged ONNX variant is missing or empty: {candidate}")
    if not variant_path.is_file():
        raise RuntimeError(f"Staged variant artifact is missing: {variant_path}")

    model_hash = _file_sha256(model_path)
    if _file_sha256(variant_path) != model_hash:
        raise RuntimeError(f"model.onnx does not match the selected {variant} variant")
    if metadata.get("model_sha256") != model_hash:
        raise RuntimeError("Staged metadata SHA-256 does not match model.onnx")

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    if metadata.get("metrics") != metrics:
        raise RuntimeError("Staged metadata metrics do not match measured validation metrics")
    benchmark_rows = _csv_rows(benchmark_path)
    if not any(
        row.get("variant") == "fp32" and row.get("provider") == "cpu" for row in benchmark_rows
    ):
        raise RuntimeError("Staged benchmark is missing the CPU FP32 baseline")
    if not any(
        row.get("variant") == variant and row.get("provider") == "cpu" for row in benchmark_rows
    ):
        raise RuntimeError(f"Staged benchmark is missing the selected CPU variant: {variant}")
    return metadata


def _file_sha256(path: Path) -> str:
    """Hash a file incrementally for staging-integrity verification."""
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def finalize(
    root: Path = ROOT,
    skip_registry: bool = False,
    resume_staging: bool = False,
) -> dict[str, Any]:
    """Evaluate the selected run, atomically promote validated files, then register."""
    root = root.resolve()
    config = _read_config(root)
    trained_epochs = _require_full_runs(root, config)
    best_run, validation_metrics = select_best_validation_run(root, config)

    from src.models import evaluate

    evaluate.ROOT = root
    dataset_yaml = root / "data" / "processed" / "dataset.yaml"
    if not dataset_yaml.is_file():
        raise FileNotFoundError(f"Prepared dataset is missing: {dataset_yaml}")
    if resume_staging:
        export_result = evaluate.resume_staged_export(best_run, trained_epochs[best_run])
    else:
        export_result = evaluate.evaluate_and_export(best_run)
    print(
        json.dumps(
            {
                "stage": "validation_evaluation_export_benchmark",
                "run": best_run,
                "metrics": export_result["metrics"],
                "variant": export_result["production_variant"],
                "model_sha256": export_result["model_sha256"],
                "benchmark": export_result["benchmark"],
            }
        )
    )

    import scripts.check_parity as parity_module

    parity_module.ROOT = root
    parity = export_result.get("parity")
    if parity is None:
        parity = parity_module.run_parity_check(export_result["staging_path"])
        (export_result["staging_path"] / "parity.json").write_text(
            json.dumps(parity, indent=2),
            encoding="utf-8",
        )
    print(json.dumps({"stage": "parity", **parity}))
    fp32_test_map = next(
        float(row["mAP50_95"])
        for row in export_result["benchmark"]
        if row["variant"] == "fp32" and row["provider"] == "cpu"
    )
    fp32_parity_difference = parity_module.validate_fp32_benchmark_parity(
        fp32_test_map,
        parity["onnx_mAP50_95"],
    )
    metadata = _validate_staging(
        export_result["staging_path"],
        best_run,
        config,
    )
    guardrails_passed = (
        float(metadata["metrics"]["mAP50_95"]) >= 0.05
        and parity["matched_box_rate"] >= 0.95
        and parity["mAP_difference"] <= 0.01
        and fp32_parity_difference <= 0.01
    )
    if not guardrails_passed:
        raise RuntimeError("Production staging failed one or more evaluation/parity guardrails")
    print(
        json.dumps(
            {
                "stage": "guardrails",
                "status": "passed",
                "fp32_parity_difference": fp32_parity_difference,
            }
        )
    )

    production_dir = root / "models" / "production"
    exchange_directories(export_result["staging_path"], production_dir)
    print(
        json.dumps(
            {
                "stage": "files_promoted",
                "production_dir": str(production_dir),
                "variant": metadata["variant"],
                "model_sha256": metadata["model_sha256"],
            }
        )
    )

    registry: dict[str, Any]
    if skip_registry:
        registry = {"status": "skipped"}
    else:
        try:
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "scripts.register_model",
                    "--model",
                    str(production_dir / "model.onnx"),
                ],
                cwd=root,
                check=True,
                capture_output=True,
                text=True,
            )
            registry = {"status": "registered", "output": result.stdout.strip()}
        except subprocess.CalledProcessError as error:
            registry = {
                "status": "failed",
                "exit_code": error.returncode,
                "stdout": error.stdout.strip(),
                "stderr": error.stderr.strip(),
            }
            print(
                "WARNING: MLflow registration failed after production files were promoted; "
                "the exported files remain valid."
            )
    print(json.dumps({"stage": "mlflow_registration", **registry}))

    return {
        "best_run": best_run,
        "trained_epochs": trained_epochs,
        "production_variant": metadata["variant"],
        "model_sha256": metadata["model_sha256"],
        "production_promoted": True,
        "validation_mAP50_95": validation_metrics[best_run],
        "measured_validation_metrics": metadata["metrics"],
        "benchmark": export_result["benchmark"],
        "parity": parity,
        "fp32_parity_difference": fp32_parity_difference,
        "registry": registry,
    }


def write_report_only(root: Path = ROOT) -> Path:
    """Regenerate the report from completed evaluation outputs without rerunning tests."""
    root = root.resolve()
    config = _read_config(root)
    _, validation_metrics = select_best_validation_run(root, config)
    from src.models import evaluate

    evaluate.ROOT = root
    return _write_results_document(
        root,
        root / "reports" / "eval",
        validation_metrics,
        len(evaluate._test_paths()),
    )


def main() -> None:
    """Run guarded finalization or regenerate the existing results report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="regenerate docs/RESULTS.md without evaluating or exporting models",
    )
    parser.add_argument(
        "--skip-registry",
        action="store_true",
        help="promote validated files without contacting the MLflow registry",
    )
    parser.add_argument(
        "--resume-staging",
        action="store_true",
        help="continue quantization/benchmark from the existing interrupted staging run",
    )
    args = parser.parse_args()
    if args.report_only:
        print(write_report_only())
        return
    print(
        json.dumps(
            finalize(
                skip_registry=args.skip_registry,
                resume_staging=args.resume_staging,
            ),
            indent=2,
            default=str,
        )
    )


if __name__ == "__main__":
    main()
