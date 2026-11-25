"""Evaluate complete runs, export the production model, and assemble result tables."""

import argparse
import csv
import json
import shutil
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
RUN_NAMES = ("baseline", "bigger", "tuned_aug", "rare_boost")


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
    """Reject missing or incomplete experiment runs before any evaluation or export."""
    trained_epochs = {}
    failures = []
    for run_name in RUN_NAMES:
        configured_epochs = int(config[run_name]["epochs"])
        count = _count_epochs(root / "models" / run_name / "results.csv")
        trained_epochs[run_name] = count
        if count < configured_epochs:
            failures.append(f"{run_name}: {count} of {configured_epochs} epochs")
    if failures:
        raise RuntimeError(
            "Finalization requires all four runs to finish their configured epochs: "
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
    lines = ["| " + " | ".join(headers) + " |"]
    lines.append("| " + " | ".join("---" for _ in headers) + " |")
    lines.extend(
        "| " + " | ".join(str(row.get(header, "")) for header in headers) + " |" for row in rows
    )
    return "\n".join(lines)


def _write_results_document(root: Path, report_dir: Path) -> Path:
    """Build paste-ready tables only from evaluation and benchmark output files."""
    comparison_path = report_dir / "comparison.csv"
    comparison = _csv_rows(comparison_path)
    comparison_columns = [
        "run",
        "precision",
        "recall",
        "mAP50",
        "mAP50_95",
    ]
    sections = [
        "# Résultats d'évaluation",
        "",
        "Generated from the measured reports under `reports/eval/` and `reports/benchmark.csv`.",
        "",
        "## Test-set run comparison",
        "",
        _markdown_table(comparison_columns, comparison),
    ]
    class_columns = ["run", *[column for column in comparison[0] if column.startswith("AP_")]]
    sections.extend(
        [
            "",
            "## Per-class AP",
            "",
            _markdown_table(class_columns, comparison),
        ]
    )

    benchmark_path = root / "reports" / "benchmark.csv"
    cpu_benchmarks = [
        row for row in _csv_rows(benchmark_path) if row.get("provider", "").lower() == "cpu"
    ]
    benchmark_columns = [
        "variant",
        "provider",
        "file_size_mb",
        "mAP50_95",
        "latency_p50_ms",
        "latency_p95_ms",
        "throughput_fps",
    ]
    sections.extend(
        [
            "",
            "## CPU ONNX benchmark",
            "",
            _markdown_table(benchmark_columns, cpu_benchmarks),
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


def _previous_production_map(tracking_uri: str) -> float | None:
    """Read the current production alias metric, distinguishing absence from failure."""
    from mlflow.exceptions import MlflowException
    from mlflow.tracking import MlflowClient

    client = MlflowClient(tracking_uri=tracking_uri)
    try:
        version = client.get_model_version_by_alias("ppe-detector", "production")
    except MlflowException as error:
        if error.error_code == "RESOURCE_DOES_NOT_EXIST":
            return None
        raise
    run = client.get_run(version.run_id)
    value = run.data.metrics.get("mAP50_95")
    return float(value) if value is not None else None


def finalize(root: Path = ROOT) -> dict[str, Any]:
    """Run the guarded post-training evaluation and production finalization pipeline."""
    root = root.resolve()
    config = _read_config(root)
    trained_epochs = _require_full_runs(root, config)

    from src.models import evaluate

    evaluate.ROOT = root
    dataset_yaml = root / "data" / "processed" / "dataset.yaml"
    if not dataset_yaml.is_file():
        raise FileNotFoundError(f"Prepared test dataset is missing: {dataset_yaml}")
    test_images = evaluate._test_paths()
    evaluation_dir = root / "reports" / "eval"
    rows = []
    run_metrics = {}
    evaluated_runs = {}
    for run_name in RUN_NAMES:
        run_report_dir = evaluation_dir / run_name
        overall, per_class, results, model = evaluate._evaluate_pt_model(
            run_name,
            root / "models" / run_name / "weights" / "best.pt",
            dataset_yaml,
            int(config["export"]["imgsz"]),
            run_report_dir / "figures",
        )
        rows.append(
            _write_run_reports(
                run_name,
                overall,
                per_class,
                results,
                model,
                test_images,
                run_report_dir,
                evaluate.CLASS_NAMES,
            )
        )
        evaluated_runs[run_name] = (overall, per_class, results, model)
        run_metrics[run_name] = overall
    evaluate._write_comparison(rows, evaluation_dir / "figures", reports_dir=evaluation_dir)

    best_run = max(RUN_NAMES, key=lambda run_name: run_metrics[run_name]["mAP50_95"])
    config["export"]["best_run"] = best_run
    (root / "params.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

    import os

    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")
    previous_map = _previous_production_map(tracking_uri)
    export_result = evaluate.evaluate_and_export(
        best_run,
        precomputed_evaluations=evaluated_runs,
    )

    from scripts.check_parity import run_parity_check

    parity = run_parity_check()
    current_map = float(export_result["metrics"]["mAP50_95"])
    production_promoted = previous_map is not None and current_map > previous_map
    if production_promoted:
        from mlflow.tracking import MlflowClient

        MlflowClient(tracking_uri=tracking_uri).set_registered_model_alias(
            "ppe-detector",
            "production",
            export_result["model_version"],
        )

    results_path = _write_results_document(root, evaluation_dir)
    return {
        "best_run": best_run,
        "trained_epochs": trained_epochs,
        "production_variant": export_result["production_variant"],
        "model_version": export_result["model_version"],
        "production_promoted": production_promoted,
        "parity": parity,
        "results_document": results_path.relative_to(root).as_posix(),
    }


def main() -> None:
    """Run finalization after verifying that all four configured runs are complete."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    print(json.dumps(finalize(), indent=2))


if __name__ == "__main__":
    main()
