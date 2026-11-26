"""Register an exported ONNX model and its production alias in MLflow."""

import argparse
import hashlib
import json
import os
import socket
import time
from pathlib import Path
from typing import Any, Callable

import requests

MODEL_NAME = "ppe-detector"
SHA256_TAG = "model_sha256"


def _sha256(path: Path) -> str:
    """Return a file's SHA-256 digest without loading the complete model in memory."""
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_connection_error(error: Exception) -> bool:
    """Recognize connection failures, including those wrapped by the MLflow client."""
    current: BaseException | None = error
    visited: set[int] = set()
    connection_markers = (
        "connection aborted",
        "connection refused",
        "connection reset",
        "failed to establish a new connection",
        "max retries exceeded",
        "remote end closed connection",
        "timed out",
    )
    while current is not None and id(current) not in visited:
        visited.add(id(current))
        if isinstance(
            current,
            (
                requests.exceptions.ConnectionError,
                requests.exceptions.Timeout,
                ConnectionError,
                TimeoutError,
                socket.timeout,
            ),
        ):
            return True
        if any(marker in str(current).lower() for marker in connection_markers):
            return True
        current = current.__cause__ or current.__context__
    return False


def _retry_connection(
    action: Callable[[], Any],
    attempts: int = 5,
    initial_delay: float = 1.0,
    sleep: Callable[[float], None] = time.sleep,
) -> Any:
    """Retry connection failures five times with exponential backoff."""
    for attempt in range(attempts):
        try:
            return action()
        except Exception as error:
            if not _is_connection_error(error) or attempt + 1 == attempts:
                raise
            delay = initial_delay * (2**attempt)
            print(
                f"MLflow connection failed ({attempt + 1}/{attempts}); "
                f"retrying in {delay:g}s: {error}"
            )
            sleep(delay)
    raise RuntimeError("MLflow retry loop exited unexpectedly")


def _is_missing_model(error: Exception) -> bool:
    """Return whether MLflow reports that the registered model does not exist."""
    return getattr(error, "error_code", "") == "RESOURCE_DOES_NOT_EXIST"


def _find_digest_version(versions: list[Any], digest: str) -> Any | None:
    """Return a registry version already carrying the requested model hash."""
    return next(
        (version for version in versions if version.tags.get(SHA256_TAG) == digest),
        None,
    )


def _register_once(model_path: Path, tracking_uri: str, digest: str) -> dict[str, str]:
    """Find or create the digest-matched registry version and set its production alias."""
    import mlflow
    import onnx
    from mlflow.exceptions import MlflowException
    from mlflow.tracking import MlflowClient

    client = MlflowClient(tracking_uri=tracking_uri)
    try:
        client.get_registered_model(MODEL_NAME)
    except MlflowException as error:
        if not _is_missing_model(error):
            raise
        try:
            client.create_registered_model(MODEL_NAME)
        except MlflowException as create_error:
            if create_error.error_code != "RESOURCE_ALREADY_EXISTS":
                raise

    versions = client.search_model_versions(f"name = '{MODEL_NAME}'")
    matching = _find_digest_version(versions, digest)
    if matching is None:
        experiment = client.get_experiment_by_name("ppe-detection")
        if experiment is None:
            experiment_id = client.create_experiment("ppe-detection")
        else:
            experiment_id = experiment.experiment_id
        run = client.create_run(
            experiment_id,
            tags={
                "mlflow.runName": "register-production",
                SHA256_TAG: digest,
            },
        )
        mlflow.set_tracking_uri(tracking_uri)
        with mlflow.start_run(run_id=run.info.run_id):
            model_info = mlflow.onnx.log_model(
                onnx.load(str(model_path)),
                artifact_path="registered_model",
            )
        matching = client.create_model_version(
            name=MODEL_NAME,
            source=model_info.model_uri,
            run_id=run.info.run_id,
            tags={SHA256_TAG: digest},
        )

    client.set_registered_model_alias(MODEL_NAME, "production", matching.version)
    return {
        "name": MODEL_NAME,
        "version": str(matching.version),
        "alias": "production",
        SHA256_TAG: digest,
        "run_id": str(matching.run_id),
    }


def register_model(
    model_path: Path,
    tracking_uri: str | None = None,
) -> dict[str, str]:
    """Register a model idempotently, retrying transient MLflow connection failures."""
    model_path = Path(model_path)
    if not model_path.is_file():
        raise FileNotFoundError(f"ONNX model not found: {model_path}")
    tracking_uri = tracking_uri or os.environ.get(
        "MLFLOW_TRACKING_URI",
        "http://localhost:5000",
    )
    digest = _sha256(model_path)
    return _retry_connection(
        lambda: _register_once(model_path, tracking_uri, digest),
    )


def main() -> None:
    """Register the current production ONNX model in the MLflow registry."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("models") / "production" / "model.onnx",
        help="path to the exported ONNX model",
    )
    parser.add_argument(
        "--tracking-uri",
        default=os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000"),
        help="MLflow tracking server URI",
    )
    args = parser.parse_args()
    print(json.dumps(register_model(args.model, args.tracking_uri), indent=2))


if __name__ == "__main__":
    main()
