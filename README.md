# PPE Compliance Detector

A university deep-learning project for detecting workers and personal protective
equipment in images or webcam frames, with bounding boxes and a per-image
compliance verdict.

## Setup

Use Python 3.11. Create and activate a virtual environment, then install the
development and training dependencies:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
```

If creating a fresh checkout manually, initialize Git and DVC once:

```powershell
git init
dvc init
```

The default DVC remote, `storage`, points to `../dvc-storage`. To use cloud
storage, update that remote to a Google Drive URL (`gdrive://<folder-id>` and
install `dvc[gdrive]`), an S3 URL (`s3://<bucket>/<prefix>` and install
`dvc[s3]`), or a DagsHub repository URL. Configure the required credentials
using DVC secrets/configuration rather than committing them.

## Workflow

Run `dvc dag` to inspect the pipeline, `dvc repro` to reproduce it, and
`make test` / `make lint` for checks. Dataset files, trained weights, tracking
outputs, and exported ONNX models are stored outside Git and managed with DVC.
The source dataset contains the official train/validation split; preparation
reserves a deterministic test subset from the official training data before
augmentation.

## API

The FastAPI service exposes `/health`, `/model/metadata`, `/predict`, and
`/predict/visualize`; interactive API documentation is available at `/docs`.
Serving uses ONNX Runtime and intentionally does not install PyTorch or
Ultralytics in the backend image.
