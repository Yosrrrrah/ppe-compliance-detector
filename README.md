# PPE Compliance Detector

[![CI tests](https://github.com/Yosrrrrah/ppe-compliance-detector/actions/workflows/ci-tests.yml/badge.svg?branch=main)](https://github.com/Yosrrrrah/ppe-compliance-detector/actions/workflows/ci-tests.yml)
[![Docker build](https://github.com/Yosrrrrah/ppe-compliance-detector/actions/workflows/docker-build.yml/badge.svg?branch=main)](https://github.com/Yosrrrrah/ppe-compliance-detector/actions/workflows/docker-build.yml)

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

To share a remote with collaborators, choose the same provider and add its URL
to the repository's DVC configuration:

```powershell
dvc remote modify storage url gdrive://<shared-folder-id>
# Or: dvc remote modify storage url s3://<bucket>/<prefix>
# Or: dvc remote modify storage url https://dagshub.com/<owner>/<repo>.dvc
```

Install the matching DVC extra (`dvc[gdrive]` or `dvc[s3]`) and configure
credentials locally through environment variables or DVC's `--local` settings.
Do not commit credentials. Data and model directories are declared as DVC
pipeline outputs and their hashes are recorded in `dvc.lock`; no external
remote push is performed automatically.

## Workflow

Run `dvc dag` to inspect the pipeline and `dvc repro` to reproduce it. On
Windows, use `.\scripts\test.ps1` and `.\scripts\lint.ps1`; use
`.\scripts\final.ps1` for the evaluation/export/promotion workflow and
`.\scripts\report.ps1` to rebuild the report from completed outputs. Dataset
files, trained weights, tracking outputs, and exported ONNX models are stored
outside Git and managed with DVC. The source dataset contains the official
train/validation split; preparation reserves a deterministic test subset from
the official training data before augmentation.

Start the application with `docker compose up --build -d`. The frontend is
available at `http://localhost:3000` by default; set `FRONTEND_PORT=3001` in
`.env` if port 3000 is already in use. The compose default and `.env.example`
both set `FRONTEND_PORT=3000`.

Start the unified MLflow 3.18.0 service with `docker compose up -d mlflow`.
It uses the repository's ignored `mlflow.db` and `mlartifacts/` bind-mounted
into the container. Finalization selects the run from validation results,
evaluates and exports all ONNX variants under `models/production_staging/`,
then uses an atomic directory exchange where supported (and a rollback-safe
rename fallback on Windows) only after benchmark and parity guards pass. MLflow
registration is a separate final step with connection retries;
`python -m scripts.finalize_after_training --skip-registry` leaves the
registered-model step for a later run of `python -m scripts.register_model`.
An interrupted staged run can resume its remaining quantization, benchmark,
and parity work with `python -m scripts.finalize_after_training --resume-staging`.

The finalization ONNX accuracy benchmark uses the validation split with
confidence `0.001` and NMS IoU `0.6`, matching the parity evaluator. Latency uses three passes
through serving-path inference and postprocessing (confidence `0.25`, IoU
`0.45`) and is summarized by the median. Eligible variants must remain within
`export.max_map_drop` of FP32; latency decides only when the fastest candidate
is at least 5% faster than the next one, otherwise the smallest eligible ONNX
file wins. INT8 calibration experiments and their measured accuracy, size,
latency, and score diagnostics are recorded in `reports/eval/int8_attempts.csv`.

The original MLflow database did not contain full `baseline`, `bigger`, or
`tuned_aug` training runs. Those records were backfilled into the unified
server from saved local `args.yaml`, `params.yaml`, per-epoch `results.csv`,
logs, plots, and weights. Backfilled runs are tagged `backfilled=true`,
`source=local_run_artifacts`; their actual MLflow creation times are not
presented as training start times. Each reconstructed run retains 100 metric
steps and its saved training artifacts. The incomplete smoke-test records are
retained and tagged `excluded=smoke-test`.

The measured evaluation tables, ONNX benchmark, parity result, and per-class
test AP are maintained in [docs/RESULTS.md](./docs/RESULTS.md). A clearly
labelled student rewrite draft of the per-class discussion is available in
[docs/DRAFT_ANALYSE_PAR_CLASSE.md](./docs/DRAFT_ANALYSE_PAR_CLASSE.md).

## Expériences et sélection

Les expériences comparées pour la sélection sont `baseline`, `bigger` et
`tuned_aug`. Le meilleur run est choisi exclusivement selon la dernière mAP50-95
de validation dans `results.csv`. Le split test sert uniquement à rapporter les
performances et aux garde-fous de déploiement, jamais à choisir le run. La
différence de validation entre `bigger` et `tuned_aug` (environ 0,002) est dans
le bruit; le split test contient 150 images.

Une expérience de sur-échantillonnage des classes rares (rare_boost) a été
conçue, mais n'a pas pu être entraînée faute de quota GPU ; elle est listée en
perspectives.

## API

The FastAPI service exposes `/health`, `/model/metadata`, `/predict`, and
`/predict/visualize`; interactive API documentation is available at `/docs`.
Serving uses ONNX Runtime and intentionally does not install PyTorch or
Ultralytics in the backend image.
