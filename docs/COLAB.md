# Train on a free Colab or Kaggle GPU

These are execution steps, not a training-results report. Run each numbered
cell separately so a disconnected session loses at most one setup or pipeline
stage. Free GPU availability and session duration are not guaranteed. Select
a T4 (if offered) and verify it before installing dependencies:

```shell
nvidia-smi
```

Stop if no GPU is listed; do not start a full run on CPU.

## 1. Clone the repository

Push this repository to GitHub or DagsHub first, then replace the URL below
with its clone URL. In Colab, run this from a code cell:

```shell
%cd /content
!git clone https://github.com/<owner>/<repo>.git ppe-compliance-detector
%cd /content/ppe-compliance-detector
```

For Kaggle, clone the same repository in a notebook cell and `cd` into it.
Keep one checkout for the whole session.

## 2. Install dependencies

Run as its own cell:

```shell
%pip install -r requirements-dev.txt
```

## 3. Configure DagsHub tracking and DVC storage

Create a DagsHub repository and access token. In its repository settings,
copy the exact MLflow tracking URI (commonly
`https://dagshub.com/<user>/<repo>.mlflow`). Add Colab Secrets or Kaggle
Secrets named `MLFLOW_TRACKING_URI`, `MLFLOW_TRACKING_USERNAME`,
`MLFLOW_TRACKING_PASSWORD`, `DAGSHUB_USER`, and `DAGSHUB_TOKEN`. Use your
DagsHub username and token; never print or commit these values.

In Colab, load the tracking credentials in one cell:

```python
from google.colab import userdata
import os

for key in ("MLFLOW_TRACKING_URI", "MLFLOW_TRACKING_USERNAME", "MLFLOW_TRACKING_PASSWORD"):
    os.environ[key] = userdata.get(key)
```

For Kaggle, load the same named values from its Secrets store. Then point the
existing `storage` remote at DagsHub and save credentials only in the local,
ignored DVC config:

```python
import os
import subprocess

user = os.environ["DAGSHUB_USER"]
token = os.environ["DAGSHUB_TOKEN"]
remote_url = f"https://dagshub.com/{user}/<repo>.dvc"
commands = [
    ["dvc", "remote", "modify", "storage", "url", remote_url],
    ["dvc", "remote", "default", "storage"],
    ["dvc", "remote", "modify", "--local", "storage", "auth", "basic"],
    ["dvc", "remote", "modify", "--local", "storage", "user", user],
    ["dvc", "remote", "modify", "--local", "storage", "password", token],
]
for command in commands:
    subprocess.run(command, check=True)
```

The repo already defines `storage`; for a fresh checkout without it, use
`dvc remote add -d storage https://dagshub.com/<user>/<repo>.dvc` first.
Check DagsHub's current free-plan limits and repository storage quota before
training; limits can change and model artifacts are large.

## 4. Get the prepared dataset

Use the DVC cache if the dataset has already been pushed:

```shell
dvc pull data/processed
```

If it is not available in the remote, download and prepare it in two separate
cells instead:

```shell
python -m src.data.dataset download --out data/raw
```

```shell
python -m src.data.dataset prepare --raw data/raw --out data/processed
```

Preparation reserves the test split before augmentation. Training and its
validation metrics use only the train and validation splits; do not tune on
the test split.

## 5. Start MLflow tracking

### Remote tracking (recommended)

Set the three `MLFLOW_TRACKING_*` environment variables in step 3. The
training command uses that URI and logs to the `ppe-detection` experiment.

### Local tracking (when DagsHub is unavailable)

In a separate cell, start a local server. Its database and artifacts live in
the checkout and must be copied to durable storage before the runtime ends:

```shell
!mlflow server --host 0.0.0.0 --port 5000 --backend-store-uri sqlite:///mlflow.db --default-artifact-root file://$PWD/mlartifacts > /tmp/mlflow.log 2>&1 &
%env MLFLOW_TRACKING_URI=http://127.0.0.1:5000
```

On Colab, mount Drive in another cell and copy `mlflow.db` and `mlartifacts/`
there after each run. On Kaggle, download or persist them before the session
ends. The local tracking server and its files disappear with an unbacked
runtime.

## 6. Train one DVC stage per cell

Run the following separately, in order. Each stage trains one configured run,
validates on `val`, and writes its measured metrics JSON. After each training
cell, push its DVC output and commit only the lockfile and metrics:

```shell
dvc repro train_baseline
dvc push models/baseline
git add dvc.lock metrics/baseline.json
git commit -m "Train baseline"
git push
```

```shell
dvc repro train_bigger
dvc push models/bigger
git add dvc.lock metrics/bigger.json
git commit -m "Train bigger model"
git push
```

```shell
dvc repro train_tuned_aug
dvc push models/tuned_aug
git add dvc.lock metrics/tuned_aug.json
git commit -m "Train tuned augmentation model"
git push
```

```shell
dvc repro train_rare_boost
dvc push models/rare_boost
git add dvc.lock metrics/rare_boost.json
git commit -m "Train rare-class model"
git push
```

If a run is interrupted and its `last.pt` checkpoint is still available,
resume it with `python -m src.models.train --name <run> --resume`, then push
the completed DVC output. Do not add `models/`, raw or processed data,
`.pt`/`.onnx` weights, MLflow databases, or artifact directories to Git.

## 7. Finalize after all four runs

Only after all four full training stages have completed and been pushed, run
`make final` in a connected environment with the evaluation/export
dependencies and MLflow registry available. The finalizer evaluates on the
reserved test split for model selection, exports and benchmarks variants,
checks ONNX parity, and writes measured results. Treat those test scores as
selection results, not as an independent unbiased estimate.
