# Training on a free Colab or Kaggle GPU

The notebook at `notebooks/train_colab.ipynb` separates setup, data preparation,
and each experiment into independent cells. A hosted GPU is not guaranteed by
the free tier; check the runtime accelerator and run `nvidia-smi` before
installing or training.

## 1. Create a DagsHub repository for shared tracking

1. Sign in or create an account at [DagsHub](https://dagshub.com/).
2. Select **New repository**, choose an owner and repository name, and create
   the repository. If this project already has a Git remote, import/connect it
   or push the project to the new DagsHub Git repository.
3. Open the repository's **Experiments** / MLflow tracking instructions and
   copy the tracking URI shown there. It commonly has the form
   `https://dagshub.com/<user>/<repo>.mlflow`; use the exact URI displayed for
   your repository.
4. Create a DagsHub access token from your account's token/settings page. Use
   your DagsHub username as `MLFLOW_TRACKING_USERNAME` and the token as
   `MLFLOW_TRACKING_PASSWORD`.
5. Add these three values to Colab **Secrets** (enable notebook access), or to
   Kaggle **Add-ons → Secrets**, using the exact names:
   `MLFLOW_TRACKING_URI`, `MLFLOW_TRACKING_USERNAME`, and
   `MLFLOW_TRACKING_PASSWORD`. The notebook reads them into environment
   variables without displaying the values.

Check DagsHub's current [pricing and free-plan limits](https://dagshub.com/pricing)
and your repository's usage page before training. Storage, artifact retention,
and compute limits can change; model artifacts and checkpoints can consume
substantial storage.

## 2. Configure DVC to use DagsHub storage

This repository already defines a default DVC remote named `storage` for local
development. Replace its URL with the DVC endpoint for your DagsHub repository
and keep credentials in the ignored local config:

```shell
dvc remote modify storage url https://dagshub.com/<user>/<repo>.dvc
dvc remote default storage
dvc remote modify --local storage auth basic
dvc remote modify --local storage user <DAGSHUB_USER>
dvc remote modify --local storage password <DAGSHUB_TOKEN>
dvc remote list
```

For a fresh DVC project without a `storage` remote, create the DagsHub remote
with the exact repository URL:

```shell
dvc remote add -d storage https://dagshub.com/<user>/<repo>.dvc
dvc remote modify --local storage auth basic
dvc remote modify --local storage user <DAGSHUB_USER>
dvc remote modify --local storage password <DAGSHUB_TOKEN>
```

For this repository, `storage` already exists as a local default. Replace its
URL with `https://dagshub.com/<user>/<repo>.dvc` (or remove the old remote and
run the `dvc remote add -d` command above), then configure the same local-only
`auth`, `user`, and `password` settings.

Do not commit credentials. The `--local` settings are saved in
`.dvc/config.local`, not the shared `.dvc/config`. After DVC-managed outputs
have been produced by the DVC pipeline, use `dvc push` to send their cache to
the configured remote.

## 3. Start a hosted GPU session and clone the project

In Colab, choose **Runtime → Change runtime type → T4 GPU** (if offered). In
Kaggle, select a GPU accelerator in notebook settings. Run the GPU-check cell
in the notebook. If `nvidia-smi` fails, stop and select a GPU runtime rather
than starting a long training run on CPU.

Run the clone cell and enter the GitHub or DagsHub clone URL when prompted. If
the notebook is already running from a clone, it uses that checkout. Then run
the dependency installation cell:

```shell
python -m pip install -r requirements-dev.txt
```

Run the tracking-secrets cell before training. Each run uses the same remote
MLflow URI and records a separate `ppe-detection` run.

## 4. Download and prepare the dataset

Run these as separate notebook cells so a disconnected session does not lose
both operations:

```shell
python -m src.data.dataset download --out data/raw
```

```shell
python -m src.data.dataset prepare --raw data/raw --out data/processed
```

Preparation follows the configured official train/validation split and
reserves the configured test set before augmentation. The requested finalizer
compares the four completed runs on this test split to select one; this makes
that split part of model selection, so report its scores as selection results,
not as an independent unbiased estimate. Use a new holdout set for future
unbiased performance claims.

## 5. Mount backup storage and train one experiment per cell

The notebook mounts Google Drive in Colab and writes backups under
`MyDrive/ppe-compliance-detector`. After each successful experiment, its
`models/<run>/` folder and `metrics/<run>.json` are copied there. Kaggle does
not provide the same Google Drive mount by default; the notebook writes
`training-backups/` in the working directory. Download the final archive or
save the Kaggle notebook version, and use the DVC remote for durable shared
storage.

Run each experiment cell independently:

1. `baseline`
2. `bigger`
3. `tuned_aug`
4. `rare_boost`

Each cell runs `python -m src.models.train --name <run>` and copies the
completed run and computed metrics to the backup location. Hyperparameters
remain in `params.yaml`.

To resume an interrupted run after reconnecting, set `RESUME_RUN` in the
backup cell to the run name, rerun the backup cell to mount/restore state, then
run that experiment's cell. The cell restores the backed-up folder and adds
`--resume`; the command continues from `models/<run>/weights/last.pt`. The
resume flag also accepts `--resume` when invoking the CLI directly. This
restores the latest checkpoint that was copied to backup; a disconnect before
the post-run copy can still lose that in-progress run's latest checkpoint.

The final notebook cell zips `models/` and downloads the archive in Colab. On
Kaggle it displays a download link to the archive.

## 6. Finalize complete runs

After all four full runs have been backed up and restored, run:

```shell
make final
```

The finalizer first checks every run's `results.csv` against its configured
epoch count. If any run is missing or incomplete, it exits before evaluating,
exporting, changing `export.best_run`, or registering a model. After passing
preflight it evaluates all runs on TEST, selects the highest measured
mAP50-95, exports and benchmarks ONNX variants, registers `ppe-detector` with
the `staging` alias, checks parity, and writes paste-ready tables to
`docs/RESULTS.md`. It advances the `production` alias only when the newly
measured test mAP50-95 is greater than the previous production version.

## 7. Keep artifacts and tracking data out of Git

Use the DVC remote for datasets and model outputs, and DagsHub/MLflow for
tracking and artifacts. Never commit dataset files, `.pt` weights, `.onnx`
exports, `mlruns/`, `mlartifacts/`, or `mlflow.db` to Git.
