PROJECT: "PPE Compliance Detector". A university deep-learning project (Axis 3: object detection, YOLO). Solo student. A web app detects workers and protective equipment (PPE) in images or webcam frames, draws bounding boxes, and gives a compliance verdict per image.

DATASET: Ultralytics Construction-PPE (CC BY 4.0), 1000 images, YOLO format, official split 800 train / 200 val, NO test split.
URL: https://github.com/ultralytics/assets/releases/download/v0.0.0/construction-ppe.zip
Zip extracts into construction-ppe/ with images/{train,val}, labels/{train,val}, data.yaml, LICENSE.txt.
Classes (id: name): 0 helmet, 1 gloves, 2 vest, 3 boots, 4 goggles, 5 Person, 6 no_helmet, 7 no_goggle, 8 no_gloves, 9 no_boots, 10 forklift, 11 no_vest.
Violation classes: 6, 7, 8, 9, 11. Rare classes (fewest boxes): 7, 10, 11, 4.

STACK: Python 3.11, Ultralytics YOLO (training only), MLflow (tracking + Model Registry), DVC (data/model versioning + reproducible pipeline), ONNX + ONNX Runtime (serving, no torch in the serving image), FastAPI + Pydantic v2, React + Vite + Tailwind, Docker (multi-stage) + docker compose, GitHub Actions, pytest, flake8, black, eslint.

REQUIRED REPO TREE (do not deviate):
.github/workflows/ci-tests.yml, docker-build.yml
data/raw, data/processed (DVC only, never Git)
src/data/dataset.py
src/models/architecture.py, train.py, evaluate.py
src/utils/visualize.py
backend/app/main.py, schemas.py, inference.py ; backend/tests/test_api.py ; backend/Dockerfile ; backend/requirements.txt
frontend/Dockerfile, package.json, src/components/, src/services/api.js, src/App.jsx
docker-compose.yml, dvc.yaml, params.yaml, README.md, rapport_technique.tex

API CONTRACT: GET /health, GET /model/metadata, POST /predict (multipart file, query conf), POST /predict/visualize (returns annotated PNG). 400 if the upload is not a valid image, 503 if the model is not loaded. Swagger at /docs.

RULES:
- Never commit data, weights, mlruns or .onnx files to Git. Use DVC. Keep .gitignore updated.
- All hyperparameters live in params.yaml. No hardcoded absolute paths. Use pathlib and relative paths.
- Split data BEFORE any augmentation. Never tune on the test split.
- Metrics must be computed and logged by code. Never hardcode or simulate metrics.
- Add type hints and short docstrings. Add brief comments explaining non-obvious logic (letterbox, NMS, quantization) because the student must explain every file in an oral defense.
- Code must pass flake8 (max-line-length 100) and black.
- Work directly: create the files, install what is needed, run the checks, fix failures. Do not stop to ask for confirmation unless something is genuinely impossible.
