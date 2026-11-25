.PHONY: setup data train eval final test lint format up down

setup:
	py -3.11 -m venv .venv
	.venv/Scripts/python -m pip install -r requirements-dev.txt

data:
	dvc repro prepare

train:
	dvc repro train_tuned_aug

eval:
	dvc repro evaluate_export

final:
	python -m scripts.finalize_after_training

test:
	pytest

lint:
	flake8 .
	black --check .

format:
	black .

up:
	docker compose up --build

down:
	docker compose down
