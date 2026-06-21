# Convenience targets. On Windows without `make`, the equivalent commands are
# listed in the README (they are plain one-liners).
.PHONY: help install train eda plots test serve check docker-build docker-up clean

PY ?= python
export PYTHONPATH := src

help:
	@echo "install      Install dependencies"
	@echo "train        Run the full training pipeline (writes artifacts/)"
	@echo "eda          Generate EDA report + plots"
	@echo "plots        Generate champion forecast plots"
	@echo "test         Run the test suite"
	@echo "serve        Start the API (http://localhost:8000/docs)"
	@echo "check        Smoke-test a running API (run in a second terminal)"
	@echo "docker-build Build the Docker image"
	@echo "docker-up    Train then serve via docker compose"
	@echo "clean        Remove generated artifacts and caches"

install:
	$(PY) -m pip install -r requirements.txt

train:
	$(PY) scripts/train.py

eda:
	$(PY) scripts/run_eda.py

plots:
	$(PY) scripts/plot_forecasts.py

test:
	$(PY) -m pytest

serve:
	$(PY) scripts/serve.py

check:
	$(PY) scripts/check_api.py

docker-build:
	docker build -t forecaster .

docker-up:
	docker compose run --rm trainer && docker compose up api

clean:
	rm -rf .pytest_cache **/__pycache__ artifacts/models/*.pkl artifacts/models/*.pt data/processed/*.parquet
