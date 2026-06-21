# syntax=docker/dockerfile:1
# ---------------------------------------------------------------------------
# Single-stage image that can both TRAIN and SERVE.
#   docker build -t forecaster .
#   docker run -p 8000:8000 forecaster                 # serve (default)
#   docker run forecaster python scripts/train.py      # (re)train
# ---------------------------------------------------------------------------
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/src \
    LOG_LEVEL=INFO

# Build tools needed by some scientific wheels at install time.
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install deps first for better layer caching.
COPY requirements.txt .
# Torch CPU wheels from the official index keep the image small (no CUDA).
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.5.0 \
    && pip install -r requirements.txt

COPY . .

EXPOSE 8000

# A tiny healthcheck so orchestrators know when serving is ready.
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health').status==200 else 1)"

CMD ["uvicorn", "forecasting.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
