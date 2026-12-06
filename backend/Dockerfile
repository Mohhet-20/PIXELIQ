# PIXELIQ backend: FastAPI + the frozen model. Build from the repository root:
#   docker build -f backend/Dockerfile -t pixeliq-backend .
# The model release and feature reference are NOT copied in: they are mounted read-only at run time
# (compose.yaml), and the registry verifies their checksums before serving.
FROM python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app:/app/backend/src

WORKDIR /app

COPY docker/requirements-backend.txt /tmp/requirements-backend.txt
RUN pip install --no-deps -r /tmp/requirements-backend.txt \
    && pip check \
    && rm /tmp/requirements-backend.txt

# Unprivileged user; only the database directory is writable.
RUN useradd --uid 10001 --user-group --no-create-home --shell /usr/sbin/nologin pixeliq \
    && mkdir -p /app/data /app/ml/artifacts \
    && chown pixeliq:pixeliq /app/data

# Only the code the service imports: feature extraction, the bundle loader, the regional maps and their helpers.
COPY ml/__init__.py ml/__init__.py
COPY ml/data_engineering ml/data_engineering
COPY ml/features ml/features
COPY ml/training ml/training
COPY ml/regional ml/regional
COPY ml/reference/__init__.py ml/reference/regional.py ml/reference/
COPY backend/src backend/src

ENV PIXELIQ_ENV=production \
    PIXELIQ_DATABASE_URL=sqlite:////app/data/pixeliq.db \
    PIXELIQ_MODEL_DIR=/app/ml/artifacts/release \
    PIXELIQ_REFERENCE_PATH=/app/ml/artifacts/reference/feature_reference.json     PIXELIQ_REGIONAL_REFERENCE_PATH=/app/ml/artifacts/reference/regional_reference.json

USER pixeliq
EXPOSE 8000
VOLUME ["/app/data"]

# Ready = model verified and loaded, database usable.
HEALTHCHECK --interval=10s --timeout=5s --start-period=30s --retries=3 \
    CMD ["python", "-c", "import sys, urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/ready', timeout=4).status == 200 else 1)"]

# One worker: each worker would load its own model copy, and the admission limits are per process.
CMD ["uvicorn", "pixeliq.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", \
     "--proxy-headers", "--forwarded-allow-ips", "*", "--no-server-header", "--no-access-log"]
