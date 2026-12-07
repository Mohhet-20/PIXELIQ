# PIXELIQ backend: FastAPI + the frozen model. Build from the repository root:
#   docker build -f backend/Dockerfile -t pixeliq-backend .
# The frozen model release and its feature reference are copied into the image, so it runs on its own (for
# example on a hosting platform). Docker Compose also mounts the same files read-only over them. Either way the
# registry verifies their SHA-256 and the feature fingerprint at start-up and refuses to serve otherwise.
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
COPY --chmod=0755 ml/artifacts/release ml/artifacts/release
COPY --chmod=0755 ml/artifacts/reference ml/artifacts/reference
COPY --chmod=0755 backend/docker-entrypoint.sh /usr/local/bin/pixeliq-entrypoint

ENV PIXELIQ_ENV=production \
    PIXELIQ_DATABASE_URL=sqlite:////app/data/pixeliq.db \
    PIXELIQ_MODEL_DIR=/app/ml/artifacts/release \
    PIXELIQ_REFERENCE_PATH=/app/ml/artifacts/reference/feature_reference.json     PIXELIQ_REGIONAL_REFERENCE_PATH=/app/ml/artifacts/reference/regional_reference.json

# The service always runs as pixeliq (10001). Compose starts the container as that user. Started as root (a
# platform with a root-owned disk at /app/data), the entrypoint hands /app/data to pixeliq and drops root first.
ENTRYPOINT ["/bin/sh", "/usr/local/bin/pixeliq-entrypoint"]
EXPOSE 8000
VOLUME ["/app/data"]

# Ready = model verified and loaded, database usable.
HEALTHCHECK --interval=10s --timeout=5s --start-period=30s --retries=3 \
    CMD ["python", "-c", "import sys, urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/ready', timeout=4).status == 200 else 1)"]

# One worker: each worker would load its own model copy, and the admission limits are per process.
CMD ["uvicorn", "pixeliq.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", \
     "--proxy-headers", "--forwarded-allow-ips", "*", "--no-server-header", "--no-access-log"]
