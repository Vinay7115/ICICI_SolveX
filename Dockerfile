# ── CLAIMOS backend (FastAPI pipeline) ──────────────────────────────────────
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    OMP_NUM_THREADS=1 \
    FLAGS_use_mkldnn=0

WORKDIR /app

# System libraries: OpenCV runtime (libgl/glib), Tesseract OCR fallback, zbar (QR).
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 \
        libglib2.0-0 \
        tesseract-ocr \
        libzbar0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-runtime.txt .
RUN pip install --upgrade pip && pip install -r requirements-runtime.txt

# Bake DeepFace models into the image to prevent 500MB download on cold start
COPY scripts/download_deepface_models.py ./scripts/download_deepface_models.py
RUN python ./scripts/download_deepface_models.py

# Runtime packages only (scaffold lives under legacy/ and is not copied).
COPY api/ ./api/
COPY fraud_pipeline/ ./fraud_pipeline/
COPY policy_agent/ ./policy_agent/
COPY .env.example ./.env.example

EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:${PORT:-8080}/health').status==200 else 1)"

CMD sh -c "uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8080}"
