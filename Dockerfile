# syntax=docker/dockerfile:1.7

FROM python:3.10-slim-bookworm

ARG APP_PORT=8001
ARG TORCH_VERSION=2.7.1
ARG TORCHVISION_VERSION=0.22.1

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    APP_PORT=${APP_PORT} \
    HF_HOME=/models/huggingface \
    HUGGINGFACE_HUB_CACHE=/models/huggingface/hub \
    TRANSFORMERS_CACHE=/models/huggingface/transformers \
    TORCH_HOME=/models/torch \
    XDG_CACHE_HOME=/models/cache \
    VISION_TORCH_THREADS=2

WORKDIR /app

# Native runtime dependencies required by Torch, Pillow and OpenCV.
RUN apt-get update \
    && apt-get install --no-install-recommends -y \
        ca-certificates \
        libgl1 \
        libglib2.0-0 \
        libgomp1 \
        libjpeg62-turbo \
        libpng16-16 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /app/requirements.txt

# Install the CPU-only PyTorch wheel explicitly, then the application
# dependencies. GroundingDINO and SAM2 are loaded through transformers.
RUN python -m pip install --upgrade pip setuptools wheel \
    && python -m pip install \
        --index-url https://download.pytorch.org/whl/cpu \
        "torch==${TORCH_VERSION}" \
        "torchvision==${TORCHVISION_VERSION}" \
    && python -m pip install -r /app/requirements.txt \
    && python - <<'PYVERIFY'
import torch
import torchvision

print("Torch version:", torch.__version__)
print("Torchvision version:", torchvision.__version__)
print("CUDA available:", torch.cuda.is_available())
PYVERIFY

# Create the runtime user and persistent model-cache locations before
# copying application code.
RUN groupadd --system --gid 10001 vision \
    && useradd \
        --system \
        --uid 10001 \
        --gid vision \
        --home-dir /home/vision \
        --create-home \
        --shell /usr/sbin/nologin \
        vision \
    && mkdir -p \
        /models/huggingface/hub \
        /models/huggingface/transformers \
        /models/torch \
        /models/cache \
        /tmp/terravision \
    && chown -R vision:vision \
        /models \
        /tmp/terravision \
        /home/vision

COPY --chown=vision:vision app /app/app

USER vision

EXPOSE ${APP_PORT}

HEALTHCHECK \
    --interval=30s \
    --timeout=10s \
    --start-period=60s \
    --retries=5 \
    CMD python -c \
        "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:' + os.getenv('APP_PORT', '8001') + '/health', timeout=8).read()" \
        || exit 1

CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${APP_PORT} --workers 1 --timeout-keep-alive 120"]
