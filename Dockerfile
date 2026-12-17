# syntax=docker/dockerfile:1
#
# Afro Re-Creation Engine — RunPod Serverless worker image.
#
# The RE-CREATION lane of Ron's remix app: ACE-Step 1.5's `cover`
# task rebuilds a song with a NEW beat / drums / instruments in a
# prompted style while the melody and song form survive — the Tooni
# "Sway" trick, open-source. (The older afro-remix-engine only
# separates stems; this lane replaces DJ-overlay mashups.)
#
# EVERY download in this file happens where this Dockerfile is built —
# inside GitHub Actions. The ACE-Step weights are baked into the image
# there; a cold RunPod worker downloads NOTHING at job time, and
# nothing is ever downloaded on Ron's phone or on the Muse VM.
#
# Base: CUDA 12.8 runtime (ACE-Step 1.5 pins torch 2.10 +cu128 on
# Linux). Python 3.12 + the locked dependency set come from uv,
# exactly as the upstream project installs itself.

FROM nvidia/cuda:12.8.1-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    ACESTEP_PROJECT_ROOT=/opt/acestep \
    RECREATE_WORK=/tmp/recreate \
    HF_HOME=/opt/hf-cache \
    PATH=/opt/acestep/.venv/bin:/root/.local/bin:$PATH

RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg \
        libsndfile1 \
        git \
        curl \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# uv (upstream's installer) — manages its own Python 3.12 + venv.
RUN curl -LsSf https://astral.sh/uv/install.sh | \
    UV_INSTALL_DIR=/usr/local/bin sh

# ---------------------------------------------------------------------------
# ACE-Step 1.5 source, pinned to the commit current when this lane was
# built, installed with its own lockfile.
# ---------------------------------------------------------------------------
RUN git clone https://github.com/ACE-Music/ACE-Step-1.5.git /opt/acestep \
    && cd /opt/acestep \
    && git checkout 2e59c9d00d62c86ddb3d3b779203a20663f001f7 \
    && uv sync --frozen \
    && uv pip install --python /opt/acestep/.venv/bin/python runpod

# ---------------------------------------------------------------------------
# Bake the model weights into the image, here in the build, so no
# worker ever downloads them at job time.
# ---------------------------------------------------------------------------
COPY bake_models.py /opt/bake_models.py
RUN /opt/acestep/.venv/bin/python /opt/bake_models.py

# ---------------------------------------------------------------------------
# Handler
# ---------------------------------------------------------------------------
COPY handler.py /opt/recreate/handler.py
WORKDIR /opt/recreate
RUN /opt/acestep/.venv/bin/python /opt/recreate/handler.py --selftest

CMD ["/opt/acestep/.venv/bin/python", "-u", "/opt/recreate/handler.py"]
