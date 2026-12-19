# syntax=docker/dockerfile:1
# ---------------------------------------------------------------------------
# yt-music-production-worker - Linux/AMD64 GPU worker image
#
#   docker build -t yt-music-production-worker .
#   docker build --build-arg INSTALL_GPU_DEPS=true -t yt-music-production-worker:gpu .
#
# Model weights are NEVER baked into the image: they are downloaded at runtime
# and cached under DATA_DIR (mount it on persistent storage).
# ---------------------------------------------------------------------------
FROM python:3.11-slim-bookworm

LABEL org.opencontainers.image.source="https://github.com/arjunajith721/yt-music-production-worker" \
      org.opencontainers.image.title="yt-music-production-worker" \
      org.opencontainers.image.description="GPU worker that produces 1-2 minute YouTube music videos with ACE-Step, Blender, Wan and FFmpeg" \
      org.opencontainers.image.version="0.1.0"

ARG INSTALL_BLENDER=true
ARG BLENDER_VERSION=5.3.0
ARG BLENDER_SHA256=dacb8264197a3f7fda6001285a5a506fc97ee943881261c2c3bd63c882f22e05
ARG INSTALL_GPU_DEPS=false

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    DATA_DIR=/data \
    WORKER_MODE=embedded \
    PORT=8000

RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg curl xz-utils ca-certificates \
        libgl1 libglib2.0-0 libegl1 libsm6 libx11-6 libxcb1 libxext6 libxrender1 \
        libxfixes3 libxi6 libxxf86vm1 libxkbcommon0 \
        fonts-dejavu-core fonts-noto-core \
    && rm -rf /var/lib/apt/lists/*

# Headless Blender 5.3. This is a large download but it is cached in its own
# layer; set --build-arg INSTALL_BLENDER=false to mount Blender at runtime.
RUN if [ "$INSTALL_BLENDER" = "true" ]; then \
        curl -fsSL -o /tmp/blender.tar.xz \
          "https://download.blender.org/release/Blender${BLENDER_VERSION%.*}/blender-${BLENDER_VERSION}-linux-x64.tar.xz" && \
        echo "${BLENDER_SHA256}  /tmp/blender.tar.xz" | sha256sum -c - && \
        tar -xJf /tmp/blender.tar.xz -C /opt && \
        ln -s "/opt/blender-${BLENDER_VERSION}-linux-x64/blender" /usr/local/bin/blender && \
        rm -f /tmp/blender.tar.xz && \
        blender --version | head -n 2; \
    fi

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Optional heavy ML wheels (torch, diffusers, ...). Kept out of the default
# build so CI stays fast; enable for real generation.
COPY requirements-gpu.txt .
RUN if [ "$INSTALL_GPU_DEPS" = "true" ]; then pip install --no-cache-dir -r requirements-gpu.txt; fi

COPY app ./app
COPY blender ./blender
COPY scripts ./scripts

RUN useradd --create-home --uid 1000 worker \
    && mkdir -p /data \
    && chown -R worker:worker /data /app
USER worker

EXPOSE 8000
VOLUME ["/data"]

# SaladCloud's Container Gateway reaches the container over IPv6, so the
# health check must use the IPv6 loopback. -g disables curl URL globbing for
# the bracketed address.
HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD curl -g -fsS --max-time 5 "http://[::1]:${PORT:-8000}/health" || exit 1

# Bind the IPv6 wildcard address - the SaladCloud Container Gateway connects
# over IPv6. Uvicorn/asyncio creates an IPv6-only socket for "::", so use
# HOST=0.0.0.0 if you need IPv4-only access (e.g. plain local Docker).
CMD ["sh", "-c", "exec uvicorn app.main:create_app --factory --host \"${HOST:-::}\" --port \"${PORT:-8000}\""]
