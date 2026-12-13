# One image for the API and the workers. ARM64 (Oracle A1) and x86-64 both work.
# SHIELD=0 leaves out Shield (PyTorch, diffusers and its encoders: about 1.5 GB).
# SPEECH=0 leaves out the speech model (about 630 MB): audio files then fail as
# unchecked, and videos keep their sound as it is.
ARG SHIELD=1
ARG SPEECH=1

FROM python:3.12-slim AS build
ARG SHIELD
# A compiler, for the few dependencies that build from source on ARM64 (Oracle A1).
RUN apt-get update && apt-get install -y --no-install-recommends build-essential \
 && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN extras=server; [ "$SHIELD" = 1 ] && extras=server,shield; \
    pip wheel --no-cache-dir --wheel-dir /wheels \
      --extra-index-url https://download.pytorch.org/whl/cpu ".[$extras]"

FROM python:3.12-slim
ARG SHIELD
ARG SPEECH
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    UNLEAK_SCRATCH_ROOT=/scratch UNLEAK_MODEL_DIR=/models HF_HOME=/tmp/hf HF_HUB_OFFLINE=1 \
    UNLEAK_DATABASE_URL=sqlite:////data/unleak.db
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
 && rm -rf /var/lib/apt/lists/*
RUN --mount=type=bind,from=build,source=/wheels,target=/wheels \
    extras=server; models=""; [ "$SHIELD" = 1 ] && extras=server,shield && models=--shield; \
    [ "$SPEECH" = 1 ] && models="$models --speech"; \
    pip install --no-cache-dir --no-index --find-links=/wheels "unleak[$extras]" \
 && unleak models $models && chmod -R a+rX /models \
 && useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin unleak \
 && mkdir /scratch && chown unleak /scratch && chmod 700 /scratch \
 && mkdir /data && chown unleak /data && chmod 700 /data
# Models are baked in and checksum-verified at build; nothing is fetched at runtime.
ENV UNLEAK_OFFLINE=1
USER unleak
# Job metadata for a single container (Compose uses Postgres instead).
WORKDIR /data
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz')"
CMD ["unleak", "serve", "--host", "0.0.0.0", "--port", "8000"]
