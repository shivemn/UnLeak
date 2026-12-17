# One image for the API and the workers. ARM64 (Oracle A1) and x86-64 both work.
# SHIELD=0 leaves out Shield (PyTorch, diffusers and its encoders: about 1.5 GB).
# SPEECH=0 leaves out the speech model (about 630 MB): audio files then fail as
# unchecked, and videos keep their sound as it is.
# NAMES=0 leaves out the names-and-addresses model (GLiNER, ONNX, about 200 MB, plus
# PyTorch if Shield is left out too): --names then reports that names were not checked.
ARG SHIELD=1
ARG SPEECH=1
ARG NAMES=1

# nsjail (the stage sandbox), built from Google's source at a pinned release commit,
# on the same base as the runtime so its shared libraries match.
FROM python:3.12-slim AS nsjail
ARG NSJAIL_COMMIT=f78475530b46d0186111a9096b30725f816b55fe
RUN apt-get update && apt-get install -y --no-install-recommends autoconf bison flex gcc g++ git \
      ca-certificates libprotobuf-dev libnl-route-3-dev libtool make pkg-config protobuf-compiler \
 && rm -rf /var/lib/apt/lists/*
RUN git clone --depth 1 --branch 3.6 https://github.com/google/nsjail /nsjail \
 && cd /nsjail && test "$(git rev-parse HEAD)" = "$NSJAIL_COMMIT" \
 && make -j"$(nproc)" && strip nsjail

FROM python:3.12-slim AS build
ARG SHIELD
ARG NAMES
# jpeglib (block-level JPEG editing) at its 1.0.2 release, built from its GitHub source with
# deploy/jpeglib-write-all-components.patch (its PyPI source lacks its C headers, and it has
# no ARM64 wheel).
ARG JPEGLIB_COMMIT=039804ffb96d30cae7c00d76c4c029f4caa73af1
# A compiler and git, for the dependencies that build from source on ARM64 (Oracle A1).
RUN apt-get update && apt-get install -y --no-install-recommends build-essential git \
 && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN extras=server; [ "$SHIELD" = 1 ] && extras=$extras,shield; [ "$NAMES" = 1 ] && extras=$extras,ner; \
    pip wheel --no-cache-dir --wheel-dir /wheels \
      --extra-index-url https://download.pytorch.org/whl/cpu ".[$extras]"
# jpeglib from its source on both architectures, with a one-line fix: as published it
# writes only three components' coefficients, so edits to a CMYK file's black would be lost.
COPY deploy/jpeglib-write-all-components.patch /tmp/
RUN rm -f /wheels/jpeglib-*.whl \
 && git init -q /tmp/jpeglib && cd /tmp/jpeglib \
 && git fetch -q --depth 1 https://github.com/martinbenes1996/jpeglib "$JPEGLIB_COMMIT" \
 && git checkout -q FETCH_HEAD && git apply /tmp/jpeglib-write-all-components.patch \
 && pip wheel --no-cache-dir --no-deps --wheel-dir /wheels /tmp/jpeglib

FROM python:3.12-slim
ARG SHIELD
ARG SPEECH
ARG NAMES
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    UNLEAK_SCRATCH_ROOT=/scratch UNLEAK_MODEL_DIR=/models HF_HOME=/tmp/hf HF_HUB_OFFLINE=1 \
    UNLEAK_DATABASE_URL=sqlite:////data/unleak.db
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 libnl-route-3-200 \
      $(apt-cache search --names-only '^libprotobuf[0-9]+(t64)?$' | cut -d' ' -f1 | sort | tail -1) \
 && rm -rf /var/lib/apt/lists/*
COPY --from=nsjail /nsjail/nsjail /usr/local/bin/nsjail
RUN --mount=type=bind,from=build,source=/wheels,target=/wheels \
    extras=server; models="--signatures --plates"; [ "$SHIELD" = 1 ] && extras=$extras,shield && models="$models --shield"; \
    [ "$SPEECH" = 1 ] && models="$models --speech"; \
    [ "$NAMES" = 1 ] && extras=$extras,ner && models="$models --names"; \
    pip install --no-cache-dir --no-index --find-links=/wheels "unleak[$extras]" \
 && pip install --no-cache-dir --no-index --no-deps --find-links=/wheels jpeglib \
 && python -c "from unleak.formats.image import jpeg; assert jpeg.writes_all_components(), 'jpeglib without the fix'" \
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
