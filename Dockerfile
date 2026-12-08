# One image for the API and the workers. ARM64 (Oracle A1) and x86-64 both work.
FROM python:3.12-slim AS build
WORKDIR /src
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip wheel --no-cache-dir --wheel-dir /wheels ".[server]"

FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    UNLEAK_SCRATCH_ROOT=/scratch
RUN --mount=type=bind,from=build,source=/wheels,target=/wheels \
    pip install --no-cache-dir --no-index --find-links=/wheels "unleak[server]" \
 && useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin unleak \
 && mkdir /scratch && chown unleak /scratch && chmod 700 /scratch
USER unleak
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz')"
CMD ["unleak", "serve", "--host", "0.0.0.0", "--port", "8000"]
