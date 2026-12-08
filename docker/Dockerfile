# Late-delivery API + MLflow server image (Day 7).
#
#   docker build -f docker/Dockerfile -t ds-intern-api:1.0 .
#
# Stage 1 installs ONLY the pinned "serving" dependency group from uv.lock into a
# virtual environment; stage 2 copies that environment and the code into a slim image
# that runs as a non-root user. No compilers or uv in the final image.

FROM python:3.12.16-slim AS builder
COPY --from=ghcr.io/astral-sh/uv:0.13.10 /uv /bin/uv
ENV UV_PROJECT_ENVIRONMENT=/app/.venv \
    UV_PYTHON_DOWNLOADS=never \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --only-group serving --no-install-project


FROM python:3.12.16-slim AS runtime
# libgomp1: OpenMP runtime needed by LightGBM / scikit-learn
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 app \
    && mkdir -p /mlflow && chown app:app /mlflow
WORKDIR /app
COPY --from=builder /app/.venv /app/.venv
COPY src ./src
COPY sql ./sql
# WEB_CONCURRENCY = number of uvicorn worker processes. One prediction needs ~34 ms of
# CPU and Python uses one core per process, so throughput scales with workers.
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONPATH=/app/src \
    PYTHONUNBUFFERED=1 \
    MLFLOW_DISABLE_AGENT_HINT=1 \
    WEB_CONCURRENCY=2
USER app
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=60s --retries=5 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=4)"
CMD ["uvicorn", "serving.app:app", "--host", "0.0.0.0", "--port", "8000"]
