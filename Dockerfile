# syntax=docker/dockerfile:1
# Multi-stage Dockerfile untuk Ames House Price API.
# Model TIDAK disimpan di dalam image — diambil dinamis dari MLflow Registry (@champion).

# ---------- Stage 1: builder ----------
FROM python:3.11-slim AS builder
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    && pip uninstall -y pip setuptools \
    && find /opt/venv -type d -name tests -prune -exec rm -rf {} +

# ---------- Stage 2: runtime ----------
FROM python:3.11-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    MLFLOW_DISABLE_TELEMETRY=true \
    MLFLOW_DISABLE_AGENT_HINT=1 \
    DO_NOT_TRACK=true \
    GIT_PYTHON_REFRESH=quiet

RUN useradd --create-home --uid 10001 appuser
WORKDIR /app
COPY --from=builder /opt/venv /opt/venv

COPY config.yaml ./
COPY src/ ./src/
COPY scripts/ ./scripts/
COPY app/ ./app/

USER appuser
EXPOSE 8000

HEALTHCHECK --interval=10s --timeout=3s --start-period=15s --retries=5 \
    CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/health')"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--no-access-log"]
