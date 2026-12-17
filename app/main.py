"""app/main.py — FastAPI service untuk prediksi Ames House Price dari MLflow Registry.

Fitur utama:
  1. Memuat model lewat MLflow Registry alias (@champion), bukan file .pkl di dalam image.
  2. Structured JSON logging (satu baris per request, tanpa PII).
  3. Metrik Prometheus (/metrics) untuk Grafana dan alerting.
  4. Hot-reload (/admin/reload) dengan proteksi X-Admin-Token dari environment variable.
"""
from __future__ import annotations

import hmac
import os
import time
import uuid
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, Header, HTTPException, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from app.logging_config import get_logger, setup_logging
from app.metrics import (
    FEATURE_GR_LIV_AREA,
    LATENCY,
    MODEL_INFO,
    PREDICTED_PRICE,
    PREDICTIONS,
    REQUESTS,
)
from app.model_loader import MODEL_ALIAS, MODEL_NAME, ModelStore
from app.schemas import HouseFeatures, PredictionResponse

setup_logging()
log = get_logger("api")
store = ModelStore()


def _update_model_info() -> None:
    MODEL_INFO.clear()
    if store.current:
        MODEL_INFO.labels(version=store.current.version).set(1)


@asynccontextmanager
async def lifespan(app: FastAPI):
    store.try_load()
    _update_model_info()
    yield


app = FastAPI(
    title="Ames House Price MLOps API",
    description="Prediksi harga rumah Ames (Kaggle House Prices) — model dari MLflow Registry + Prometheus/Grafana",
    version="1.0.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def observe_requests(request: Request, call_next):
    """Catat request counter dan histogram latency untuk seluruh endpoint kecuali /metrics."""
    start = time.perf_counter()
    response = await call_next(request)
    route = request.scope.get("route")
    endpoint = route.path if route else "unmatched"
    if endpoint != "/metrics":
        REQUESTS.labels(endpoint=endpoint, status=str(response.status_code)).inc()
        LATENCY.labels(endpoint=endpoint).observe(time.perf_counter() - start)
        if response.status_code >= 400:
            log.warning(
                "request_failed",
                extra={"fields": {"endpoint": endpoint, "status": response.status_code}},
            )
    return response


@app.get("/")
def root():
    return {
        "message": "Ames House Price MLOps API",
        "docs": "/docs",
        "health": "/health",
        "metrics": "/metrics",
    }


@app.get("/health")
def health():
    cur = store.current
    return {
        "status": "ok" if cur else "degraded",
        "model_name": MODEL_NAME,
        "model_alias": MODEL_ALIAS,
        "model_version": cur.version if cur else None,
        "run_id": cur.run_id if cur else None,
        "detail": None if cur else store.last_error,
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(features: HouseFeatures, request: Request, response: Response):
    current = store.current
    if current is None:
        raise HTTPException(
            503,
            "Model belum tersedia di registry: jalankan python -m src.train lalu POST /admin/reload",
        )

    request_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
    start = time.perf_counter()
    try:
        payload = features.model_dump()
        X = pd.DataFrame([payload])
        price = float(current.model.predict(X)[0])
    except Exception:
        log.exception(
            "prediction_failed",
            extra={"fields": {"request_id": request_id, "model_version": current.version}},
        )
        raise HTTPException(500, "Inferensi model gagal") from None

    latency_ms = round((time.perf_counter() - start) * 1000, 2)
    predicted_usd = round(price)

    # Satu baris log JSON per request (untuk audit dan analisis drift, bebas PII)
    log.info(
        "prediction",
        extra={
            "fields": {
                "request_id": request_id,
                "model_version": current.version,
                "features": payload,
                "prediction": predicted_usd,
                "latency_ms": latency_ms,
            }
        },
    )

    # Catat metrik ke Prometheus
    PREDICTIONS.labels(model_version=current.version).inc()
    PREDICTED_PRICE.observe(price)
    FEATURE_GR_LIV_AREA.observe(features.gr_liv_area)

    response.headers["X-Request-ID"] = request_id
    return PredictionResponse(
        sale_price_usd=predicted_usd,
        model_version=current.version,
        request_id=request_id,
        latency_ms=latency_ms,
    )


@app.post("/admin/reload")
def reload_model(x_admin_token: str | None = Header(default=None)):
    """Muat ulang model @champion dari MLflow Registry tanpa rebuild Docker image.

    Jika env ADMIN_TOKEN diset, request wajib menyertakan header X-Admin-Token yang cocok.
    """
    expected_token = os.getenv("ADMIN_TOKEN", "")
    if expected_token:
        if not x_admin_token or not hmac.compare_digest(x_admin_token, expected_token):
            log.warning("admin_reload_unauthorized")
            raise HTTPException(401, "Token admin tidak valid atau kosong (header X-Admin-Token)")

    try:
        old, new = store.reload()
    except Exception as err:  # noqa: BLE001
        log.error("model_reload_failed", extra={"fields": {"error": str(err)[:300]}})
        raise HTTPException(503, f"Gagal memuat @{MODEL_ALIAS}: {err.__class__.__name__}") from None

    _update_model_info()
    log.info("model_reloaded", extra={"fields": {"old_version": old, "new_version": new}})
    return {"old_version": old, "new_version": new}


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
