"""app/model_loader.py — muat model @champion langsung dari MLflow Model Registry."""
from __future__ import annotations

import logging
import os
import threading
from dataclasses import dataclass

import mlflow
from mlflow import MlflowClient

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")

MODEL_NAME = os.getenv("MODEL_NAME", "ames-house-price")
MODEL_ALIAS = os.getenv("MODEL_ALIAS", "champion")

log = logging.getLogger("api.model")


@dataclass
class LoadedModel:
    model: mlflow.pyfunc.PyFuncModel
    version: str
    run_id: str


def load_champion(
    name: str = MODEL_NAME,
    alias: str = MODEL_ALIAS,
) -> LoadedModel:
    """Ambil nomor versi dari alias @champion, lalu muat artefak model persis versi tersebut."""
    client = MlflowClient()  # tracking URI dibaca dari env MLFLOW_TRACKING_URI
    mv = client.get_model_version_by_alias(name, alias)
    model = mlflow.pyfunc.load_model(f"models:/{name}/{mv.version}")
    return LoadedModel(model=model, version=str(mv.version), run_id=mv.run_id)


class ModelStore:
    """Thread-safe holder untuk model aktif; mendukung hot-reload saat promote/rollback."""

    def __init__(self) -> None:
        self.current: LoadedModel | None = None
        self.last_error: str | None = None
        self._lock = threading.Lock()

    def reload(self) -> tuple[str | None, str]:
        new = load_champion()
        with self._lock:
            old = self.current
            self.current = new
            self.last_error = None
        return (old.version if old else None), new.version

    def try_load(self) -> None:
        """Dipanggil saat startup. Jika registry masih kosong, API tetap hidup dengan status degraded."""
        try:
            _, version = self.reload()
            log.info(
                "model_loaded",
                extra={
                    "fields": {
                        "model_name": MODEL_NAME,
                        "alias": MODEL_ALIAS,
                        "model_version": version,
                    }
                },
            )
        except Exception as err:  # noqa: BLE001
            self.last_error = f"{err.__class__.__name__}: {err}"[:300]
            log.error(
                "model_load_failed",
                extra={
                    "fields": {
                        "model_name": MODEL_NAME,
                        "alias": MODEL_ALIAS,
                        "error": self.last_error,
                    }
                },
            )
