"""src/registry.py — helper untuk MLflow Model Registry dan reload API."""
from __future__ import annotations

import os

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")

import mlflow
import requests
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from src.config import Config
from src.evaluate import format_usd


def get_client(cfg: Config) -> MlflowClient:
    mlflow.set_tracking_uri(cfg.tracking_uri)
    return MlflowClient()


def alias_version(client: MlflowClient, name: str, alias: str) -> str | None:
    """Kembalikan nomor versi yang ditunjuk alias (mis. @champion), atau None jika belum ada."""
    try:
        return str(client.get_model_version_by_alias(name, alias).version)
    except MlflowException:
        return None


def version_mae(client: MlflowClient, name: str, version: str) -> float | None:
    """Ambil MAE holdout test set dari run yang menghasilkan versi model ini."""
    mv = client.get_model_version(name, version)
    return client.get_run(mv.run_id).data.metrics.get("mae")


def print_registry(client: MlflowClient, name: str) -> None:
    """Cetak ringkasan seluruh versi model beserta MAE dan alias aktifnya."""
    aliases = client.get_registered_model(name).aliases
    by_version: dict[str, list[str]] = {}
    for alias, ver in aliases.items():
        by_version.setdefault(str(ver), []).append("@" + alias)
    versions = sorted(
        client.search_model_versions(f"name='{name}'"),
        key=lambda v: int(v.version),
    )
    print(f"\nRegistry '{name}':")
    for mv in versions:
        mae = client.get_run(mv.run_id).data.metrics.get("mae")
        mae_txt = format_usd(mae) if mae is not None else "-"
        tags_str = " ".join(sorted(by_version.get(str(mv.version), [])))
        print(f"  v{mv.version:<3} MAE {mae_txt:<10} {tags_str}")


def reload_api(api_url: str, expected_version: str, admin_token: str | None = None) -> bool:
    """Panggil POST /admin/reload (dengan X-Admin-Token jika dikonfigurasi) dan verifikasi /health."""
    token = admin_token if admin_token is not None else os.getenv("ADMIN_TOKEN", "")
    headers = {"X-Admin-Token": token} if token else {}
    try:
        requests.post(f"{api_url}/admin/reload", headers=headers, timeout=60).raise_for_status()
        served = requests.get(f"{api_url}/health", timeout=10).json().get("model_version")
    except requests.RequestException as err:
        print(f"[PERINGATAN] API di {api_url} tidak dapat dihubungi ({err.__class__.__name__}: {err}).")
        print("             Alias sudah dipindahkan; API akan memuat versi baru saat start/reload berikutnya.")
        return True
    if str(served) != str(expected_version):
        print(f"[GAGAL] API melayani v{served}, seharusnya v{expected_version}.")
        return False
    print(f"[OK] API sekarang melayani v{served}  (cek: {api_url}/health)")
    return True
