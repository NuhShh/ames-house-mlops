"""src/config.py — baca config.yaml dan izinkan override dari environment variable.

Semua angka keputusan (path data, split, hyperparameter, batas quality gate, alamat MLflow)
terpusat di config.yaml. Environment variable selalu menang atas config.yaml.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]

NUMERIC_FEATURES = [
    "overall_qual",
    "gr_liv_area",
    "total_bsmt_sf",
    "garage_cars",
    "full_bath",
    "year_built",
    "lot_area",
]
CATEGORICAL_FEATURES = [
    "neighborhood",
    "bldg_type",
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "sale_price"

# 25 kawasan resmi pada Ames Housing Dataset (Kaggle House Prices)
NEIGHBORHOODS = [
    "Blmngtn", "Blueste", "BrDale", "BrkSide", "ClearCr",
    "CollgCr", "Crawfor", "Edwards", "Gilbert", "IDOTRR",
    "MeadowV", "Mitchel", "NAmes", "NoRidge", "NPkVill",
    "NridgHt", "NWAmes", "OldTown", "SWISU", "Sawyer",
    "SawyerW", "Somerst", "StoneBr", "Timber", "Veenker",
]

# 5 tipe bangunan resmi pada Ames Housing Dataset
BLDG_TYPES = ["1Fam", "2fmCon", "Duplex", "TwnhsE", "Twnhs"]


@dataclass(frozen=True)
class Config:
    model_name: str
    experiment: str
    data_path: Path
    test_size: float
    min_rows: int
    model_params: dict
    random_state: int
    max_mae: float
    tracking_uri: str


def load_config(path: str | Path | None = None) -> Config:
    path = Path(path or os.getenv("CONFIG_PATH", ROOT / "config.yaml"))
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    model = dict(raw["model"])
    random_state = int(model.pop("random_state"))
    return Config(
        model_name=raw["project"]["model_name"],
        experiment=raw["project"]["experiment"],
        data_path=ROOT / raw["data"]["path"],
        test_size=float(raw["data"]["test_size"]),
        min_rows=int(raw["data"]["min_rows"]),
        model_params=model,
        random_state=random_state,
        max_mae=float(os.getenv("MAX_MAE", raw["quality_gate"]["max_mae"])),
        tracking_uri=os.getenv("MLFLOW_TRACKING_URI", raw["mlflow"]["tracking_uri"]),
    )
