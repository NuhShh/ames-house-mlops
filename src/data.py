"""src/data.py — load data, validasi skema & domain, lalu split deterministik.

Data rusak dihentikan di awal pipeline sebelum training berjalan.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import BLDG_TYPES, FEATURES, NEIGHBORHOODS, TARGET


class DataValidationError(ValueError):
    """Data gagal validasi dan tidak layak digunakan untuk training."""


def load_data(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} tidak ditemukan. Jalankan dulu: python scripts/prepare_data.py"
        )
    return pd.read_csv(path)


def validate(df: pd.DataFrame, min_rows: int = 500) -> pd.DataFrame:
    """Validasi kualitas data Ames Housing (minimal 5 cek domain & skema)."""
    # 1. Cek kelengkapan kolom wajib
    missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing:
        raise DataValidationError(f"Kolom wajib tidak ada: {missing}")

    problems: list[str] = []

    # 2. Cek jumlah baris minimal
    if len(df) < min_rows:
        problems.append(f"jumlah baris hanya {len(df)} (< {min_rows})")

    # 3. Cek nilai kosong (null)
    nulls = df[FEATURES + [TARGET]].isna().sum()
    if nulls.any():
        problems.append(f"ada nilai kosong: {nulls[nulls > 0].to_dict()}")

    # 4. Cek batas fisik/numerik yang masuk akal
    if (df[["gr_liv_area", "lot_area", TARGET]] <= 0).any().any():
        problems.append("ada gr_liv_area, lot_area, atau sale_price <= 0")
    if (df["total_bsmt_sf"] < 0).any():
        problems.append("ada total_bsmt_sf negatif")
    if (~df["overall_qual"].between(1, 10)).any():
        problems.append("ada overall_qual di luar rentang 1..10")
    if (~df["year_built"].between(1870, 2026)).any():
        problems.append("ada year_built di luar rentang 1870..2026")

    # 5. Cek kategori dikenal
    unknown_nb = sorted(set(df["neighborhood"].dropna()) - set(NEIGHBORHOODS))
    if unknown_nb:
        problems.append(f"neighborhood tidak dikenal: {unknown_nb}")
    unknown_bldg = sorted(set(df["bldg_type"].dropna()) - set(BLDG_TYPES))
    if unknown_bldg:
        problems.append(f"bldg_type tidak dikenal: {unknown_bldg}")

    if problems:
        raise DataValidationError("; ".join(problems))
    return df


def split(df: pd.DataFrame, test_size: float, random_state: int):
    """Split train/test dengan seed tetap agar evaluasi setiap model adil di holdout yang sama."""
    return train_test_split(
        df[FEATURES], df[TARGET], test_size=test_size, random_state=random_state
    )


def file_hash(path: str | Path) -> str:
    """Sidik jari SHA-256 (12 karakter pertama) untuk melacak versi dataset training."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]
