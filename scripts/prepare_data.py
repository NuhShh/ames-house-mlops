"""scripts/prepare_data.py — unduh dataset Kaggle House Prices (Ames Housing) via OpenML
dan siapkan tiga split deterministik untuk training, trafik normal, dan skenario drift.

Sumber dataset:
  Ames Housing Dataset (Dean De Cock, 2011) — identik dengan kompetisi Kaggle
  "House Prices - Advanced Regression Techniques" (1.460 baris, Public Domain / CC0).
  Diunduh otomatis lewat OpenML (`house_prices`, version=1) tanpa perlu Kaggle API key.

Penggunaan:
    python scripts/prepare_data.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]

COLUMN_MAP = {
    "OverallQual": "overall_qual",
    "GrLivArea": "gr_liv_area",
    "TotalBsmtSF": "total_bsmt_sf",
    "GarageCars": "garage_cars",
    "FullBath": "full_bath",
    "YearBuilt": "year_built",
    "LotArea": "lot_area",
    "Neighborhood": "neighborhood",
    "BldgType": "bldg_type",
    "SalePrice": "sale_price",
}

LUXURY_SUBURBS = ["NridgHt", "NoRidge", "Somerst", "CollgCr", "StoneBr", "Timber"]


def fetch_ames_dataset() -> pd.DataFrame:
    """Ambil dataset Ames Housing dari OpenML dan rapikan nama kolomnya."""
    print("Mengunduh dataset Ames Housing (OpenML 'house_prices' v1)...")
    bunch = fetch_openml(name="house_prices", version=1, as_frame=True, parser="auto")
    raw = bunch.frame
    df = raw[list(COLUMN_MAP.keys())].rename(columns=COLUMN_MAP).copy()

    int_cols = [
        "overall_qual",
        "gr_liv_area",
        "total_bsmt_sf",
        "garage_cars",
        "full_bath",
        "year_built",
        "lot_area",
        "sale_price",
    ]
    for col in int_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=list(COLUMN_MAP.values())).copy()
    for col in int_cols:
        df[col] = df[col].astype(int)
    df["neighborhood"] = df["neighborhood"].astype(str)
    df["bldg_type"] = df["bldg_type"].astype(str)

    # Buang anomali ekstrem (jika ada) agar data dasar bersih
    df = df[(df["gr_liv_area"] > 0) & (df["lot_area"] > 0) & (df["sale_price"] > 0)].reset_index(drop=True)
    return df


def build_drift_dataset(base_df: pd.DataFrame, n_samples: int = 300, seed: int = 2026) -> pd.DataFrame:
    """Simulasikan pergeseran pasar properti baru (data drift + inflasi harga).

    Skenario realistis:
    - Mayoritas listing baru berasal dari pengembangan klaster modern/premium
      (NridgHt, NoRidge, Somerst, CollgCr, StoneBr, Timber).
    - Ukuran luas ruang tinggal (gr_liv_area) rata-rata 35% lebih besar dan
      bangunan lebih baru (+12 tahun, max 2010) dengan kualitas lebih tinggi.
    - Inflasi harga properti pasar +18% (concept drift) sehingga MAE live meningkat.
    """
    rng = np.random.default_rng(seed)

    suburb_pool = base_df[base_df["neighborhood"].isin(LUXURY_SUBURBS)]
    other_pool = base_df[~base_df["neighborhood"].isin(LUXURY_SUBURBS)]

    n_suburb = int(n_samples * 0.78)
    n_other = n_samples - n_suburb
    sample_suburb = suburb_pool.sample(n=n_suburb, replace=True, random_state=seed)
    sample_other = other_pool.sample(n=n_other, replace=True, random_state=seed + 1)
    drifted = pd.concat([sample_suburb, sample_other], ignore_index=True)

    # Perturbasi fitur numerik yang masuk akal secara domain
    area_scale = rng.uniform(1.22, 1.48, size=len(drifted))
    drifted["gr_liv_area"] = np.clip((drifted["gr_liv_area"] * area_scale).round().astype(int), 600, 6000)
    drifted["total_bsmt_sf"] = np.clip((drifted["total_bsmt_sf"] * rng.uniform(1.10, 1.30, size=len(drifted))).round().astype(int), 0, 5000)
    drifted["year_built"] = np.clip(drifted["year_built"] + rng.integers(8, 20, size=len(drifted)), 1950, 2010)
    drifted["overall_qual"] = np.clip(drifted["overall_qual"] + rng.choice([0, 1, 1], size=len(drifted)), 1, 10)
    drifted["lot_area"] = np.clip((drifted["lot_area"] * rng.uniform(1.05, 1.25, size=len(drifted))).round().astype(int), 1500, 100000)

    # Inflasi pasar + efek luas tambahan (simulasi concept drift pada ground truth)
    price_boost = 1.18 * (area_scale ** 0.75)
    drifted["sale_price"] = (drifted["sale_price"] * price_boost).round().astype(int)
    return drifted.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Siapkan train.csv, live_normal.csv, dan live_drift.csv")
    ap.add_argument("--out-dir", default=str(ROOT / "data"))
    ap.add_argument("--seed", type=int, default=47)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = fetch_ames_dataset()
    # 80% data training (~1.168 baris), 20% data produksi normal (~292 baris)
    train_df, live_normal_df = train_test_split(df, test_size=0.20, random_state=args.seed)
    live_drift_df = build_drift_dataset(live_normal_df, n_samples=300, seed=args.seed + 100)

    train_path = out_dir / "train.csv"
    normal_path = out_dir / "live_normal.csv"
    drift_path = out_dir / "live_drift.csv"

    train_df.to_csv(train_path, index=False)
    live_normal_df.to_csv(normal_path, index=False)
    live_drift_df.to_csv(drift_path, index=False)

    print(f"[OK] {train_path.relative_to(ROOT)} : {len(train_df)} baris | "
          f"mean gr_liv_area={train_df['gr_liv_area'].mean():.1f} sqft | "
          f"mean sale_price=${train_df['sale_price'].mean():,.0f}")
    print(f"[OK] {normal_path.relative_to(ROOT)} : {len(live_normal_df)} baris | "
          f"mean gr_liv_area={live_normal_df['gr_liv_area'].mean():.1f} sqft | "
          f"mean sale_price=${live_normal_df['sale_price'].mean():,.0f}")
    print(f"[OK] {drift_path.relative_to(ROOT)} : {len(live_drift_df)} baris | "
          f"mean gr_liv_area={live_drift_df['gr_liv_area'].mean():.1f} sqft | "
          f"mean sale_price=${live_drift_df['sale_price'].mean():,.0f}")


if __name__ == "__main__":
    main()
