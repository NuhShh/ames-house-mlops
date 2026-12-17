"""app/schemas.py — kontrak input/output API berbasis Pydantic v2 untuk Ames Housing."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Neighborhood = Literal[
    "Blmngtn", "Blueste", "BrDale", "BrkSide", "ClearCr",
    "CollgCr", "Crawfor", "Edwards", "Gilbert", "IDOTRR",
    "MeadowV", "Mitchel", "NAmes", "NoRidge", "NPkVill",
    "NridgHt", "NWAmes", "OldTown", "SWISU", "Sawyer",
    "SawyerW", "Somerst", "StoneBr", "Timber", "Veenker",
]

BldgType = Literal["1Fam", "2fmCon", "Duplex", "TwnhsE", "Twnhs"]


class HouseFeatures(BaseModel):
    """Satu properti = satu baris fitur. Nama & tipe kolom cocok persis dengan data training."""

    overall_qual: int = Field(ge=1, le=10, examples=[7], description="Kualitas material & finishing (1-10)")
    gr_liv_area: int = Field(gt=0, le=10_000, examples=[1710], description="Luas ruang tinggal atas tanah (sq ft)")
    total_bsmt_sf: int = Field(ge=0, le=10_000, examples=[856], description="Luas total basement (sq ft)")
    garage_cars: int = Field(ge=0, le=6, examples=[2], description="Kapasitas mobil garasi")
    full_bath: int = Field(ge=0, le=6, examples=[2], description="Jumlah kamar mandi penuh")
    year_built: int = Field(ge=1870, le=2026, examples=[2003], description="Tahun pembangunan")
    lot_area: int = Field(gt=0, le=250_000, examples=[8450], description="Luas lahan (sq ft)")
    neighborhood: Neighborhood = Field(examples=["CollgCr"], description="Kawasan di Ames, Iowa")
    bldg_type: BldgType = Field(examples=["1Fam"], description="Tipe bangunan")


class PredictionResponse(BaseModel):
    sale_price_usd: int = Field(description="Prediksi harga jual rumah (USD)")
    model_version: str = Field(description="Versi model MLflow Registry yang melayani request")
    request_id: str = Field(description="ID unik untuk audit & pelacakan log")
    latency_ms: float = Field(description="Durasi inferensi model (milidetik)")
