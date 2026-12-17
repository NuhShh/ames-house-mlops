"""src/evaluate.py — evaluasi model regresi + quality gate (berani gagalkan pipeline)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error


class QualityGateError(Exception):
    """Model tidak memenuhi standar mutu sehingga tidak boleh masuk MLflow Registry."""


def evaluate(model, X, y) -> dict[str, float]:
    pred = model.predict(X)
    y_arr = np.asarray(y, dtype=float)
    pred_arr = np.asarray(pred, dtype=float)
    mape = float(np.mean(np.abs((y_arr - pred_arr) / np.clip(y_arr, 1.0, None))) * 100.0)
    return {
        "mae": float(mean_absolute_error(y_arr, pred_arr)),
        "rmse": float(root_mean_squared_error(y_arr, pred_arr)),
        "r2": float(r2_score(y_arr, pred_arr)),
        "mape_pct": mape,
    }


def quality_gate(metrics: dict[str, float], max_mae: float) -> None:
    """Gerbang mutu: MAE > max_mae -> raise QualityGateError (BUKAN sekadar print)."""
    if metrics["mae"] > max_mae:
        raise QualityGateError(
            f"MAE {format_usd(metrics['mae'])} melebihi batas {format_usd(max_mae)}"
        )


def format_usd(amount: float) -> str:
    """Format angka ke USD ringkas, mis. 19450.2 -> '$19,450'."""
    return f"${amount:,.0f}"
