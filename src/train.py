"""src/train.py — pipeline training modular: data -> validasi -> train -> evaluasi -> quality gate -> registry.

Contoh penggunaan (venv aktif, container MLflow menyala):
    python -m src.train                                              # baseline dari config.yaml
    python -m src.train --max-depth 2                                # contoh model DITOLAK quality gate
    python -m src.train --n-estimators 300 --max-features 0.5        # kandidat v2 lebih baik
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import warnings

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")

import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.config import CATEGORICAL_FEATURES, NUMERIC_FEATURES, load_config
from src.data import DataValidationError, file_hash, load_data, split, validate
from src.evaluate import QualityGateError, evaluate, format_usd, quality_gate
from src.registry import alias_version, get_client

warnings.filterwarnings("ignore", message="Hint: Inferred schema contains integer")

# MLflow 3.x menyimpan model sklearn dengan format aman skops; tipe pohon & imputer didaftarkan eksplisit.
TRUSTED_TYPES = ["numpy.dtype", "sklearn.tree._tree.Tree"]


def build_pipeline(params: dict, random_state: int) -> Pipeline:
    """Satukan preprocessing + model dalam SATU sklearn.Pipeline (mencegah training-serving skew)."""
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])
    prep = ColumnTransformer(
        transformers=[
            ("num", num_pipe, NUMERIC_FEATURES),
            ("cat", cat_pipe, CATEGORICAL_FEATURES),
        ]
    )
    model = RandomForestRegressor(random_state=random_state, n_jobs=-1, **params)
    return Pipeline([("preprocess", prep), ("model", model)])


def git_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _number(text: str):
    """Konversi argumen CLI '0.5' -> 0.5, '3' -> 3, 'sqrt' -> 'sqrt'."""
    for cast in (int, float):
        try:
            return cast(text)
        except ValueError:
            pass
    return text


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Latih model Ames House Price + log ke MLflow")
    ap.add_argument("--n-estimators", type=int)
    ap.add_argument("--max-depth", type=int)
    ap.add_argument("--max-features", type=_number)
    ap.add_argument("--min-samples-leaf", type=int)
    ap.add_argument("--max-mae", type=float, help="override batas quality gate (USD)")
    ap.add_argument("--run-name", help="nama run di MLflow (default dibentuk dari hyperparameter)")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = load_config()
    params = dict(cfg.model_params)
    for key in ("n_estimators", "max_depth", "max_features", "min_samples_leaf"):
        if getattr(args, key) is not None:
            params[key] = getattr(args, key)
    max_mae = args.max_mae if args.max_mae is not None else cfg.max_mae
    run_name = args.run_name or (
        f"rf{params['n_estimators']}-depth{params['max_depth']}"
        f"-mf{params['max_features']}-leaf{params['min_samples_leaf']}"
    )

    # 1-2. Load & validasi data
    try:
        df = validate(load_data(cfg.data_path), min_rows=cfg.min_rows)
    except (DataValidationError, FileNotFoundError) as err:
        print(f"[DATA GAGAL] {err}")
        return 1
    X_train, X_test, y_train, y_test = split(df, cfg.test_size, cfg.random_state)

    client = get_client(cfg)
    mlflow.set_experiment(cfg.experiment)

    try:
        with mlflow.start_run(run_name=run_name) as run:
            # 3. Tracking: catat parameter, tag reproduksibilitas, dan metrik
            mlflow.log_params({
                **params,
                "random_state": cfg.random_state,
                "test_size": cfg.test_size,
                "n_rows": len(df),
                "n_train": len(X_train),
                "n_test": len(X_test),
            })
            mlflow.set_tags({
                "git_sha": git_sha(),
                "data_hash": file_hash(cfg.data_path),
                "max_mae": max_mae,
                "dataset": "ames-housing-openml-v1",
            })

            # 4-5. Train + evaluasi di holdout test set yang konsisten
            pipe = build_pipeline(params, cfg.random_state).fit(X_train, y_train)
            metrics = evaluate(pipe, X_test, y_test)
            mlflow.log_metrics(metrics)
            print(
                f"\nRun '{run_name}': MAE {format_usd(metrics['mae'])} | "
                f"RMSE {format_usd(metrics['rmse'])} | R2 {metrics['r2']:.3f} | "
                f"MAPE {metrics['mape_pct']:.1f}%"
            )

            # 6. Quality gate: gagal -> raise QualityGateError -> run status FAILED, tidak didaftarkan
            quality_gate(metrics, max_mae)
            mlflow.set_tag("quality_gate", "passed")

            # 7. Lolos gate -> simpan artifact Pipeline & daftarkan ke MLflow Model Registry
            info = mlflow.sklearn.log_model(
                pipe,
                name="model",
                registered_model_name=cfg.model_name,
                input_example=X_train.head(3),
                signature=infer_signature(X_train, pipe.predict(X_train)),
                skops_trusted_types=TRUSTED_TYPES,
            )
    except QualityGateError as err:
        client.set_tag(run.info.run_id, "quality_gate", "failed")
        print(f"[GATE GAGAL] {err}")
        print("             Model TIDAK didaftarkan. Run tetap tercatat di MLflow (status FAILED).")
        return 1

    # 8. Beri alias @challenger; jika belum ada @champion, otomatis jadi @champion pertama
    version = str(info.registered_model_version)
    client.set_registered_model_alias(cfg.model_name, "challenger", version)
    print(
        f"[GATE LOLOS] MAE <= {format_usd(max_mae)} -> terdaftar sebagai "
        f"{cfg.model_name} v{version} (@challenger)"
    )
    if alias_version(client, cfg.model_name, "champion") is None:
        client.set_registered_model_alias(cfg.model_name, "champion", version)
        print(f"             Belum ada champion -> v{version} langsung jadi @champion")
    else:
        print("             Bandingkan & promosikan dengan: python scripts/promote.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
