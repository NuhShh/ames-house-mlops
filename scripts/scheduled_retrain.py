"""scripts/scheduled_retrain.py — orkestrasi retraining terjadwal (cron / Windows Task Scheduler).

Alur otomatis:
  1. Jalankan drift_report.py pada data produksi terbaru (atau lewati cek jika --force).
  2. Jika terdeteksi DRIFT (exit code 1) atau --force, panggil pipeline training yang SAMA (`src.train`).
  3. Jika training lolos quality gate, panggil `scripts/promote.py` agar hanya model lebih baik yang naik ke @champion.

Contoh penggunaan cron (Linux/macOS, setiap Senin 02:00):
    0 2 * * 1 cd /path/to/ames-house-mlops && .venv/bin/python scripts/scheduled_retrain.py --current data/live_drift.csv

Contoh pengujian manual:
    python scripts/scheduled_retrain.py --current data/live_normal.csv
    python scripts/scheduled_retrain.py --current data/live_drift.csv --n-estimators 250 --max-features 0.5
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run_step(cmd: list[str]) -> int:
    print(f"\n>>> Menjalankan: {' '.join(cmd)}")
    proc = subprocess.run(cmd, cwd=ROOT)
    return proc.returncode


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--current", default="data/live_drift.csv", help="data live untuk pengecekan drift")
    ap.add_argument("--force", action="store_true", help="paksa retrain walau tidak terdeteksi drift")
    ap.add_argument("--n-estimators", type=int, default=200)
    ap.add_argument("--max-features", default="0.5")
    ap.add_argument("--auto-promote", action="store_true", default=True)
    args = ap.parse_args()

    ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
    py = sys.executable

    # 1. Cek drift sebagai pemicu retraining
    drift_rc = run_step([py, "scripts/drift_report.py", "--current", args.current, "--no-model"])
    drift_detected = drift_rc == 1

    if not drift_detected and not args.force:
        summary = {"ts": ts, "action": "skipped", "reason": "tidak ada fitur DRIFT"}
        print("\n" + json.dumps(summary))
        return 0

    # 2. Panggil pipeline training modular yang sama persis dengan training manual
    train_cmd = [
        py, "-m", "src.train",
        "--n-estimators", str(args.n_estimators),
        "--max-features", str(args.max_features),
        "--run-name", f"scheduled-retrain-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M')}",
    ]
    train_rc = run_step(train_cmd)
    if train_rc != 0:
        summary = {"ts": ts, "action": "retrain_rejected", "reason": "gagal validasi atau quality gate"}
        print("\n" + json.dumps(summary))
        return 1

    # 3. Evaluasi promosi: hanya ganti @champion jika MAE kandidat lebih baik
    promote_rc = 0
    if args.auto_promote:
        promote_rc = run_step([
            py, "scripts/promote.py",
            "--reason", "scheduled retrain triggered by drift report",
        ])

    summary = {
        "ts": ts,
        "action": "retrained_and_checked_promotion",
        "drift_detected": drift_detected,
        "promoted": promote_rc == 0,
    }
    print("\n" + json.dumps(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
