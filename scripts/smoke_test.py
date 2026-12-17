"""scripts/smoke_test.py — verifikasi cepat kesehatan API setelah start/deploy/promote/rollback.

Contoh:
    python scripts/smoke_test.py
    python scripts/smoke_test.py --url http://localhost:8000 --expect-version 2
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import requests

SAMPLE = {
    "overall_qual": 7,
    "gr_liv_area": 1710,
    "total_bsmt_sf": 856,
    "garage_cars": 2,
    "full_bath": 2,
    "year_built": 2003,
    "lot_area": 8450,
    "neighborhood": "CollgCr",
    "bldg_type": "1Fam",
}


def main() -> int:
    ap = argparse.ArgumentParser(description="Smoke test endpoint FastAPI Ames House Price")
    ap.add_argument("--url", default=os.getenv("API_URL", "http://localhost:8000"))
    ap.add_argument("--expect-version", help="versi model yang diharapkan dilayani")
    ap.add_argument("--wait", type=int, default=30, help="batas waktu tunggu API siap (detik)")
    args = ap.parse_args()
    url = args.url.rstrip("/")
    failures: list[str] = []

    def check(name: str, ok: bool, info: str = "") -> None:
        print(f"[{'OK' if ok else 'GAGAL'}] {name} {info}")
        if not ok:
            failures.append(name)

    deadline = time.time() + args.wait
    while True:
        try:
            health = requests.get(f"{url}/health", timeout=5)
            break
        except requests.RequestException:
            if time.time() > deadline:
                print(f"[GAGAL] API tidak dapat dihubungi di {url}")
                return 1
            time.sleep(2)

    body = health.json()
    check("GET /health -> 200", health.status_code == 200)
    check(
        "Model @champion sudah dimuat",
        body.get("model_version") is not None,
        f"(version={body.get('model_version')}, status={body.get('status')}, detail={body.get('detail')})",
    )
    if args.expect_version:
        check(
            f"Melayani versi v{args.expect_version}",
            str(body.get("model_version")) == str(args.expect_version),
        )

    r = requests.post(f"{url}/predict", json=SAMPLE, timeout=10)
    ok_pred = r.status_code == 200 and 30_000 < r.json().get("sale_price_usd", 0) < 1_500_000
    check(
        "POST /predict valid -> 200 & harga wajar",
        ok_pred,
        f"-> {r.status_code} {r.text[:140]}",
    )

    bad = dict(SAMPLE, neighborhood="UnknownCity")
    r_bad = requests.post(f"{url}/predict", json=bad, timeout=10)
    check(
        "POST /predict neighborhood tidak dikenal -> 422",
        r_bad.status_code == 422,
        f"-> {r_bad.status_code}",
    )

    # Uji proteksi token admin jika ADMIN_TOKEN aktif di lingkungan lokal
    if os.getenv("ADMIN_TOKEN"):
        r_unauth = requests.post(f"{url}/admin/reload", timeout=10)
        check(
            "POST /admin/reload tanpa token -> 401",
            r_unauth.status_code == 401,
            f"-> {r_unauth.status_code}",
        )

    m = requests.get(f"{url}/metrics", timeout=10)
    check(
        "GET /metrics berisi predictions_total & input_gr_liv_area_sqft",
        "predictions_total" in m.text and "input_gr_liv_area_sqft" in m.text,
    )

    print("SMOKE TEST LULUS" if not failures else f"SMOKE TEST GAGAL: {failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
