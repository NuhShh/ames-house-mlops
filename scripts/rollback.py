"""scripts/rollback.py — kembalikan @champion ke @previous dalam hitungan detik tanpa rebuild Docker.

Contoh:
    python scripts/rollback.py
    python scripts/rollback.py --to 1 --reason "latihan rollback insiden"
"""
from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config  # noqa: E402
from src.registry import alias_version, get_client, print_registry, reload_api  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--to", help="versi tujuan rollback (default: @previous)")
    ap.add_argument("--reason", default="rollback manual")
    ap.add_argument("--api-url", default=os.getenv("API_URL", "http://localhost:8000"))
    ap.add_argument("--admin-token", default=os.getenv("ADMIN_TOKEN", ""))
    args = ap.parse_args()

    cfg = load_config()
    client = get_client(cfg)
    name = cfg.model_name
    current = alias_version(client, name, "champion")
    target = args.to or alias_version(client, name, "previous")

    if target is None:
        print("[GAGAL] Belum ada alias @previous. Tentukan versi manual: python scripts/rollback.py --to 1")
        return 1
    if target == current:
        print(f"v{target} sudah menjadi @champion. Tidak ada perubahan.")
        return 0

    client.set_registered_model_alias(name, "champion", target)
    if current:
        client.set_registered_model_alias(name, "previous", current)
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        client.set_model_version_tag(name, current, "rolled_back_at", now)
        client.set_model_version_tag(name, current, "rollback_reason", args.reason)

    print(f"[OK] ROLLBACK @champion: v{current} -> v{target}")
    print_registry(client, name)
    return 0 if reload_api(args.api_url, target, admin_token=args.admin_token) else 1


if __name__ == "__main__":
    sys.exit(main())
