"""Smoke-check a RUNNING API server (use in a second terminal).

Uses only the standard library (urllib) so it needs no extra packages.

    python scripts/check_api.py                  # checks http://127.0.0.1:8000
    python scripts/check_api.py --port 9000       # match your `serve.py --port`
    python scripts/check_api.py --state Texas
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.request


def _get(base: str, path: str):
    with urllib.request.urlopen(base + path, timeout=10) as r:
        return r.status, json.loads(r.read().decode())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--state", default="California")
    args = ap.parse_args()
    base = f"http://{args.host}:{args.port}"

    checks = [
        ("/health", None),
        ("/states", None),
        (f"/forecast/{args.state}?horizon=3", None),
        (f"/models/best/{args.state}", None),
        ("/metadata", None),
    ]
    print(f"Checking API at {base}\n" + "-" * 50)
    ok = True
    try:
        for path, _ in checks:
            status, body = _get(base, path)
            flag = "OK " if status == 200 else "ERR"
            if status != 200:
                ok = False
            preview = json.dumps(body)
            if len(preview) > 110:
                preview = preview[:107] + "..."
            print(f"[{flag}] {status} {path}\n      {preview}")
    except urllib.error.URLError as exc:
        print(f"\nCould not reach {base} — is the server running? ({exc})")
        sys.exit(1)

    print("-" * 50)
    print("ALL GOOD - every endpoint returned 200" if ok else "SOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
