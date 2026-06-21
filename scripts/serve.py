r"""Start the REST API without needing the `uvicorn` console script on PATH.

On some Windows setups pip can't write the `uvicorn.exe` launcher into the
`Scripts\` folder (a permissions/AV quirk), so the bare `uvicorn ...` command
isn't found even though the library is installed. This launcher sidesteps
that: it puts `src` on the path and calls uvicorn programmatically.

    python scripts/serve.py                 # http://127.0.0.1:8000/docs
    python scripts/serve.py --reload        # auto-reload for development
    python scripts/serve.py --port 9000 --host 0.0.0.0
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
# Make `src` importable in the reloader's child process too.
os.environ["PYTHONPATH"] = str(SRC) + os.pathsep + os.environ.get("PYTHONPATH", "")


def main() -> None:
    import uvicorn

    from forecasting.config import get_config

    cfg = get_config()
    ap = argparse.ArgumentParser(description="Serve the forecasting API.")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=int(cfg.api.port))
    ap.add_argument("--reload", action="store_true", help="Auto-reload on code change.")
    args = ap.parse_args()

    print(f"Starting API on http://{args.host}:{args.port}  (docs at /docs)")
    uvicorn.run(
        "forecasting.api.main:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
    )


if __name__ == "__main__":
    main()
