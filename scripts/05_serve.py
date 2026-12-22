"""Launch ARTIC live FastAPI server (Windows WDAC-safe asyncio + h11)."""

import argparse
import sys
import threading
import time
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import uvicorn


def main() -> None:
    parser = argparse.ArgumentParser(description="ARTIC WebGL Platform Server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8769)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    url = f"http://{args.host}:{args.port}/"
    if not args.no_browser:
        def _open():
            time.sleep(1.2)
            webbrowser.open(url)
        threading.Thread(target=_open, daemon=True).start()

    print(f"ARTIC running at {url}")
    uvicorn.run(
        "artic_pt.server:app",
        host=args.host,
        port=args.port,
        loop="asyncio",
        http="h11",
        log_level="info",
    )


if __name__ == "__main__":
    main()
