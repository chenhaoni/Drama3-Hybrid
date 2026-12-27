"""CLI launcher for Drama 3 Local Studio Web UI."""
import argparse
from pathlib import Path
import threading
import time
import webbrowser

import uvicorn

from .manager import StudioManager
from .paths import DEFAULT_CACHE_DIR
from .server import create_app


def _open_browser_later(url: str, delay_s: float = 1.0):
    time.sleep(delay_s)
    webbrowser.open(url)


def main():
    parser = argparse.ArgumentParser(description="Drama 3 Hybrid Engine — Local Studio Web UI")
    parser.add_argument("--host", default="127.0.0.1", choices=["127.0.0.1"], help="Local loopback only")
    parser.add_argument("--port", type=int, default=7860, help="Port number (default: 7860)")
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE_DIR, help="Engine cache dir under runs/")
    parser.add_argument("--open", action="store_true", help="Open browser automatically after startup")
    args = parser.parse_args()

    url = f"http://{args.host}:{args.port}"
    print(f"Drama 3 Hybrid Local Studio -> {url}")
    print(f"Cache directory: {args.cache.resolve()}")
    print("Built with Fish Audio | Press Ctrl+C to stop cleanly.")

    manager = StudioManager(cache_dir=args.cache)
    app = create_app(manager=manager)

    if args.open:
        threading.Thread(target=_open_browser_later, args=(url,), daemon=True).start()

    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
