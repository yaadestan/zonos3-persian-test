"""``python -m hamava``: start the studio and open it in the browser."""

from __future__ import annotations

import argparse
import threading
import webbrowser

import uvicorn

from .app import app


def main() -> None:
    parser = argparse.ArgumentParser(prog="hamava", description=__doc__)
    parser.add_argument("--host", default="127.0.0.1", help="0.0.0.0 opens the studio, and its tokens' quota, to your network")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    if args.host not in ("127.0.0.1", "localhost", "::1"):
        app.state.hosts = None
    url = f"http://localhost:{args.port}"
    print(f"HamAva: {url}")
    if not args.no_browser:
        threading.Timer(1.5, webbrowser.open, (url,)).start()
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
