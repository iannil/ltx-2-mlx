"""CLI entrypoint for `ltx-2-mlx-ui`."""

from __future__ import annotations

import argparse
import threading
import time
import webbrowser
from pathlib import Path

import uvicorn

from ltx_web_mlx.server import create_app


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="ltx-2-mlx-ui",
        description="Launch the local LTX-2 MLX Web Studio.",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=7860, help="Bind port (default: 7860)")
    parser.add_argument("--data-dir", type=Path, default=None, help="Directory for outputs, uploads, and job history")
    parser.add_argument("--open", action="store_true", help="Open browser automatically after startup")
    args = parser.parse_args(argv)

    app = create_app(data_dir=args.data_dir)
    url = f"http://{args.host}:{args.port}"

    if args.open:

        def _open_browser() -> None:
            time.sleep(0.8)
            webbrowser.open(url)

        threading.Thread(target=_open_browser, daemon=True).start()

    print(f"LTX-2 MLX Web Studio running at {url}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
