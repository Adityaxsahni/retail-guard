"""Run the API (and the built dashboard) with uvicorn.

    python -m server.serve                    # 127.0.0.1:8000
    python -m server.serve --host 0.0.0.0     # shop Wi-Fi: change the demo PINs and secrets first!
"""
import argparse
import logging
import webbrowser

import uvicorn


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--open", action="store_true", help="open the dashboard in a browser")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    from .main import create_app
    app = create_app()
    if a.open:
        webbrowser.open(f"http://{'127.0.0.1' if a.host == '0.0.0.0' else a.host}:{a.port}/")
    uvicorn.run(app, host=a.host, port=a.port, log_level="info")


if __name__ == "__main__":
    main()
