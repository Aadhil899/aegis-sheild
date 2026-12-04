"""python -m aegis.server [--host 127.0.0.1] [--port 8765]"""
import argparse

import uvicorn


def main() -> None:
    ap = argparse.ArgumentParser(description="AegisShield local server")
    ap.add_argument("--host", default="127.0.0.1", help="bind address (keep 127.0.0.1 unless you know why)")
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    from .. import config
    config.ensure_dirs()
    print(f"AegisShield on http://{a.host}:{a.port}   (data in {config.HOME})")
    uvicorn.run("aegis.server.app:app", host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
