"""Run the Fake Gradium Server.

    uv run gradium-local [--host 127.0.0.1] [--port 8765] [--stt stub] [--tts stub]

Backends are loaded and warmed up once, before the port opens, so a 200
from /health means the server is ready for a demo.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time

import uvicorn

from .backends import STT_BACKENDS
from .backends import TTS_BACKENDS
from .backends import load_backends
from .backends.base import BackendLoadError
from .server import create_app

log = logging.getLogger("gradium_local")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="gradium-local", description=__doc__)
    p.add_argument("--host", default=os.environ.get("GRADIUM_LOCAL_HOST", "127.0.0.1"))
    p.add_argument(
        "--port", type=int, default=int(os.environ.get("GRADIUM_LOCAL_PORT", "8765"))
    )
    p.add_argument(
        "--stt",
        choices=sorted(STT_BACKENDS),
        default=None,
        help="STT backend (default: $GRADIUM_LOCAL_STT or stub)",
    )
    p.add_argument(
        "--tts",
        choices=sorted(TTS_BACKENDS),
        default=None,
        help="TTS backend (default: $GRADIUM_LOCAL_TTS or stub)",
    )
    p.add_argument("--log-level", default="info")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    logging.basicConfig(
        level=args.log_level.upper(),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    t0 = time.monotonic()
    try:
        backends = load_backends({"stt": args.stt, "tts": args.tts})
    except BackendLoadError as e:
        sys.exit(f"gradium-local: {e}")
    log.info("loaded stt=%s tts=%s", backends.stt.name, backends.tts.name)
    backends.warmup()
    log.info("warm-up done in %.1fs", time.monotonic() - t0)
    uvicorn.run(
        create_app(backends),
        host=args.host,
        port=args.port,
        log_level=args.log_level,
        # gradbot's Gradium client does not answer pings on its split
        # receivers; keepalive pings would make uvicorn drop live streams.
        ws_ping_interval=None,
        ws_ping_timeout=None,
    )


if __name__ == "__main__":
    main()
