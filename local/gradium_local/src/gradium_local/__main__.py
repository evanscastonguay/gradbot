"""Run the Fake Gradium Server.

    uv run gradium-local [--host 127.0.0.1] [--port 8765] [--stt kyutai] [--tts kokoro]
    uv run gradium-local --check     # are the models cached? (exit 1 if not)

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

from .backends import DEFAULT_STT
from .backends import DEFAULT_TTS
from .backends import STT_BACKENDS
from .backends import TTS_BACKENDS
from .backends import load_backends
from .backends import missing_offline
from .backends.base import BackendLoadError
from .server import DEFAULT_STT_MAX_STREAM_GRACE_S
from .server import DEFAULT_STT_MAX_STREAM_S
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
        help=f"STT backend (default: $GRADIUM_LOCAL_STT or {DEFAULT_STT})",
    )
    p.add_argument(
        "--tts",
        choices=sorted(TTS_BACKENDS),
        default=None,
        help=f"TTS backend (default: $GRADIUM_LOCAL_TTS or {DEFAULT_TTS})",
    )
    p.add_argument(
        "--stt-max-stream-s",
        type=float,
        default=float(
            os.environ.get("GRADIUM_LOCAL_STT_MAX_STREAM_S", DEFAULT_STT_MAX_STREAM_S)
        ),
        help="end an STT stream after this much audio, once the user is silent "
        "(gradbot reconnects); $GRADIUM_LOCAL_STT_MAX_STREAM_S",
    )
    p.add_argument(
        "--stt-max-stream-grace-s",
        type=float,
        default=float(
            os.environ.get(
                "GRADIUM_LOCAL_STT_MAX_STREAM_GRACE_S", DEFAULT_STT_MAX_STREAM_GRACE_S
            )
        ),
        help="end it unconditionally this long after the limit; "
        "$GRADIUM_LOCAL_STT_MAX_STREAM_GRACE_S",
    )
    p.add_argument(
        "--check",
        action="store_true",
        help="only report whether the selected backends' models are cached "
        "locally (no model is loaded, no port opened); exit 1 if not",
    )
    p.add_argument("--log-level", default="info")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.check:
        missing = missing_offline({"stt": args.stt, "tts": args.tts})
        for item in missing:
            print(f"missing: {item}")
        if missing:
            sys.exit(1)
        print("ok: all speech models are cached")
        return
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
        create_app(
            backends,
            stt_max_stream_s=args.stt_max_stream_s,
            stt_max_stream_grace_s=args.stt_max_stream_grace_s,
        ),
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
