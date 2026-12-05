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
import signal
import sys
import time
import traceback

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
    p.add_argument(
        "--download",
        action="store_true",
        help="load the selected backends once, fetching missing weights from "
        "the Hugging Face hub (setup), then exit; no port opened",
    )
    p.add_argument("--log-level", default="info")
    return p.parse_args(argv)


def _exit_now(code: int) -> None:
    """Flush and leave without running C++ static destructors.

    With Kyutai STT (sentencepiece) and Kokoro (spaCy) in one process,
    sentencepiece's absl flag destructors write into a read-only page at
    interpreter exit and the process dies with SIGBUS (exit 138, macOS crash
    report). Reproduced with `import sentencepiece, spacy; spacy.blank("en")`
    on sentencepiece 0.2.0 and 0.2.1. Nothing needs those destructors.
    """
    logging.shutdown()
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.flush()
        except Exception:
            pass
    os._exit(code)


def main(argv: list[str] | None = None) -> None:
    try:
        code = _main(argv)
    except SystemExit as e:
        if isinstance(e.code, str):
            print(e.code, file=sys.stderr)
            code = 1
        else:
            code = e.code or 0
    except KeyboardInterrupt:
        code = 130
    except BaseException:
        traceback.print_exc()
        code = 1
    _exit_now(code)


def _main(argv: list[str] | None) -> int:
    args = parse_args(argv)
    if args.check:
        missing = missing_offline({"stt": args.stt, "tts": args.tts})
        for item in missing:
            print(f"missing: {item}")
        if missing:
            return 1
        print("ok: all speech models are cached")
        return 0
    logging.basicConfig(
        level=args.log_level.upper(),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    if args.download:
        os.environ["GRADIUM_LOCAL_STT_ALLOW_DOWNLOAD"] = "1"
        os.environ["GRADIUM_LOCAL_KYUTAI_TTS_ALLOW_DOWNLOAD"] = "1"
    t0 = time.monotonic()
    try:
        backends = load_backends({"stt": args.stt, "tts": args.tts})
    except BackendLoadError as e:
        print(f"gradium-local: {e}", file=sys.stderr)
        return 1
    log.info("loaded stt=%s tts=%s", backends.stt.name, backends.tts.name)
    if args.download:
        print("ok: speech models downloaded and cached", flush=True)
        return 0
    try:
        backends.warmup()
    except BackendLoadError as e:  # e.g. Cerence Mode off the Cerence VPN
        print(f"gradium-local: {e}", file=sys.stderr)
        return 1
    log.info("warm-up done in %.1fs", time.monotonic() - t0)
    # uvicorn shuts down gracefully on SIGINT/SIGTERM, restores the previous
    # handlers and re-raises the signal: make that a clean exit.
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: _exit_now(0))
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
