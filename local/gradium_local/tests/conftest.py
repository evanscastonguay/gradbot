"""Shared fixtures: a real Fake Gradium Server on an ephemeral port.

Tests talk to it only through its public surface (websocket + HTTP), the
same way gradbot's Rust Gradium client does.
"""

import base64
import json
import os
import socket
import sys
import threading
import time

import numpy as np
import pytest
import uvicorn
import websockets

from gradium_local.backends import load_backends
from gradium_local.server import create_app

STT_RATE = 24_000
TTS_RATE = 48_000
STT_FRAME = 1920  # 80 ms at 24 kHz, what gradbot sends


def pytest_sessionfinish(session, exitstatus):
    session.config._gradium_exitstatus = int(exitstatus)


@pytest.hookimpl(trylast=True)
def pytest_unconfigure(config):
    """Slow tests may load Kyutai STT (sentencepiece) and Kokoro (spaCy) in
    this process; their C++ static destructors crash the interpreter at exit
    (SIGBUS, see gradium_local.__main__._exit_now). Skip them."""
    if "sentencepiece" in sys.modules and "spacy" in sys.modules:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(getattr(config, "_gradium_exitstatus", 0))


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class RunningServer:
    def __init__(self, app, host: str = "127.0.0.1"):
        self.port = free_port()
        self.host = host
        config = uvicorn.Config(
            app, host=host, port=self.port, log_level="warning", ws_ping_interval=None
        )
        self._server = uvicorn.Server(config)
        self._thread = threading.Thread(target=self._server.run, daemon=True)

    def __enter__(self):
        self._thread.start()
        deadline = time.monotonic() + 10
        while not self._server.started:
            if time.monotonic() > deadline:
                raise RuntimeError("server did not start")
            time.sleep(0.01)
        return self

    def __exit__(self, *exc):
        self._server.should_exit = True
        self._thread.join(timeout=5)

    @property
    def base_url(self) -> str:
        """What gradbot gets as GRADIUM_BASE_URL."""
        return f"http://{self.host}:{self.port}/api"

    def ws(self, endpoint: str, path_prefix: str = "/api/") -> str:
        return f"ws://{self.host}:{self.port}{path_prefix}{endpoint}"


@pytest.fixture(scope="session")
def server():
    backends = load_backends({"stt": "stub", "tts": "stub"})
    with RunningServer(create_app(backends)) as srv:
        yield srv


async def recv_json(ws, timeout: float = 5.0) -> dict:
    import asyncio

    raw = await asyncio.wait_for(ws.recv(), timeout)
    assert isinstance(raw, str), "server must send JSON text frames only"
    return json.loads(raw)


async def recv_until(ws, msg_type: str, timeout: float = 10.0) -> list[dict]:
    """Collect messages up to and including the first of `msg_type`."""
    out = []
    while True:
        msg = await recv_json(ws, timeout)
        out.append(msg)
        if msg["type"] == msg_type:
            return out


def stt_setup(language: str = "en") -> str:
    return json.dumps(
        {
            "type": "setup",
            "model_name": "default",
            "input_format": "pcm",
            "json_config": json.dumps({"language": language}),
        }
    )


def tts_setup(voice_id: str | None = "cLONiZ4hQ8VpQ4Sz") -> str:
    return json.dumps(
        {
            "type": "setup",
            "model_name": "default",
            "voice": None,
            "voice_id": voice_id,
            "output_format": "pcm",
            "json_config": json.dumps({"padding_bonus": 0.0, "rewrite_rules": "en"}),
        }
    )


def audio_msg(pcm: np.ndarray) -> str:
    data = pcm.astype("<i2").tobytes()
    return json.dumps({"type": "audio", "audio": base64.b64encode(data).decode()})


def speech_like(seconds: float, rate: int = STT_RATE) -> np.ndarray:
    """Deterministic non-silent audio standing in for an utterance."""
    t = np.arange(int(seconds * rate)) / rate
    return (0.3 * 32767 * np.sin(2 * np.pi * 220 * t)).astype(np.int16)


def silence(seconds: float, rate: int = STT_RATE) -> np.ndarray:
    return np.zeros(int(seconds * rate), dtype=np.int16)


def frames(pcm: np.ndarray, size: int = STT_FRAME):
    for i in range(0, len(pcm), size):
        yield pcm[i : i + size]


def connect(url: str, **kw):
    return websockets.connect(
        url, additional_headers={"x-api-key": "anything"}, ping_interval=None, **kw
    )
