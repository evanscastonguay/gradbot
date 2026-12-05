"""Gradium STT/TTS websocket protocol (the subset gradbot uses).

All protocol knowledge lives here; Speech Backends are reached only through
`gradium_local.backends.base`.
"""

from __future__ import annotations

import asyncio
import json
import re
import uuid

from starlette.websockets import WebSocket

from .backends import Backends

ERR_BAD_REQUEST = 400


async def _infer(backends: Backends, fn, *args):
    return await asyncio.to_thread(backends.run_locked, fn, *args)


async def _send(ws: WebSocket, msg: dict) -> None:
    await ws.send_text(json.dumps(msg))


async def _setup(ws: WebSocket) -> dict:
    msg = json.loads(await ws.receive_text())
    return msg


async def handle_stt(ws: WebSocket, backends: Backends) -> None:
    await ws.accept()
    setup = await _setup(ws)
    stt = backends.stt
    await _send(
        ws,
        {
            "type": "ready",
            "model_name": setup.get("model_name") or "default",
            "sample_rate": stt.sample_rate,
            "frame_size": stt.frame_size,
            "delay_in_frames": stt.delay_in_frames,
            "text_stream_names": ["transcript"],
            "request_id": str(uuid.uuid4()),
        },
    )
    await ws.close()


def _normalize(path: str) -> str:
    return re.sub(r"/+", "/", path).rstrip("/")


def create_app(backends: Backends):
    """Plain ASGI app: routes on the path suffix, so any base path (and a
    doubled slash after it) works."""

    async def app(scope, receive, send):
        if scope["type"] == "lifespan":
            while True:
                message = await receive()
                if message["type"] == "lifespan.startup":
                    await send({"type": "lifespan.startup.complete"})
                elif message["type"] == "lifespan.shutdown":
                    await send({"type": "lifespan.shutdown.complete"})
                    return
        path = _normalize(scope.get("path", ""))
        if scope["type"] == "websocket":
            ws = WebSocket(scope, receive, send)
            if path.endswith("/speech/asr"):
                await handle_stt(ws, backends)
            else:
                await ws.close(code=4404)

    return app
