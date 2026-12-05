"""Gradium STT/TTS websocket protocol (the subset gradbot uses).

All protocol knowledge lives here; Speech Backends are reached only through
`gradium_local.backends.base`. Every message is a JSON text frame.
HTTP: `.../health`, and `.../voices/[uid]` (the voice catalog the Python
`gradium` client's `voice_get` reads; served from the Voice Mapping table).
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import json
import logging
import re
import uuid

import numpy as np
from starlette.responses import JSONResponse
from starlette.websockets import WebSocket
from starlette.websockets import WebSocketDisconnect

from .backends import Backends
from .backends.base import SttStep
from .voices import catalog
from .voices import voice_entry

log = logging.getLogger("gradium_local")

ERR_BAD_REQUEST = 400
ERR_INTERNAL = 500


class ProtocolError(Exception):
    pass


async def _infer(backends: Backends, fn, *args, locked: bool = True):
    """Run blocking backend code in a worker thread, under the shared lock
    unless `locked` is False."""
    if not locked:
        return await asyncio.to_thread(fn, *args)
    return await asyncio.to_thread(backends.run_locked, fn, *args)


async def _send(ws: WebSocket, msg: dict) -> None:
    await ws.send_text(json.dumps(msg))


async def _send_error(ws: WebSocket, message: str, code: int = ERR_BAD_REQUEST):
    await _send(ws, {"type": "error", "code": code, "message": message})


async def _receive(ws: WebSocket) -> dict | None:
    """Next client message as a dict; None when the client went away.

    Raises ProtocolError for anything that is not a JSON object text frame
    with a string `type`.
    """
    message = await ws.receive()
    if message["type"] == "websocket.disconnect":
        return None
    text = message.get("text")
    if text is None:
        raise ProtocolError("binary frames are not supported; send JSON text")
    try:
        msg = json.loads(text)
    except json.JSONDecodeError as e:
        raise ProtocolError(f"invalid JSON: {e}") from None
    if not isinstance(msg, dict) or not isinstance(msg.get("type"), str):
        raise ProtocolError("message must be a JSON object with a 'type'")
    return msg


def _json_config(setup: dict) -> dict:
    raw = setup.get("json_config")
    if not raw:
        return {}
    try:
        cfg = json.loads(raw) if isinstance(raw, str) else raw
    except json.JSONDecodeError as e:
        raise ProtocolError(f"invalid json_config: {e}") from None
    return cfg if isinstance(cfg, dict) else {}


async def _receive_setup(ws: WebSocket) -> dict | None:
    msg = await _receive(ws)
    if msg is not None and msg["type"] != "setup":
        raise ProtocolError(f"expected 'setup' first, got {msg['type']!r}")
    return msg


def _decode_pcm16(msg: dict) -> np.ndarray:
    audio = msg.get("audio")
    if not isinstance(audio, str):
        raise ProtocolError("'audio' must be a base64 string")
    try:
        data = base64.b64decode(audio, validate=True)
    except (binascii.Error, ValueError) as e:
        raise ProtocolError(f"invalid base64 audio: {e}") from None
    if len(data) % 2:
        data = data[:-1]
    return np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0


# --------------------------------------------------------------------------
# STT
# --------------------------------------------------------------------------

MIN_VAD_ENTRIES = 3
END_OF_TURN_PROB = 0.8  # gradbot's end-of-turn threshold on vad[2]

# Kyutai STT stops transcribing after 30 min of one stream (LmGen bound).
# The server ends a stream itself after this much audio, at the first step
# where the user is silent, or unconditionally after the grace period.
# gradbot reconnects on end_of_stream for streams that lived >= 20 s.
DEFAULT_STT_MAX_STREAM_S = 27 * 60.0
DEFAULT_STT_MAX_STREAM_GRACE_S = 2 * 60.0


def _vad_json(step: SttStep) -> list[dict]:
    vad = [
        {"horizon_s": v.horizon_s, "inactivity_prob": v.inactivity_prob}
        for v in step.vad
    ] or [{"horizon_s": 0.5, "inactivity_prob": 0.0}]
    while len(vad) < MIN_VAD_ENTRIES:
        vad.append(dict(vad[-1]))
    return vad


async def handle_stt(
    ws: WebSocket,
    backends: Backends,
    max_stream_s: float = DEFAULT_STT_MAX_STREAM_S,
    max_stream_grace_s: float = DEFAULT_STT_MAX_STREAM_GRACE_S,
) -> None:
    await ws.accept()
    stt = backends.stt
    stream = None
    try:
        setup = await _receive_setup(ws)
        if setup is None:
            return
        language = _json_config(setup).get("language") or "en"
        stream = await _infer(backends, stt.new_stream, language)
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
        frame_s = stt.frame_size / stt.sample_rate
        pending = np.zeros(0, dtype=np.float32)
        step_idx = 0

        async def run_step(frame: np.ndarray) -> bool:
            """Run one frame; True when the stream has lived long enough
            and should end now."""
            nonlocal step_idx
            step: SttStep = await _infer(backends, stream.step, frame)
            for word in step.words:
                await _send(
                    ws,
                    {
                        "type": "text",
                        "text": word.text,
                        "start_s": word.start_s,
                        "stream_id": 0,
                    },
                )
            step_idx += 1
            vad = _vad_json(step)
            total_s = step_idx * frame_s
            await _send(
                ws,
                {
                    "type": "step",
                    "step_idx": step_idx - 1,
                    "step_duration_s": frame_s,
                    "total_duration_s": total_s,
                    "vad": vad,
                },
            )
            eps = frame_s / 2
            if total_s + eps < max_stream_s:
                return False
            silent = vad[2]["inactivity_prob"] > END_OF_TURN_PROB
            return silent or total_s + eps >= max_stream_s + max_stream_grace_s

        async def end_stream() -> None:
            await _send(ws, {"type": "end_of_stream"})
            await ws.close()

        while True:
            try:
                msg = await _receive(ws)
            except ProtocolError as e:
                await _send_error(ws, str(e))
                continue
            if msg is None:
                return
            kind = msg["type"]
            if kind == "audio":
                try:
                    pcm = _decode_pcm16(msg)
                except ProtocolError as e:
                    await _send_error(ws, str(e))
                    continue
                pending = np.concatenate([pending, pcm])
                while len(pending) >= stt.frame_size:
                    frame, pending = (
                        pending[: stt.frame_size],
                        pending[stt.frame_size :],
                    )
                    if await run_step(frame):
                        log.info("STT stream reached its length limit; ending it")
                        await end_stream()
                        return
            elif kind == "flush":
                await _send(ws, {"type": "flushed", "flush_id": msg.get("flush_id", 0)})
            elif kind == "end_of_stream":
                if len(pending):
                    frame = np.zeros(stt.frame_size, dtype=np.float32)
                    frame[: len(pending)] = pending
                    await run_step(frame)
                await end_stream()
                return
            else:
                await _send_error(ws, f"unexpected message type {kind!r}")
    except ProtocolError as e:
        await _send_error(ws, str(e))
        await ws.close()
    except WebSocketDisconnect:
        pass
    finally:
        if stream is not None:
            stream.close()


# --------------------------------------------------------------------------
# TTS
# --------------------------------------------------------------------------

TTS_RATE = 48_000
TTS_FRAME = 3840  # 80 ms at 48 kHz per audio message


def _resample(pcm: np.ndarray, rate: int, target: int = TTS_RATE) -> np.ndarray:
    pcm = np.asarray(pcm, dtype=np.float32).reshape(-1)
    if rate == target or len(pcm) == 0:
        return pcm
    n_out = int(round(len(pcm) * target / rate))
    x_out = np.arange(n_out) * (rate / target)
    return np.interp(x_out, np.arange(len(pcm)), pcm).astype(np.float32)


def _to_pcm16(pcm: np.ndarray) -> bytes:
    return (np.clip(pcm, -1.0, 1.0) * 32767).astype("<i2").tobytes()


_DONE = object()


async def handle_tts(ws: WebSocket, backends: Backends) -> None:
    await ws.accept()
    tts = backends.tts
    locked = tts.uses_inference_lock
    stream = None
    pending: asyncio.Future | None = None  # in-flight client receive
    samples_sent = 0  # at 48 kHz; all times derive from this

    async def emit(make_chunks, *args) -> None:
        """Run a backend call and send its chunks. A backend failure is
        reported as an error message; the stream (and its end_of_stream)
        carries on, so gradbot's turn always completes."""
        try:
            await _emit(await _infer(backends, make_chunks, *args, locked=locked))
        except WebSocketDisconnect:
            raise
        except Exception as e:
            log.exception("TTS backend failed")
            await _send_error(ws, f"TTS synthesis failed: {e}", ERR_INTERNAL)

    async def _emit(chunks) -> None:
        nonlocal samples_sent
        while True:
            chunk = await _infer(backends, next, chunks, _DONE, locked=locked)
            if chunk is _DONE:
                return
            pcm = _resample(chunk.pcm, chunk.sample_rate)
            if not len(pcm):
                continue
            t0 = samples_sent / TTS_RATE
            dur = len(pcm) / TTS_RATE
            for w in chunk.words:
                text = _spoken(w.text)
                if not text:
                    continue
                start = t0 + min(max(w.start_s, 0.0), dur)
                stop = t0 + min(max(w.stop_s, w.start_s, 0.0), dur)
                await _send(
                    ws,
                    {
                        "type": "text",
                        "text": text,
                        "start_s": start,
                        "stop_s": stop,
                        "stream_id": 0,
                    },
                )
            for i in range(0, len(pcm), TTS_FRAME):
                piece = pcm[i : i + TTS_FRAME]
                start = samples_sent / TTS_RATE
                samples_sent += len(piece)
                await _send(
                    ws,
                    {
                        "type": "audio",
                        "audio": base64.b64encode(_to_pcm16(piece)).decode(),
                        "start_s": start,
                        "stop_s": samples_sent / TTS_RATE,
                        "stream_id": 0,
                    },
                )

    try:
        setup = await _receive_setup(ws)
        if setup is None:
            return
        _json_config(setup)  # validated; padding_bonus/rewrite_rules ignored
        voice_id = setup.get("voice_id")
        if not isinstance(voice_id, str):
            voice_id = None
        stream = await _infer(backends, tts.new_stream, voice_id)
        await _send(
            ws,
            {
                "type": "ready",
                "model_name": setup.get("model_name") or "default",
                "sample_rate": TTS_RATE,
                "frame_size": TTS_FRAME,
                "audio_stream_names": ["audio"],
                "text_stream_names": ["text"],
                "request_id": str(uuid.uuid4()),
            },
        )
        idle_s = stream.idle_flush_s
        idle_armed = False  # text arrived since the last idle flush
        while True:
            if pending is None:
                # Kept across idle timeouts so no message is ever lost.
                pending = asyncio.ensure_future(_receive(ws))
            if idle_s and idle_armed:
                done, _ = await asyncio.wait({pending}, timeout=idle_s)
                if not done:
                    idle_armed = False
                    await emit(stream.flush_idle)
                    continue
            try:
                msg = await pending
            except ProtocolError as e:
                await _send_error(ws, str(e))
                continue
            finally:
                pending = None
            if msg is None:
                return
            kind = msg["type"]
            if kind == "text":
                text = msg.get("text")
                if not isinstance(text, str):
                    await _send_error(ws, "'text' must be a string")
                    continue
                idle_armed = True
                await emit(stream.push_text, text)
            elif kind == "end_of_stream":
                await emit(stream.finish)
                await _send(ws, {"type": "end_of_stream"})
                await ws.close()
                return
            else:
                await _send_error(ws, f"unexpected message type {kind!r}")
    except ProtocolError as e:
        await _send_error(ws, str(e))
        await ws.close()
    except WebSocketDisconnect:
        pass
    finally:
        if pending is not None:
            pending.cancel()
        if stream is not None:
            stream.close()


# --------------------------------------------------------------------------
# App
# --------------------------------------------------------------------------


_VOICES_PATH = re.compile(r"/voices(?:/([^/]+))?$")


def _voices(uid: str | None, tts: str) -> tuple[int, object]:
    """Voice catalog (Voice Mapping table): list, or one voice by uid."""
    if uid is None:
        return 200, catalog(tts)
    found = voice_entry(uid, tts)
    if found is None:
        return 404, {"detail": f"voice {uid} not found"}
    return 200, found


_TRAILING_DASHES = re.compile(r"[\u2014\u2013-]+$")


def _spoken(word: str) -> str:
    """A word as reported back in TTS `text`: trailing dashes dropped (a bare
    dash disappears). gradbot keeps these words as the assistant's spoken
    reply, and its system prompt reads a reply ending in "\u2014" as "you were
    interrupted"; local LLMs sometimes end replies with " \u2014" themselves,
    which then derails the next turn ("noise on my end")."""
    return _TRAILING_DASHES.sub("", word)


def _normalize(path: str) -> str:
    return re.sub(r"/+", "/", path).rstrip("/")


def create_app(
    backends: Backends,
    stt_max_stream_s: float = DEFAULT_STT_MAX_STREAM_S,
    stt_max_stream_grace_s: float = DEFAULT_STT_MAX_STREAM_GRACE_S,
):
    """Plain ASGI app routing on the path suffix, so any base path (and a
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
                await handle_stt(ws, backends, stt_max_stream_s, stt_max_stream_grace_s)
            elif path.endswith("/speech/tts"):
                await handle_tts(ws, backends)
            else:
                await ws.close(code=4404)
        elif scope["type"] == "http":
            if path.endswith("/health"):
                status, body = (
                    200,
                    {
                        "status": "ok",
                        "stt": backends.stt.name,
                        "tts": backends.tts.name,
                    },
                )
            elif (m := _VOICES_PATH.search(path)) is not None:
                status, body = _voices(m.group(1), backends.tts.name)
            else:
                status, body = 404, {"error": "not found"}
            await JSONResponse(body, status_code=status)(scope, receive, send)

    return app
