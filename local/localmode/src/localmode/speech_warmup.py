"""One STT and one TTS round trip through the Fake Gradium Server.

Run by `run` under the demos' interpreter (it needs `websockets`):

    demos/.venv/bin/python speech_warmup.py ws://127.0.0.1:8765/api

The server already warms its models before reporting healthy; this proves
the websocket path end to end before the URLs are printed. Exits non-zero
with a message on failure.
"""

from __future__ import annotations

import base64
import json
import sys
import time

from websockets.sync.client import connect

FRAME_BYTES = 1920 * 2  # 80 ms of 24 kHz s16le
TIMEOUT_S = 30


def _recv(ws) -> dict:
    return json.loads(ws.recv(timeout=TIMEOUT_S))


def stt(base: str) -> int:
    with connect(f"{base}/speech/asr", additional_headers={"x-api-key": "local"}) as ws:
        ws.send(
            json.dumps(
                {
                    "type": "setup",
                    "model_name": "default",
                    "input_format": "pcm",
                    "json_config": json.dumps({"language": "en"}),
                }
            )
        )
        assert _recv(ws)["type"] == "ready"
        silence = base64.b64encode(bytes(FRAME_BYTES)).decode()
        for _ in range(12):  # ~1 s
            ws.send(json.dumps({"type": "audio", "audio": silence}))
        ws.send(json.dumps({"type": "end_of_stream"}))
        steps = 0
        while (msg := _recv(ws))["type"] != "end_of_stream":
            if msg["type"] == "error":
                raise RuntimeError(f"STT error: {msg}")
            steps += msg["type"] == "step"
        return steps


def tts(base: str) -> int:
    with connect(f"{base}/speech/tts", additional_headers={"x-api-key": "local"}) as ws:
        ws.send(
            json.dumps(
                {
                    "type": "setup",
                    "model_name": "default",
                    "voice": None,
                    "voice_id": None,
                    "output_format": "pcm",
                }
            )
        )
        assert _recv(ws)["type"] == "ready"
        for word in ("Ready", "when", "you", "are."):
            ws.send(json.dumps({"type": "text", "text": word}))
        ws.send(json.dumps({"type": "end_of_stream"}))
        audio = 0
        while (msg := _recv(ws))["type"] != "end_of_stream":
            if msg["type"] == "error":
                raise RuntimeError(f"TTS error: {msg}")
            if msg["type"] == "audio":
                audio += len(base64.b64decode(msg["audio"]))
        return audio


def main() -> None:
    base = sys.argv[1].rstrip("/")
    t0 = time.monotonic()
    try:
        steps = stt(base)
        t1 = time.monotonic()
        audio = tts(base)
    except Exception as e:  # report, don't trace
        sys.exit(f"speech warm-up failed: {type(e).__name__}: {e}")
    t2 = time.monotonic()
    if not steps or not audio:
        sys.exit(f"speech warm-up produced no output (steps={steps}, audio={audio})")
    print(
        f"STT {steps} steps in {t1 - t0:.2f}s, TTS {audio / 96000:.2f}s audio "
        f"in {t2 - t1:.2f}s"
    )


if __name__ == "__main__":
    main()
