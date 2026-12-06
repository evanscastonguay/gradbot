"""simple_chat exactly as the browser drives it, against the running stack.

Connects to the demo page's own websocket (`/simple_chat/ws/chat`), sends the
page's `start` message and streams Ogg/Opus "microphone" audio in real time:
silence while the greeting plays, the question in the WAV, then silence.
Prints what the page would show and PASS/FAIL (exit 1 on FAIL): the greeting
and the reply were spoken, and `--expect` was heard. Works in Local Mode and
Cerence Mode. Needs `ffmpeg` (Opus encoding) and the demos' interpreter:

    demos/.venv/bin/python local/localmode/src/localmode/browser_probe.py
    demos/.venv/bin/python local/localmode/src/localmode/browser_probe.py \\
        my_question.wav --expect weather --url ws://127.0.0.1:8000/simple_chat/ws/chat
"""

from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import websockets

FIXTURE = (
    Path(__file__).resolve().parents[3]
    / "gradium_local/tests/fixtures/weather_question.wav"
)
URL = "ws://127.0.0.1:8000/simple_chat/ws/chat"
GREETING_S = 9  # silence before speaking: the greeting plays meanwhile
TAIL_S = 6


def encode(wav: Path, out: Path) -> None:
    """silence + wav + silence as 24 kHz mono Ogg/Opus, 20 ms pages (like
    the page's Opus encoder)."""
    silence = ["-f", "lavfi", "-i", "anullsrc=r=24000:cl=mono"]
    cmd = [
        "ffmpeg", "-loglevel", "error", "-y",
        "-t", str(GREETING_S), *silence, "-i", str(wav),
        "-t", str(TAIL_S), *silence,
        "-filter_complex", "[0][1][2]concat=n=3:v=0:a=1",
        "-ar", "24000", "-ac", "1", "-c:a", "libopus", "-application", "voip",
        "-frame_duration", "20", "-page_duration", "20000", str(out),
    ]  # fmt: skip
    subprocess.run(cmd, check=True)


def ogg_pages(data: bytes):
    """Split an Ogg stream into (page, granule position) pairs."""
    pos = 0
    while pos < len(data):
        if data[pos : pos + 4] != b"OggS":
            raise ValueError("not an Ogg page")
        granule = int.from_bytes(data[pos + 6 : pos + 14], "little", signed=True)
        nseg = data[pos + 26]
        size = 27 + nseg + sum(data[pos + 27 : pos + 27 + nseg])
        yield data[pos : pos + size], granule
        pos += size


async def session(url: str, ogg: bytes, voice_id: str) -> dict:
    pages = list(ogg_pages(ogg))
    t0 = time.monotonic()
    out = {"heard": [], "said": [], "events": [], "audio_bytes": 0, "log": []}

    def note(s: str) -> None:
        out["log"].append(f"{time.monotonic() - t0:6.2f}  {s}")

    async with websockets.connect(url, max_size=None) as ws:
        start = {"type": "start", "voice_id": voice_id, "language": "en"}
        await ws.send(json.dumps(start))

        async def send() -> None:
            for page, granule in pages:
                due = t0 + max(granule, 0) / 48_000  # Opus granules: 48 kHz
                await asyncio.sleep(max(0.0, due - time.monotonic()))
                await ws.send(page)

        sender = asyncio.create_task(send())
        spoken = 0
        try:
            while spoken < 2:  # greeting, then the reply
                msg = await asyncio.wait_for(ws.recv(), 40)
                if isinstance(msg, bytes):
                    out["audio_bytes"] += len(msg)
                    continue
                m = json.loads(msg)
                kind = m.get("type")
                if kind == "user_text":
                    out["heard"].append(m.get("text", ""))
                    note(f"heard {m.get('text')!r}")
                elif kind == "agent_text":
                    out["said"].append(m.get("text", ""))
                elif kind == "event":
                    out["events"].append(m["event"])
                    note(f"event {m['event']}")
                    spoken += m["event"] == "end_tts_audio"
                elif kind == "error":
                    note(f"ERROR {m}")
        except asyncio.TimeoutError:
            note("TIMEOUT: nothing from the server for 40 s")
        finally:
            sender.cancel()
            try:
                await ws.send(json.dumps({"type": "stop"}))
            except websockets.ConnectionClosed:
                pass
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("wav", nargs="?", default=str(FIXTURE))
    p.add_argument("--expect", default="weather", help="a word that must be heard")
    p.add_argument("--url", default=URL)
    p.add_argument("--voice-id", default="cLONiZ4hQ8VpQ4Sz")
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        ogg = Path(tmp) / "user.ogg"
        encode(Path(args.wav), ogg)
        result = asyncio.run(session(args.url, ogg.read_bytes(), args.voice_id))
    print("\n".join(result["log"]))
    heard = " ".join(result["heard"])
    print(f"HEARD: {heard}")
    print(f"BOT SAID: {' '.join(result['said'])}")
    ok = (
        result["events"].count("end_tts_audio") >= 2
        and result["audio_bytes"] > 0
        and args.expect.lower() in heard.lower()
    )
    print("RESULT:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
