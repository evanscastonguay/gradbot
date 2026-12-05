"""Scripted simple_chat session through the running Local Mode stack.

Run under the demos' interpreter while `local/bin/run` is up:

    demos/.venv/bin/python local/localmode/src/localmode/session_probe.py \
        /abs/path/weather_question.wav [speech_end_s]
    demos/.venv/bin/python .../session_probe.py --greeting-only   # warm-up

Uses simple_chat's own session config (prompt, voice, assistant speaks
first) and the Local Mode env (GRADIUM_BASE_URL, LLM_*), waits for the
greeting to finish, speaks the WAV (24 kHz mono s16le) in real time, then
measures end of speech -> first reply audio. Prints one JSON line
`PROBE {...}`; exit 1 if a stage did not happen.

`--greeting-only` (used by `run` as its last warm-up): one simple_chat
session up to the first greeting audio. This fills Ollama's prompt cache
with simple_chat's system prompt (a cold ~300-token prompt costs ~5-10 s on
an M1) and exercises STT + TTS through gradbot itself.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
import wave
from pathlib import Path

DEMOS = Path(__file__).resolve().parents[4] / "demos"
sys.path.insert(0, str(DEMOS))
os.chdir(DEMOS)

import gradbot  # noqa: E402
from simple_chat.main import cfg  # noqa: E402
from simple_chat.main import make_config  # noqa: E402

RATE = 24_000
CHUNK = 1920
CHUNK_S = CHUNK / RATE
TIMEOUT_S = 60
GREETING_QUIET_S = 0.8  # no greeting audio for this long = greeting heard


async def main(wav_path: str | None, speech_end_s: float | None) -> dict:
    """wav_path None: greeting-only warm-up, stop at the first greeting audio."""
    speech = b""
    if wav_path is not None:
        with wave.open(wav_path, "rb") as w:
            assert w.getframerate() == RATE and w.getnchannels() == 1
            speech = w.readframes(w.getnframes())
    if speech_end_s is None:
        speech_end_s = len(speech) / 2 / RATE
    inp, out = await gradbot.run(
        **cfg.client_kwargs,
        session_config=make_config({}),
        input_format=gradbot.AudioFormat.Pcm,
        output_format=gradbot.AudioFormat.Pcm,
    )
    r: dict = {"greeting": [], "stt": [], "reply": [], "events": []}
    state = {"phase": "greeting", "speak_from": None, "speech_end_at": None}
    done = asyncio.Event()
    t0 = time.monotonic()

    async def send() -> None:
        idx = 0
        start = time.monotonic()
        size = CHUNK * 2
        while not done.is_set():
            chunk = bytes(size)
            if state["speak_from"] is not None:
                off = (idx - state["speak_from"]) * size
                if off < len(speech):
                    chunk = speech[off : off + size].ljust(size, b"\0")
                if state["speech_end_at"] is None and off / 2 / RATE >= speech_end_s:
                    state["speech_end_at"] = time.monotonic()
                    r["speech_end_s"] = round(state["speech_end_at"] - t0, 2)
            await inp.send_audio(chunk)
            idx += 1
            if (
                state["phase"] == "greeting"
                and state.get("greeting_generated")
                and time.monotonic() - state["last_audio"] > GREETING_QUIET_S
            ):
                r["greeting_done_s"] = round(time.monotonic() - t0, 2)
                state["phase"] = "speak"
            delay = start + idx * CHUNK_S - time.monotonic()
            if delay > 0:
                await asyncio.sleep(delay)
            if state["phase"] == "speak" and state["speak_from"] is None:
                state["speak_from"] = idx

    async def receive() -> None:
        while (msg := await out.receive()) is not None:
            now = time.monotonic() - t0
            kind = msg.msg_type
            if kind == "event":
                ev = msg.event.event_type
                r["events"].append([round(now, 2), state["phase"], ev])
                if ev == "end_tts_audio" and state["phase"] == "greeting":
                    # end_tts_audio = TTS finished generating; gradbot still
                    # paces the audio out in real time. Speak only once the
                    # greeting has been heard (as a person would), or the
                    # greeting counts as barged-in.
                    state["greeting_generated"] = True
                elif ev == "end_tts_audio" and state["phase"] == "reply":
                    done.set()
                    return
            elif kind == "stt_text":
                r["stt"].append(msg.text)
            elif kind == "tts_text":
                key = "greeting" if state["phase"] == "greeting" else "reply"
                r[key].append(msg.text)
            elif kind == "audio":
                state["last_audio"] = time.monotonic()
                if state["phase"] == "greeting" and "greeting_first_audio_s" not in r:
                    r["greeting_first_audio_s"] = round(now, 2)
                    if wav_path is None:
                        done.set()
                        return
                if state["phase"] == "speak" and state["speech_end_at"] is not None:
                    state["phase"] = "reply"
                    r["latency_s"] = round(time.monotonic() - state["speech_end_at"], 3)

    sender = asyncio.create_task(send())
    try:
        await asyncio.wait_for(receive(), TIMEOUT_S)
    except asyncio.TimeoutError:
        r["timeout"] = True
    finally:
        done.set()
        sender.cancel()
        try:
            await inp.close()
        except Exception:
            pass
    return r


if __name__ == "__main__":
    if sys.argv[1] == "--greeting-only":
        result = asyncio.run(main(None, None))
        ok = "greeting_first_audio_s" in result
    else:
        end = float(sys.argv[2]) if len(sys.argv) > 2 else None
        result = asyncio.run(main(sys.argv[1], end))
        ok = result.get("greeting") and result.get("latency_s") and result.get("reply")
    print("PROBE " + json.dumps(result), flush=True)
    sys.exit(0 if ok else 1)
