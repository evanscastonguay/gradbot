"""Drive the real gradbot engine for one user turn; print a JSON summary.

Runs under the *gradbot* Python environment (not gradium_local's), so it
uses only the stdlib plus gradbot. Config via env:
  GRADIUM_BASE_URL, LLM_BASE_URL, E2E_TIMEOUT_S (default 45),
  E2E_INPUT_WAV (optional 24 kHz mono s16le WAV to speak instead of a tone)
"""

import asyncio
import json
import math
import os
import struct
import sys
import time
import wave

import gradbot

RATE = 24_000
CHUNK = 1920  # 80 ms
CHUNK_S = CHUNK / RATE
SPEECH_S = 1.2


def pcm_chunk(idx: int) -> bytes:
    """User audio: a tone for SPEECH_S seconds (stands in for an utterance),
    then silence forever."""
    out = []
    for i in range(CHUNK):
        n = idx * CHUNK + i
        t = n / RATE
        v = 0.3 * math.sin(2 * math.pi * 220 * t) if t < SPEECH_S else 0.0
        out.append(int(v * 32767))
    return struct.pack(f"<{CHUNK}h", *out)


def wav_chunks(path: str):
    """User audio from a WAV, then silence forever."""
    with wave.open(path, "rb") as w:
        assert w.getframerate() == RATE and w.getnchannels() == 1
        data = w.readframes(w.getnframes())
    size = CHUNK * 2

    def chunk(idx: int) -> bytes:
        return data[idx * size : (idx + 1) * size].ljust(size, b"\0")

    return chunk


async def main() -> dict:
    timeout_s = float(os.environ.get("E2E_TIMEOUT_S", "45"))
    tool = gradbot.ToolDef(
        name="get_time",
        description="Get the current time.",
        parameters_json=json.dumps(
            {"type": "object", "properties": {"timezone": {"type": "string"}}}
        ),
    )
    config = gradbot.SessionConfig(
        voice_id="cLONiZ4hQ8VpQ4Sz",
        instructions="You are a terse test assistant.",
        assistant_speaks_first=False,
        silence_timeout_s=60.0,
        tools=[tool],
    )
    inp, out = await gradbot.run(
        gradium_api_key="local-dummy",
        gradium_base_url=os.environ["GRADIUM_BASE_URL"],
        llm_base_url=os.environ["LLM_BASE_URL"],
        llm_model_name="stub",
        llm_api_key="stub",
        session_config=config,
        input_format=gradbot.AudioFormat.Pcm,
        output_format=gradbot.AudioFormat.Pcm,
    )

    summary = {
        "stt_text": [],
        "tts_text": [],
        "events": [],
        "tool_calls": [],
        "audio_bytes": 0,
        "audio_bytes_after_tool": 0,
        "done": False,
    }
    done = asyncio.Event()
    wav = os.environ.get("E2E_INPUT_WAV")
    next_chunk = wav_chunks(wav) if wav else pcm_chunk

    async def send_audio():
        idx = 0
        start = time.monotonic()
        while not done.is_set():
            await inp.send_audio(next_chunk(idx))
            idx += 1
            delay = start + idx * CHUNK_S - time.monotonic()
            if delay > 0:
                await asyncio.sleep(delay)

    async def receive():
        while True:
            msg = await out.receive()
            if msg is None:
                return
            kind = msg.msg_type
            if kind == "stt_text":
                summary["stt_text"].append(msg.text)
            elif kind == "tts_text":
                summary["tts_text"].append(msg.text)
            elif kind == "audio":
                n = len(msg.data or b"")
                summary["audio_bytes"] += n
                if summary["tool_calls"]:
                    summary["audio_bytes_after_tool"] += n
            elif kind == "tool_call":
                call = msg.tool_call
                summary["tool_calls"].append(
                    {"name": call.tool_name, "args": json.loads(call.args_json)}
                )
                await msg.tool_call_handle.send(json.dumps({"time": "12:00"}))
            elif kind == "event":
                ev = msg.event.event_type
                summary["events"].append(ev)
                if (
                    ev == "end_tts_audio"
                    and summary["tool_calls"]
                    and summary["audio_bytes_after_tool"]
                ):
                    summary["done"] = True
                    done.set()
                    return

    sender = asyncio.create_task(send_audio())
    try:
        await asyncio.wait_for(receive(), timeout_s)
    except asyncio.TimeoutError:
        summary["timeout"] = True
    finally:
        done.set()
        sender.cancel()
        try:
            await inp.close()
        except Exception:
            pass
    return summary


if __name__ == "__main__":
    result = asyncio.run(main())
    sys.stdout.write("E2E_SUMMARY " + json.dumps(result) + "\n")
