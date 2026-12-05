"""Real Kokoro model behind `speech/tts` (slow: run with `-m slow`).

Needs the Kokoro weights in the Hugging Face cache (first run downloads
them, ~330 MB). These tests talk to the server only through the websocket,
like gradbot does.
"""

import asyncio
import base64
import json
import os
import subprocess
import sys

import numpy as np
import pytest

from conftest import RunningServer
from conftest import connect
from conftest import recv_json
from conftest import recv_until
from conftest import tts_setup
from gradium_local.backends import load_backends
from gradium_local.server import create_app

pytestmark = pytest.mark.slow

TTS_RATE = 48_000
SENTENCE = "Hello there, how can I help you today? The shop opens at nine."


@pytest.fixture(scope="module")
def kokoro_server():
    env_tts = os.environ.pop("GRADIUM_LOCAL_TTS", None)
    try:
        backends = load_backends({"stt": "stub"})  # TTS: the default
    finally:
        if env_tts is not None:
            os.environ["GRADIUM_LOCAL_TTS"] = env_tts
    assert backends.tts.name == "kokoro", "Kokoro must be the default TTS"
    backends.warmup()
    with RunningServer(create_app(backends)) as srv:
        yield srv


async def speak(ws, text: str, word_delay_s: float = 0.0, voice_id=None):
    """Send `text` word by word (like an LLM stream), then end_of_stream.
    Returns (messages, seconds from first word to first audio)."""
    loop = asyncio.get_running_loop()
    await ws.send(tts_setup(voice_id))
    assert (await recv_json(ws))["type"] == "ready"
    msgs: list[dict] = []
    first_audio: list[float] = []

    async def reader():
        while True:
            msg = await recv_json(ws, timeout=30)
            msgs.append(msg)
            if msg["type"] == "audio" and not first_audio:
                first_audio.append(loop.time())
            if msg["type"] == "end_of_stream":
                return

    task = asyncio.create_task(reader())
    t0 = loop.time()
    for i, word in enumerate(text.split()):
        await ws.send(json.dumps({"type": "text", "text": (" " if i else "") + word}))
        await asyncio.sleep(word_delay_s)
    await ws.send(json.dumps({"type": "end_of_stream"}))
    await asyncio.wait_for(task, 60)
    return msgs, (first_audio[0] - t0) if first_audio else None


async def test_speaks_audible_48k_audio(kokoro_server):
    async with connect(kokoro_server.ws("speech/tts")) as ws:
        msgs, _ = await speak(ws, SENTENCE, voice_id="cLONiZ4hQ8VpQ4Sz")
    assert msgs[-1]["type"] == "end_of_stream"
    assert not [m for m in msgs if m["type"] == "error"]
    audio = [m for m in msgs if m["type"] == "audio"]
    pcm = np.concatenate(
        [np.frombuffer(base64.b64decode(m["audio"]), dtype="<i2") for m in audio]
    )
    seconds = len(pcm) / TTS_RATE
    assert 2.0 < seconds < 15.0
    assert audio[-1]["stop_s"] == pytest.approx(seconds, abs=1e-6)
    rms = float(np.sqrt(np.mean(pcm.astype(np.float64) ** 2)))
    assert rms > 300, f"audio too quiet (rms={rms:.0f})"
    # Speech, not a tone at 24 kHz upsampled: energy concentrated < 12 kHz.
    spectrum = np.abs(np.fft.rfft(pcm.astype(np.float64)))
    freqs = np.fft.rfftfreq(len(pcm), 1 / TTS_RATE)
    assert spectrum[freqs < 4000].sum() > spectrum[freqs > 12000].sum()


async def test_word_timings_are_ordered_and_within_audio(kokoro_server):
    async with connect(kokoro_server.ws("speech/tts")) as ws:
        msgs, _ = await speak(ws, SENTENCE)
    words = [m for m in msgs if m["type"] == "text"]
    audio_end = max(m["stop_s"] for m in msgs if m["type"] == "audio")
    assert [w["text"] for w in words] == SENTENCE.split()
    prev = 0.0
    for w in words:
        assert prev - 1e-6 <= w["start_s"] <= w["stop_s"] <= audio_end + 1e-6, w
        prev = w["start_s"]
    # Real timestamps, not an even spread: the first word starts after
    # Kokoro's lead-in silence.
    assert words[0]["start_s"] > 0.05


async def test_first_audio_arrives_quickly(kokoro_server):
    async with connect(kokoro_server.ws("speech/tts")) as ws:
        # ~25 words/s, roughly a local LLM's streaming rate.
        msgs, latency = await speak(ws, SENTENCE, word_delay_s=0.04)
    assert msgs[-1]["type"] == "end_of_stream"
    print(f"\nKokoro first-audio latency: {latency:.3f} s")
    assert latency is not None and latency < 1.5


async def test_end_of_stream_without_text(kokoro_server):
    async with connect(kokoro_server.ws("speech/tts")) as ws:
        await ws.send(tts_setup())
        await recv_json(ws)
        await ws.send(json.dumps({"type": "end_of_stream"}))
        msgs = await recv_until(ws, "end_of_stream")
    assert [m["type"] for m in msgs] == ["end_of_stream"]


def test_loads_and_speaks_with_no_network():
    """Offline-safe loading: with the hub unreachable (and not told it is
    offline) the backend still loads from the cache and speaks."""
    code = (
        "from gradium_local.backends import load_backends\n"
        "b = load_backends({'stt': 'stub', 'tts': 'kokoro'})\n"
        "b.warmup()\n"
        "s = b.tts.new_stream(None)\n"
        "list(s.push_text('Offline works.'))\n"
        "n = sum(len(c.pcm) for c in s.finish())\n"
        "assert n > 0, n\n"
        "print('OK', n)\n"
    )
    env = {
        **os.environ,
        "HF_ENDPOINT": "http://127.0.0.1:9",  # nothing listens there
        "HF_HUB_OFFLINE": "0",
        "HF_HUB_ETAG_TIMEOUT": "2",
    }
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert proc.returncode == 0 and "OK" in proc.stdout, proc.stderr[-3000:]
