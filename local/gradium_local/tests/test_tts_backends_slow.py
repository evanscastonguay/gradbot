"""Real TTS models behind `speech/tts` (slow: run with `-m slow`).

The same protocol tests run against every real TTS backend: Kokoro (the
default; first run downloads ~330 MB) and Kyutai TTS (opt-in; skipped
unless `LOCAL_TTS=kyutai local/bin/setup` cached its weights and voices).
These tests talk to the server only through the websocket, like gradbot.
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
from gradium_local.backends import missing_offline
from gradium_local.server import create_app

pytestmark = pytest.mark.slow

TTS_RATE = 48_000
SENTENCE = "Hello there, how can I help you today? The shop opens at nine."
# First audio (words fed at ~25/s). Kyutai TTS needs >= 18 model steps
# (1.28 s acoustic delay + padding) before its first frame; at ~140 ms per
# step (8-bit) on an M1 that is ~2.5-3 s (ADR 0001 addendum), Kokoro ~0.4 s.
FIRST_AUDIO_BOUND_S = {"kokoro": 1.5, "kyutai": 4.0}


def test_kokoro_is_the_default_tts():
    from gradium_local.backends import DEFAULT_TTS

    assert DEFAULT_TTS == "kokoro"


@pytest.fixture(scope="module", params=["kokoro", "kyutai"])
def tts_server(request):
    if missing_offline({"stt": "stub", "tts": request.param}):
        pytest.skip(f"{request.param} TTS not cached (opt-in: LOCAL_TTS=kyutai setup)")
    backends = load_backends({"stt": "stub", "tts": request.param})
    assert backends.tts.name == request.param
    backends.warmup()
    with RunningServer(create_app(backends)) as srv:
        srv.tts_name = request.param
        yield srv
    del backends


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


async def test_speaks_audible_48k_audio(tts_server):
    async with connect(tts_server.ws("speech/tts")) as ws:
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


@pytest.fixture(scope="module")
def stt():
    if missing_offline({"stt": "kyutai", "tts": "stub"}):
        pytest.skip("Kyutai STT not cached")
    from gradium_local.backends.kyutai_stt import KyutaiSttBackend

    return KyutaiSttBackend()


def transcribe(stt, pcm48: np.ndarray) -> list[str]:
    x = pcm48.astype(np.float32)[::2] / 32767  # 48 -> 24 kHz, enough here
    x = np.concatenate([x, np.zeros(3 * 24_000, np.float32)])
    stream = stt.new_stream("en")
    words = []
    for i in range(0, len(x) - 1920, 1920):
        words += [w.text for w in stream.step(x[i : i + 1920]).words]
    if stream.pending is not None:
        words.append(stream.pending.text)
    stream.close()
    return [w.strip(".,?!").lower() for w in words]


async def test_speech_is_intelligible(tts_server, stt):
    # Loud, speech-shaped noise passes the checks above (4-bit Kyutai TTS
    # did): Kyutai STT must hear most of the words.
    async with connect(tts_server.ws("speech/tts")) as ws:
        msgs, _ = await speak(ws, SENTENCE)
    pcm = np.concatenate(
        [
            np.frombuffer(base64.b64decode(m["audio"]), dtype="<i2")
            for m in msgs
            if m["type"] == "audio"
        ]
    )
    heard = transcribe(stt, pcm)
    expected = [w.strip(".,?!").lower() for w in SENTENCE.split()]
    hits = sum(1 for w in expected if w in heard)
    print(f"\n{tts_server.tts_name} heard: {' '.join(heard)}")
    assert hits >= 0.7 * len(expected), heard


async def test_word_timings_are_ordered_and_within_audio(tts_server):
    async with connect(tts_server.ws("speech/tts")) as ws:
        msgs, _ = await speak(ws, SENTENCE)
    words = [m for m in msgs if m["type"] == "text"]
    audio_end = max(m["stop_s"] for m in msgs if m["type"] == "audio")
    assert [w["text"] for w in words] == SENTENCE.split()
    prev = 0.0
    for w in words:
        assert prev - 1e-6 <= w["start_s"] <= w["stop_s"] <= audio_end + 1e-6, w
        prev = w["start_s"]
    # Real timestamps, not an even spread: the first word starts after
    # the model's lead-in silence.
    assert words[0]["start_s"] > 0.05


async def test_first_audio_arrives_quickly(tts_server):
    async with connect(tts_server.ws("speech/tts")) as ws:
        # ~25 words/s, roughly a local LLM's streaming rate.
        msgs, latency = await speak(ws, SENTENCE, word_delay_s=0.04)
    assert msgs[-1]["type"] == "end_of_stream"
    name = tts_server.tts_name
    print(f"\n{name} first-audio latency: {latency:.3f} s")
    assert latency is not None and latency < FIRST_AUDIO_BOUND_S[name]


async def test_end_of_stream_without_text(tts_server):
    async with connect(tts_server.ws("speech/tts")) as ws:
        await ws.send(tts_setup())
        await recv_json(ws)
        await ws.send(json.dumps({"type": "end_of_stream"}))
        msgs = await recv_until(ws, "end_of_stream")
    assert [m["type"] for m in msgs] == ["end_of_stream"]


@pytest.mark.parametrize("tts", ["kokoro", "kyutai"])
def test_loads_and_speaks_with_no_network(tts):
    """Offline-safe loading: with the hub unreachable (and not told it is
    offline) the backend still loads from the cache and speaks."""
    code = (
        "from gradium_local.backends import load_backends\n"
        f"b = load_backends({{'stt': 'stub', 'tts': {tts!r}}})\n"
        "b.warmup()\n"
        "s = b.tts.new_stream(None)\n"
        "list(s.push_text('Offline works.'))\n"
        "n = sum(len(c.pcm) for c in s.finish())\n"
        "assert n > 0, n\n"
        "print('OK', n)\n"
    )
    if missing_offline({"stt": "stub", "tts": tts}):
        pytest.skip(f"{tts} TTS not cached")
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
