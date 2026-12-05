"""Kyutai TTS backend through the `speech/tts` websocket protocol.

The model is replaced by a fake synthesizer (the only boundary we fake): it
streams one 80 ms frame of a continuous tone per model step and reports
when each word starts, like Kyutai TTS's state machine does. Chunking, word
timings, 48 kHz output and Voice Mapping are checked fast; real-model
variants live in `test_tts_backends_slow.py`.
"""

import base64
import json
import os
import subprocess
import sys
import threading

import numpy as np
import pytest

from conftest import RunningServer
from conftest import connect
from conftest import recv_json
from conftest import recv_until
from conftest import tts_setup
from gradium_local.backends import Backends
from gradium_local.backends.base import BackendLoadError
from gradium_local.backends.kyutai_tts import Frame
from gradium_local.backends.kyutai_tts import KyutaiTtsBackend
from gradium_local.backends.stub import StubSttBackend
from gradium_local.server import create_app

TTS_RATE = 48_000
MODEL_RATE = 24_000
FRAME = 1920  # 80 ms at 24 kHz
STEP_S = 0.08
FRAMES_PER_WORD = 3
LEAD_FRAMES = 2


class FakeSynthesizer:
    """One word every 3 frames after 2 frames of lead-in; a 200 Hz tone
    that continues across frames (and across calls)."""

    def __init__(self, skip_words: set[str] = frozenset()):
        self.calls: list[tuple[list[str], str]] = []
        self.skip_words = skip_words
        self.pause_after: int | None = None  # frames, then wait for `resume`
        self.resume = threading.Event()
        self._t = 0

    def warmup(self) -> None:
        pass

    def synthesize(self, words: list[str], voice: str):
        self.calls.append((list(words), voice))
        starts = {
            i: (LEAD_FRAMES + i * FRAMES_PER_WORD) * STEP_S
            for i, w in enumerate(words)
            if w not in self.skip_words
        }
        n_frames = LEAD_FRAMES + len(words) * FRAMES_PER_WORD
        for f in range(n_frames):
            if self.pause_after is not None and f == self.pause_after:
                assert self.resume.wait(5), "client never saw the first audio"
            t = (self._t + np.arange(FRAME)) / MODEL_RATE
            self._t += FRAME
            pcm = (0.3 * np.sin(2 * np.pi * 200 * t)).astype(np.float32)
            end = (f + 1) * STEP_S
            ready = [(i, s) for i, s in starts.items() if f * STEP_S <= s < end]
            yield Frame(pcm=pcm, starts=ready)


def kyutai_server(synth, first_words=3, idle_flush_s=0.0) -> RunningServer:
    backend = KyutaiTtsBackend(
        synthesizer=synth, idle_flush_s=idle_flush_s, first_words=first_words
    )
    return RunningServer(create_app(Backends(stt=StubSttBackend(), tts=backend)))


@pytest.fixture
def synth():
    return FakeSynthesizer()


@pytest.fixture
def server(synth):
    with kyutai_server(synth) as srv:
        yield srv


async def send_words(ws, text: str) -> None:
    for i, word in enumerate(text.split()):
        await ws.send(
            json.dumps({"type": "text", "text": word if i == 0 else " " + word})
        )


async def synthesize(ws, text: str, voice_id="cLONiZ4hQ8VpQ4Sz") -> list[dict]:
    await ws.send(tts_setup(voice_id))
    assert (await recv_json(ws))["type"] == "ready"
    await send_words(ws, text)
    await ws.send(json.dumps({"type": "end_of_stream"}))
    return await recv_until(ws, "end_of_stream")


def pcm_of(msgs: list[dict]) -> np.ndarray:
    return (
        np.concatenate(
            [
                np.frombuffer(base64.b64decode(m["audio"]), dtype="<i2")
                for m in msgs
                if m["type"] == "audio"
            ]
        ).astype(np.float64)
        / 32767
    )


async def test_speaks_continuous_48k_audio_with_cumulative_times(server, synth):
    sentence = "Hmph. That sword? Two hundred gold, and not a coin less."
    async with connect(server.ws("speech/tts")) as ws:
        msgs = await synthesize(ws, sentence)

    assert msgs[-1]["type"] == "end_of_stream"
    audio = [m for m in msgs if m["type"] == "audio"]
    expected = 0.0
    for chunk in audio:
        n = len(base64.b64decode(chunk["audio"])) // 2
        assert chunk["start_s"] == pytest.approx(expected, abs=1e-6)
        assert chunk["stop_s"] - chunk["start_s"] == pytest.approx(n / TTS_RATE)
        expected = chunk["stop_s"]
    # 48 kHz: twice the model's samples, and the tone stays smooth across
    # model frames (no step at every 80 ms frame boundary).
    pcm = pcm_of(msgs)
    n_frames = sum(LEAD_FRAMES + FRAMES_PER_WORD * len(w) for w, _ in synth.calls)
    assert len(pcm) == n_frames * 2 * FRAME
    max_step = 0.3 * 2 * np.pi * 200 / TTS_RATE
    assert np.abs(np.diff(pcm)).max() < 1.5 * max_step + 2 / 32767
    assert [m["text"] for m in msgs if m["type"] == "text"] == sentence.split()


async def test_first_chunk_is_three_words_then_whole_sentences(server, synth):
    reply = "Greetings, traveller from the past! What would you like to know?"
    async with connect(server.ws("speech/tts")) as ws:
        msgs = await synthesize(ws, reply)
    assert [words for words, _ in synth.calls] == [
        ["Greetings,", "traveller", "from"],
        ["the", "past!"],
        ["What", "would", "you", "like", "to", "know?"],
    ]
    assert [m["text"] for m in msgs if m["type"] == "text"] == reply.split()


async def test_word_timings_follow_the_model(server):
    # Fake: words start 0.16 s + 0.24 s * i into each synthesis; the first
    # chunk ("Oh! A customer.") lasts 2 + 3 * 3 frames = 0.88 s.
    async with connect(server.ws("speech/tts")) as ws:
        msgs = await synthesize(ws, "Oh! A customer. Fine, you may.")
    starts = [(m["text"], round(m["start_s"], 4)) for m in msgs if m["type"] == "text"]
    assert starts == [
        ("Oh!", 0.16),
        ("A", 0.4),
        ("customer.", 0.64),
        ("Fine,", 0.88 + 0.16),
        ("you", 0.88 + 0.4),
        ("may.", 0.88 + 0.64),
    ]
    audio_end = max(m["stop_s"] for m in msgs if m["type"] == "audio")
    for m in msgs:
        if m["type"] == "text":
            assert m["start_s"] <= m["stop_s"] <= audio_end


async def test_words_the_model_does_not_time_are_still_released():
    synth = FakeSynthesizer(skip_words={"—"})
    with kyutai_server(synth) as srv:
        async with connect(srv.ws("speech/tts")) as ws:
            msgs = await synthesize(ws, "Well — that is all.")
    words = [m for m in msgs if m["type"] == "text"]
    assert [w["text"] for w in words] == ["Well", "that", "is", "all."]
    times = [w["start_s"] for w in words]
    assert times == sorted(times)


async def test_audio_streams_while_the_chunk_is_still_being_synthesized(synth):
    synth.pause_after = 4  # frames; the fake then waits for the client
    with kyutai_server(synth) as srv:
        async with connect(srv.ws("speech/tts")) as ws:
            await ws.send(tts_setup())
            await recv_json(ws)
            await send_words(ws, "Hello there my friend")
            first = await recv_json(ws, timeout=3)
            assert first["type"] in ("text", "audio")
            synth.resume.set()
            await ws.send(json.dumps({"type": "end_of_stream"}))
            msgs = await recv_until(ws, "end_of_stream")
    assert msgs[-1]["type"] == "end_of_stream"


@pytest.mark.parametrize(
    ("voice_id", "kyutai"),
    [
        ("cLONiZ4hQ8VpQ4Sz", "unmute-prod-website/default_voice.wav"),
        (None, "unmute-prod-website/default_voice.wav"),
        ("no-such-voice", "unmute-prod-website/default_voice.wav"),
        ("dME3IWyZBvmh1n1q", "vctk/p237_023.wav"),
        ("uem82D50GRv2Dwma", "vctk/p225_023.wav"),
    ],
    ids=["simple_chat", "null", "unknown", "attendant", "manager"],
)
async def test_voice_mapping(server, synth, voice_id, kyutai):
    async with connect(server.ws("speech/tts")) as ws:
        msgs = await synthesize(ws, "Hi.", voice_id=voice_id)
    assert msgs[-1]["type"] == "end_of_stream"
    assert synth.calls == [(["Hi."], kyutai)]


class BrokenSynthesizer(FakeSynthesizer):
    def synthesize(self, words, voice):
        raise RuntimeError("model exploded")


async def test_synthesis_failure_still_ends_the_stream():
    with kyutai_server(BrokenSynthesizer()) as srv:
        async with connect(srv.ws("speech/tts")) as ws:
            msgs = await synthesize(ws, "Hello there.")
    types = [m["type"] for m in msgs]
    assert "error" in types
    assert types[-1] == "end_of_stream"


def test_missing_weights_fail_fast_with_a_clear_error(tmp_path):
    env = {
        **os.environ,
        "HF_HUB_CACHE": str(tmp_path / "empty-cache"),
        "HF_HOME": str(tmp_path / "hf-home"),
    }
    env.pop("GRADIUM_LOCAL_KYUTAI_TTS_ALLOW_DOWNLOAD", None)
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "gradium_local",
            "--stt",
            "stub",
            "--tts",
            "kyutai",
            "--port",
            "0",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode != 0
    assert "kyutai/tts-1.6b-en_fr" in proc.stderr
    assert "setup" in proc.stderr.lower() or "download" in proc.stderr.lower()
    assert "Traceback" not in proc.stderr


@pytest.mark.parametrize("value", ["0", "three"])
def test_bad_first_words_env_is_a_clean_load_error(monkeypatch, value):
    monkeypatch.setenv("GRADIUM_LOCAL_KYUTAI_TTS_FIRST_WORDS", value)
    with pytest.raises(BackendLoadError, match="KYUTAI_TTS_FIRST_WORDS"):
        KyutaiTtsBackend(synthesizer=FakeSynthesizer())
