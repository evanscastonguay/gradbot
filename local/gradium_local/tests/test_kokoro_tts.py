"""Kokoro TTS backend through the `speech/tts` websocket protocol.

The model itself is replaced by a fake synthesizer (the only boundary we
fake): it returns a tone per word and misaki-style tokens with known
timestamps, so buffering, word timings and Voice Mapping are checked fast.
Real-model variants live in `test_tts_backends_slow.py`.
"""

import asyncio
import base64
import json

import numpy as np
import pytest

from conftest import RunningServer
from conftest import connect
from conftest import recv_json
from conftest import recv_until
from conftest import tts_setup
from gradium_local.backends import Backends
from gradium_local.backends.base import BackendLoadError
from gradium_local.backends.kokoro import KokoroTtsBackend
from gradium_local.backends.kokoro import Segment
from gradium_local.backends.kokoro import Token
from gradium_local.backends.stub import StubSttBackend
from gradium_local.server import create_app

TTS_RATE = 48_000
KOKORO_RATE = 24_000
WORD_S = 0.2  # fake audio per word
LEAD_S = 0.1  # fake leading silence, like Kokoro's
IDLE_S = 0.3


class FakeSynthesizer:
    """Stands in for Kokoro: tokens split off punctuation like misaki."""

    def __init__(self, with_timestamps: bool = True):
        self.with_timestamps = with_timestamps
        self.calls: list[tuple[str, str]] = []

    def warmup(self) -> None:
        pass

    def synthesize(self, text: str, voice: str):
        self.calls.append((text, voice))
        words = text.split()
        tokens = []
        for i, word in enumerate(words):
            start = LEAD_S + i * WORD_S
            core = word.rstrip(",.!?;:")
            punct = word[len(core) :]
            ws = "" if punct or i == len(words) - 1 else " "
            tokens.append(Token(core, ws, start, start + WORD_S * 0.75))
            if punct:
                last = i == len(words) - 1
                tokens.append(
                    Token(
                        punct,
                        "" if last else " ",
                        start + WORD_S * 0.75,
                        start + WORD_S,
                    )
                )
        n = int((LEAD_S + len(words) * WORD_S) * KOKORO_RATE)
        t = np.arange(n) / KOKORO_RATE
        audio = (0.2 * np.sin(2 * np.pi * 200 * t)).astype(np.float32)
        yield Segment(
            audio=audio,
            graphemes=text,
            tokens=tokens if self.with_timestamps else None,
        )


def kokoro_server(
    synth: FakeSynthesizer, first_words: int | None = 5
) -> RunningServer:
    # Chunking tests below were written for a 5-word first chunk; the
    # default (3) is covered by its own test.
    backend = KokoroTtsBackend(
        synthesizer=synth, idle_flush_s=IDLE_S, first_words=first_words
    )
    return RunningServer(create_app(Backends(stt=StubSttBackend(), tts=backend)))


@pytest.fixture
def synth():
    return FakeSynthesizer()


@pytest.fixture
def server(synth):
    with kokoro_server(synth) as srv:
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


async def test_speaks_a_sentence_as_timed_48k_audio(server):
    sentence = "Hello there, how can I help you today?"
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
    words = [m for m in msgs if m["type"] == "text"]
    assert [w["text"] for w in words] == sentence.split()


async def test_first_clause_is_spoken_before_end_of_stream(server, synth):
    async with connect(server.ws("speech/tts")) as ws:
        await ws.send(tts_setup())
        await recv_json(ws)
        # LLM-style word chunks; a boundary counts once the next word starts
        # (so the "3." of "3.5" is not a sentence end).
        await send_words(ws, "Hello there my friend, how are")
        first = await recv_json(ws)
        assert first["type"] in ("text", "audio")
        assert synth.calls == [("Hello there my friend,", "af_heart")]

        await ws.send(json.dumps({"type": "text", "text": " you? It costs 3."}))
        await ws.send(json.dumps({"type": "text", "text": "5 dollars"}))
        await ws.send(json.dumps({"type": "end_of_stream"}))
        msgs = await recv_until(ws, "end_of_stream")

    assert [text for text, _ in synth.calls] == [
        "Hello there my friend,",
        "how are you?",
        "It costs 3.5 dollars",
    ]
    words = [m["text"] for m in [first] + msgs if m["type"] == "text"]
    assert words == "Hello there my friend, how are you? It costs 3.5 dollars".split()


async def test_first_chunk_flushes_after_five_words_later_ones_wait_for_sentence(
    server, synth
):
    # Latency: the reply's first audio should not wait for a whole sentence.
    reply = (
        "The weather today is sunny with a high of twenty degrees and light "
        "wind from the west. Enjoy it."
    )
    async with connect(server.ws("speech/tts")) as ws:
        msgs = await synthesize(ws, reply)
    assert [text for text, _ in synth.calls] == [
        "The weather today is sunny",
        "with a high of twenty degrees and light wind from the west.",
        "Enjoy it.",
    ]
    assert [m["text"] for m in msgs if m["type"] == "text"] == reply.split()


async def test_default_first_chunk_is_three_words(monkeypatch):
    # Latency default: the reply's first audio waits for 3 words, not 5.
    monkeypatch.delenv("GRADIUM_LOCAL_KOKORO_FIRST_WORDS", raising=False)
    synth = FakeSynthesizer()
    with kokoro_server(synth, first_words=None) as srv:
        async with connect(srv.ws("speech/tts")) as ws:
            await synthesize(ws, "The weather today is sunny and warm.")
    assert [text for text, _ in synth.calls] == [
        "The weather today",
        "is sunny and warm.",
    ]


@pytest.mark.parametrize("value", ["0", "three"])
def test_bad_first_words_env_is_a_clean_load_error(monkeypatch, value):
    # Reported as a one-line load error by `python -m gradium_local`, not a
    # traceback.
    monkeypatch.setenv("GRADIUM_LOCAL_KOKORO_FIRST_WORDS", value)
    with pytest.raises(BackendLoadError, match="GRADIUM_LOCAL_KOKORO_FIRST_WORDS"):
        KokoroTtsBackend(synthesizer=FakeSynthesizer())


def test_bad_idle_env_is_a_clean_load_error(monkeypatch):
    monkeypatch.setenv("GRADIUM_LOCAL_KOKORO_IDLE_S", "soon")
    with pytest.raises(BackendLoadError, match="GRADIUM_LOCAL_KOKORO_IDLE_S"):
        KokoroTtsBackend(synthesizer=FakeSynthesizer())


async def test_first_chunk_flushes_at_the_first_clause_of_three_words(server, synth):
    # "Ah," alone would be a blip of audio followed by a gap.
    async with connect(server.ws("speech/tts")) as ws:
        await synthesize(ws, "Ah, a fine choice, traveller. That sword is yours.")
    assert [text for text, _ in synth.calls] == [
        "Ah, a fine choice,",
        "traveller.",
        "That sword is yours.",
    ]


async def test_words_are_spoken_before_the_audio_so_far_runs_out(synth):
    # Word-by-word text (as gradbot sends it via the LLM shim). The second
    # sentence has no punctuation yet, but the first chunk's audio (0.9 s)
    # is nearly played: speak the complete words now rather than go silent.
    backend = KokoroTtsBackend(synthesizer=synth, idle_flush_s=0, first_words=5)
    app = create_app(Backends(stt=StubSttBackend(), tts=backend))
    with RunningServer(app) as srv:
        async with connect(srv.ws("speech/tts")) as ws:
            await ws.send(tts_setup())
            await recv_json(ws)
            for word in ["Hello ", "there, ", "my ", "friend. "]:
                await ws.send(json.dumps({"type": "text", "text": word}))
            await recv_json(ws)
            await asyncio.sleep(0.6)
            for word in ["the ", "sword ", "costs ", "one ", "hundred ", "gold"]:
                await ws.send(json.dumps({"type": "text", "text": word}))
            await ws.send(json.dumps({"type": "end_of_stream"}))
            await recv_until(ws, "end_of_stream")
    assert [text for text, _ in synth.calls] == [
        "Hello there, my friend.",
        "the sword costs",
        "one hundred gold",
    ]


async def test_idle_text_is_spoken_without_waiting_for_end_of_stream(server, synth):
    async with connect(server.ws("speech/tts")) as ws:
        await ws.send(tts_setup())
        await recv_json(ws)
        await send_words(ws, "Let me check")  # e.g. LLM pauses for a tool call
        loop = asyncio.get_running_loop()
        sent = loop.time()
        first = await recv_json(ws, timeout=3)
        waited = loop.time() - sent
        assert first["type"] in ("text", "audio")
        assert IDLE_S * 0.8 <= waited < IDLE_S + 1.0
        assert synth.calls == [("Let me check", "af_heart")]

        await send_words(ws, " that.")
        await ws.send(json.dumps({"type": "end_of_stream"}))
        msgs = await recv_until(ws, "end_of_stream")

    assert [text for text, _ in synth.calls] == ["Let me check", "that."]
    audio = [m for m in [first] + msgs if m["type"] == "audio"]
    for a, b in zip(audio, audio[1:]):
        assert b["start_s"] == pytest.approx(a["stop_s"])


def word_times(msgs: list[dict]) -> list[tuple[str, float, float]]:
    return [
        (m["text"], round(m["start_s"], 4), round(m["stop_s"], 4))
        for m in msgs
        if m["type"] == "text"
    ]


async def test_word_timings_come_from_kokoro_timestamps(server):
    # Fake: 0.1 s lead-in, 0.2 s per word, word sounds for 0.15 s and its
    # punctuation for the remaining 0.05 s. Two chunks: 0.9 s, then 0.7 s.
    async with connect(server.ws("speech/tts")) as ws:
        msgs = await synthesize(ws, "Hello there my friend, how are you?")
    assert word_times(msgs) == [
        ("Hello", 0.1, 0.25),
        ("there", 0.3, 0.45),
        ("my", 0.5, 0.65),
        ("friend,", 0.7, 0.9),
        ("how", 1.0, 1.15),
        ("are", 1.2, 1.35),
        ("you?", 1.4, 1.6),
    ]


async def test_word_timings_spread_evenly_without_timestamps():
    with kokoro_server(FakeSynthesizer(with_timestamps=False)) as srv:
        async with connect(srv.ws("speech/tts")) as ws:
            msgs = await synthesize(ws, "Hello there my friend, how are you?")
    assert word_times(msgs) == [
        ("Hello", 0.0, 0.225),
        ("there", 0.225, 0.45),
        ("my", 0.45, 0.675),
        ("friend,", 0.675, 0.9),
        ("how", 0.9, 1.1333),
        ("are", 1.1333, 1.3667),
        ("you?", 1.3667, 1.6),
    ]


@pytest.mark.parametrize(
    "voice_id",
    ["cLONiZ4hQ8VpQ4Sz", None, "no-such-voice"],
    ids=["simple_chat-default", "null", "unknown"],
)
async def test_voice_mapping_picks_af_heart(server, synth, voice_id):
    async with connect(server.ws("speech/tts")) as ws:
        msgs = await synthesize(ws, "Hi.", voice_id=voice_id)
    assert msgs[-1]["type"] == "end_of_stream"
    assert synth.calls == [("Hi.", "af_heart")]


@pytest.mark.parametrize(
    ("voice_id", "kokoro"),
    [("dME3IWyZBvmh1n1q", "bm_george"), ("uem82D50GRv2Dwma", "af_bella")],
    ids=["fantasy_shop-attendant", "fantasy_shop-manager"],
)
async def test_voice_mapping_fantasy_shop_roles(server, synth, voice_id, kokoro):
    async with connect(server.ws("speech/tts")) as ws:
        msgs = await synthesize(ws, "Hi.", voice_id=voice_id)
    assert msgs[-1]["type"] == "end_of_stream"
    assert synth.calls == [("Hi.", kokoro)]


class BrokenSynthesizer(FakeSynthesizer):
    def synthesize(self, text: str, voice: str):
        raise RuntimeError("model exploded")


async def test_synthesis_failure_still_ends_the_stream():
    with kokoro_server(BrokenSynthesizer()) as srv:
        async with connect(srv.ws("speech/tts")) as ws:
            msgs = await synthesize(ws, "Hello there.")
    types = [m["type"] for m in msgs]
    assert "error" in types
    assert types[-1] == "end_of_stream"
