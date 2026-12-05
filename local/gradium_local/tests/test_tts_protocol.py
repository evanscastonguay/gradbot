"""TTS websocket protocol (`speech/tts`) as gradbot's Gradium client sees it."""

import base64
import json

import pytest

from conftest import connect
from conftest import recv_json
from conftest import recv_until
from conftest import tts_setup

TTS_RATE = 48_000
SENTENCE = "Hello there, how can I help you today?"


async def synthesize(ws, text: str, voice_id="cLONiZ4hQ8VpQ4Sz") -> list[dict]:
    """Send word-sized chunks like gradbot does, then end_of_stream."""
    await ws.send(tts_setup(voice_id))
    ready = await recv_json(ws)
    assert ready["type"] == "ready"
    for i, word in enumerate(text.split()):
        await ws.send(
            json.dumps({"type": "text", "text": word if i == 0 else " " + word})
        )
    await ws.send(json.dumps({"type": "end_of_stream"}))
    return [ready] + await recv_until(ws, "end_of_stream")


async def test_ready_is_first_message(server):
    async with connect(server.ws("speech/tts")) as ws:
        await ws.send(tts_setup())
        ready = await recv_json(ws)
    assert ready["type"] == "ready"
    assert ready["sample_rate"] == TTS_RATE
    assert isinstance(ready["frame_size"], int)
    assert isinstance(ready["audio_stream_names"], list)
    assert isinstance(ready["text_stream_names"], list)
    assert isinstance(ready["request_id"], str)


async def test_audio_is_48k_pcm_with_contiguous_times(server):
    async with connect(server.ws("speech/tts")) as ws:
        msgs = await synthesize(ws, SENTENCE)
    audio = [m for m in msgs if m["type"] == "audio"]
    assert audio
    expected_start = 0.0
    for chunk in audio:
        pcm = base64.b64decode(chunk["audio"])
        assert len(pcm) % 2 == 0
        n_samples = len(pcm) // 2
        assert chunk["start_s"] == pytest.approx(expected_start, abs=1e-6)
        assert chunk["stop_s"] - chunk["start_s"] == pytest.approx(
            n_samples / TTS_RATE, abs=1e-6
        )
        assert isinstance(chunk["stream_id"], int)
        expected_start = chunk["stop_s"]
    total = sum(len(base64.b64decode(c["audio"])) // 2 for c in audio)
    assert audio[-1]["stop_s"] == pytest.approx(total / TTS_RATE, abs=1e-6)


async def test_words_are_timed_in_order_within_audio_span(server):
    async with connect(server.ws("speech/tts")) as ws:
        msgs = await synthesize(ws, SENTENCE)
    words = [m for m in msgs if m["type"] == "text"]
    audio_end = max(m["stop_s"] for m in msgs if m["type"] == "audio")
    assert [w["text"].strip() for w in words] == SENTENCE.split()
    prev_start = 0.0
    for w in words:
        assert 0.0 <= w["start_s"] <= w["stop_s"] <= audio_end + 1e-6
        assert w["start_s"] >= prev_start
        prev_start = w["start_s"]


async def test_end_of_stream_is_last(server):
    async with connect(server.ws("speech/tts")) as ws:
        msgs = await synthesize(ws, "Short one.")
    assert msgs[-1]["type"] == "end_of_stream"
    assert [m for m in msgs if m["type"] == "error"] == []


@pytest.mark.parametrize("voice_id", [None, "no-such-voice"])
async def test_null_or_unknown_voice_id_still_speaks(server, voice_id):
    async with connect(server.ws("speech/tts")) as ws:
        msgs = await synthesize(ws, "Still works.", voice_id=voice_id)
    assert [m for m in msgs if m["type"] == "audio"]
    assert msgs[-1]["type"] == "end_of_stream"


async def test_empty_request_ends_cleanly(server):
    async with connect(server.ws("speech/tts")) as ws:
        await ws.send(tts_setup())
        await recv_json(ws)
        await ws.send(json.dumps({"type": "end_of_stream"}))
        msgs = await recv_until(ws, "end_of_stream")
    assert [m["type"] for m in msgs] == ["end_of_stream"]


async def test_trailing_dashes_are_not_echoed_as_spoken_text(server):
    # gradbot's system prompt reads a reply ending in "—" as "you were
    # interrupted". qwen2.5 sometimes ends its own replies with " —"; echoed
    # back, the next turn starts with a bogus interruption marker and the
    # model answers "sorry, there's some noise on my end". Dashes are not
    # spoken, so they are not reported as spoken words.
    async with connect(server.ws("speech/tts")) as ws:
        msgs = await synthesize(ws, "Ready for the year 2347— to begin? —")
    words = [m["text"] for m in msgs if m["type"] == "text"]
    assert words == ["Ready", "for", "the", "year", "2347", "to", "begin?"]
