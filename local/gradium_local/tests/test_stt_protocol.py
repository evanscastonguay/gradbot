"""STT websocket protocol (`speech/asr`) as gradbot's Gradium client sees it."""

import json

import numpy as np
import pytest
from conftest import audio_msg
from conftest import connect
from conftest import frames
from conftest import recv_json
from conftest import recv_until
from conftest import silence
from conftest import speech_like
from conftest import stt_setup

UTTERANCE_S = 1.2
TRAILING_SILENCE_S = 1.0


async def stream_utterance(ws, pcm) -> list[dict]:
    """Send `pcm` in gradbot-sized frames, then end_of_stream; return every
    message received up to and including `end_of_stream`."""
    await ws.send(stt_setup())
    assert (await recv_json(ws))["type"] == "ready"
    for frame in frames(pcm):
        await ws.send(audio_msg(frame))
    await ws.send(json.dumps({"type": "end_of_stream"}))
    return await recv_until(ws, "end_of_stream")


def utterance_then_silence():
    return np.concatenate(
        [speech_like(UTTERANCE_S), silence(TRAILING_SILENCE_S)]
    )


async def test_ready_is_first_message(server):
    async with connect(server.ws("speech/asr")) as ws:
        await ws.send(stt_setup())
        ready = await recv_json(ws)
    assert ready["type"] == "ready"
    assert ready["sample_rate"] == 24_000
    assert ready["frame_size"] == 1920
    assert isinstance(ready["delay_in_frames"], (int, float))
    assert isinstance(ready["text_stream_names"], list)
    assert isinstance(ready["request_id"], str)
    assert isinstance(ready["model_name"], str)


async def test_steps_cover_speech_and_silence_at_80ms_cadence(server):
    async with connect(server.ws("speech/asr")) as ws:
        msgs = await stream_utterance(ws, utterance_then_silence())
    steps = [m for m in msgs if m["type"] == "step"]
    total = UTTERANCE_S + TRAILING_SILENCE_S
    assert len(steps) == round(total / 0.08)
    times = [s["total_duration_s"] for s in steps]
    for a, b in zip(times, times[1:]):
        assert b - a == pytest.approx(0.08, abs=1e-6)
    assert times[-1] == pytest.approx(total, abs=0.081)
    assert [s["step_idx"] for s in steps] == list(range(len(steps)))
    for s in steps:
        assert s["step_duration_s"] == pytest.approx(0.08)
        assert len(s["vad"]) >= 3
        for v in s["vad"]:
            assert 0.0 <= v["inactivity_prob"] <= 1.0
            assert v["horizon_s"] > 0


async def test_inactivity_low_during_speech_high_in_trailing_silence(server):
    async with connect(server.ws("speech/asr")) as ws:
        msgs = await stream_utterance(ws, utterance_then_silence())
    steps = [m for m in msgs if m["type"] == "step"]
    in_speech = [s for s in steps if s["total_duration_s"] <= UTTERANCE_S - 0.1]
    trailing = [s for s in steps if s["total_duration_s"] >= UTTERANCE_S + 0.5]
    assert in_speech and trailing
    assert max(s["vad"][2]["inactivity_prob"] for s in in_speech) < 0.4
    assert min(s["vad"][2]["inactivity_prob"] for s in trailing) > 0.8


async def test_text_carries_expected_words_with_start_times(server):
    async with connect(server.ws("speech/asr")) as ws:
        msgs = await stream_utterance(ws, utterance_then_silence())
    texts = [m for m in msgs if m["type"] == "text"]
    words = " ".join(t["text"] for t in texts).lower()
    assert "help" in words
    starts = [t["start_s"] for t in texts]
    assert starts == sorted(starts)
    assert all(0 <= s <= UTTERANCE_S + TRAILING_SILENCE_S for s in starts)
    assert all(isinstance(t["stream_id"], int) for t in texts)


async def test_steps_keep_coming_during_pure_silence(server):
    async with connect(server.ws("speech/asr")) as ws:
        msgs = await stream_utterance(ws, silence(2.0))
    steps = [m for m in msgs if m["type"] == "step"]
    assert len(steps) == 25
    assert not [m for m in msgs if m["type"] == "text"]
    assert all(s["vad"][2]["inactivity_prob"] > 0.8 for s in steps)


async def test_odd_sized_audio_chunks_still_step_every_80ms(server):
    async with connect(server.ws("speech/asr")) as ws:
        await ws.send(stt_setup())
        await recv_json(ws)
        for chunk in frames(silence(1.0), size=1000):
            await ws.send(audio_msg(chunk))
        await ws.send(json.dumps({"type": "end_of_stream"}))
        msgs = await recv_until(ws, "end_of_stream")
    steps = [m for m in msgs if m["type"] == "step"]
    assert len(steps) == 13  # 12.5 frames; trailing partial frame is padded


async def test_time_resets_on_reconnect(server):
    for _ in range(2):
        async with connect(server.ws("speech/asr")) as ws:
            msgs = await stream_utterance(ws, silence(0.4))
        steps = [m for m in msgs if m["type"] == "step"]
        assert steps[0]["step_idx"] == 0
        assert steps[0]["total_duration_s"] == pytest.approx(0.08)
