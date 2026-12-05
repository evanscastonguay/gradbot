"""Kyutai STT backend, observed through the `speech/asr` websocket protocol.

Real-model tests are `slow` (run with `-m slow`); they need the
`kyutai/stt-1b-en_fr-candle` weights in the Hugging Face cache and load them
with hub downloads disabled, exactly like the demo does.
"""

import asyncio
import json
import os
import re
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np
import pytest

from conftest import RunningServer
from conftest import audio_msg
from conftest import connect
from conftest import frames
from conftest import recv_json
from conftest import recv_until
from conftest import silence
from conftest import stt_setup

FIXTURES = Path(__file__).resolve().parent / "fixtures"
WAV = FIXTURES / "weather_question.wav"
META = json.loads((FIXTURES / "weather_question.json").read_text())
STEP_S = 0.08
MASKED_STEPS = 8  # start-of-stream mask: inactivity forced to 1.0
END_OF_TURN = 0.8
BARGE_IN = 0.4


def test_missing_weights_fail_fast_with_a_clear_error(tmp_path):
    env = {
        **os.environ,
        "HF_HUB_CACHE": str(tmp_path / "empty-cache"),
        "HF_HOME": str(tmp_path / "hf-home"),
    }
    proc = subprocess.run(
        [sys.executable, "-m", "gradium_local", "--stt", "kyutai", "--port", "0"],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode != 0
    err = proc.stderr
    assert "kyutai/stt-1b-en_fr-candle" in err
    assert "download" in err.lower()
    assert "Traceback" not in err


# --------------------------------------------------------------------------
# Real model (slow)
# --------------------------------------------------------------------------


def read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        assert w.getframerate() == 24_000 and w.getnchannels() == 1
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")


@pytest.fixture(scope="module")
def kyutai_server():
    from gradium_local.backends import load_backends
    from gradium_local.server import create_app

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    backends = load_backends({"stt": "kyutai", "tts": "stub"})
    backends.warmup()
    with RunningServer(create_app(backends)) as srv:
        yield srv
    del backends


async def stream(srv, pcm: np.ndarray) -> list[dict]:
    async with connect(srv.ws("speech/asr")) as ws:
        await ws.send(stt_setup())
        assert (await recv_json(ws))["type"] == "ready"
        for frame in frames(pcm):
            await ws.send(audio_msg(frame))
        await ws.send(json.dumps({"type": "end_of_stream"}))
        return await recv_until(ws, "end_of_stream", timeout=30)


def inactivity(steps: list[dict]) -> list[float]:
    return [s["vad"][2]["inactivity_prob"] for s in steps]


@pytest.fixture(scope="module")
def fixture_msgs(kyutai_server):
    return asyncio.run(stream(kyutai_server, read_wav(WAV)))


@pytest.mark.slow
def test_fixture_words_are_transcribed(fixture_msgs):
    texts = [m for m in fixture_msgs if m["type"] == "text"]
    words = {re.sub(r"[^a-z]", "", t["text"].lower()) for t in texts}
    assert {"weather", "paris", "tomorrow"} <= words, texts
    starts = [t["start_s"] for t in texts]
    assert starts == sorted(starts)
    assert all(0 <= s <= META["speech_end_s"] for s in starts)


@pytest.mark.slow
def test_vad_has_four_horizons_and_masks_stream_start(fixture_msgs):
    steps = [m for m in fixture_msgs if m["type"] == "step"]
    assert len(steps) == round(META["duration_s"] / STEP_S)
    for s in steps:
        assert [v["horizon_s"] for v in s["vad"]] == [0.5, 1.0, 2.0, 3.0]
    for s in steps[:MASKED_STEPS]:
        assert all(v["inactivity_prob"] == 1.0 for v in s["vad"])


@pytest.mark.slow
def test_inactivity_low_in_speech_high_in_trailing_silence(fixture_msgs):
    steps = [m for m in fixture_msgs if m["type"] == "step"]
    speech_end = META["speech_end_s"]
    in_speech = [s for s in steps[MASKED_STEPS:] if s["total_duration_s"] <= speech_end]
    assert max(inactivity(in_speech)) < BARGE_IN
    # End-of-turn delay: first step past the speech end with prob > 0.8.
    rise = next(
        s["total_duration_s"] - speech_end
        for s in steps
        if s["total_duration_s"] > speech_end
        and s["vad"][2]["inactivity_prob"] > END_OF_TURN
    )
    print(f"\nKYUTAI end-of-turn delay on fixture: {rise:.2f}s")
    assert rise <= 1.0
    tail = [s for s in steps if s["total_duration_s"] >= speech_end + rise]
    assert min(inactivity(tail)) > END_OF_TURN


@pytest.mark.slow
async def test_steps_continue_through_pure_silence(kyutai_server):
    msgs = await stream(kyutai_server, silence(2.0))
    steps = [m for m in msgs if m["type"] == "step"]
    assert len(steps) == 25
    assert not [m for m in msgs if m["type"] == "text"]
    assert min(inactivity(steps)) > END_OF_TURN


@pytest.mark.slow
async def test_new_stream_starts_fresh(kyutai_server):
    # The second stream must not inherit the first one's state (time, words).
    first = await stream(kyutai_server, read_wav(WAV))
    second = await stream(kyutai_server, silence(1.0))
    assert [m for m in first if m["type"] == "text"]
    assert not [m for m in second if m["type"] == "text"]
    steps = [m for m in second if m["type"] == "step"]
    assert steps[0]["step_idx"] == 0


@pytest.mark.slow
async def test_newest_stream_wins_while_an_old_one_is_still_open(kyutai_server):
    # gradbot restarts STT by opening a new stream and dropping the old one;
    # the old socket may still be open (and even send audio) meanwhile.
    async with connect(kyutai_server.ws("speech/asr")) as old:
        await old.send(stt_setup())
        await recv_json(old)
        for frame in frames(read_wav(WAV)[:24_000]):
            await old.send(audio_msg(frame))
        new_msgs = await stream(kyutai_server, read_wav(WAV))
        for frame in frames(silence(0.4)):
            await old.send(audio_msg(frame))
        await old.send(json.dumps({"type": "end_of_stream"}))
        old_msgs = await recv_until(old, "end_of_stream", timeout=30)
    words = {
        re.sub(r"[^a-z]", "", m["text"].lower())
        for m in new_msgs
        if m["type"] == "text"
    }
    assert {"weather", "paris", "tomorrow"} <= words
    assert len([m for m in old_msgs if m["type"] == "step"]) == 13 + 5
