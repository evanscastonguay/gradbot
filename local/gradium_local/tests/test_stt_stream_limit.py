"""STT streams end gracefully before the backend's stream-length bound.

Kyutai STT stops transcribing after ~30 min of one stream. The server ends
the stream itself (end_of_stream, then close) once it has run for
`stt_max_stream_s` of audio, preferring a moment where the user is silent,
so gradbot's client reconnects (it does for streams that lived >= 20 s).
Limits are shortened here via `create_app` config.
"""

import json

import numpy as np
import pytest
import websockets

from conftest import RunningServer
from conftest import audio_msg
from conftest import connect
from conftest import frames
from conftest import recv_json
from conftest import silence
from conftest import speech_like
from conftest import stt_setup
from gradium_local.backends import load_backends
from gradium_local.server import create_app

MAX_S = 1.0
GRACE_S = 0.8


@pytest.fixture(scope="module")
def limited_server():
    backends = load_backends({"stt": "stub", "tts": "stub"})
    app = create_app(backends, stt_max_stream_s=MAX_S, stt_max_stream_grace_s=GRACE_S)
    with RunningServer(app) as srv:
        yield srv


async def send_and_collect(ws, pcm) -> list[dict]:
    """Stream `pcm` frame by frame (never sending end_of_stream ourselves);
    return everything received until the server closes the socket."""
    await ws.send(stt_setup())
    assert (await recv_json(ws))["type"] == "ready"
    msgs = []
    try:
        for frame in frames(pcm):
            await ws.send(audio_msg(frame))
        while True:
            msgs.append(await recv_json(ws))
    except websockets.ConnectionClosedOK:
        pass
    return msgs


async def test_silent_stream_ends_at_the_limit(limited_server):
    async with connect(limited_server.ws("speech/asr")) as ws:
        msgs = await send_and_collect(ws, silence(3.0))
    steps = [m for m in msgs if m["type"] == "step"]
    assert msgs[-1]["type"] == "end_of_stream"
    assert steps[-1]["total_duration_s"] == pytest.approx(MAX_S, abs=0.081)


async def test_ending_waits_for_silence_after_the_limit(limited_server):
    pcm = np.concatenate([speech_like(1.4), silence(2.0)])
    async with connect(limited_server.ws("speech/asr")) as ws:
        msgs = await send_and_collect(ws, pcm)
    steps = [m for m in msgs if m["type"] == "step"]
    assert msgs[-1]["type"] == "end_of_stream"
    last = steps[-1]
    assert 1.4 < last["total_duration_s"] < MAX_S + GRACE_S
    assert last["vad"][2]["inactivity_prob"] > 0.8
    # The utterance's words were delivered before the stream ended.
    assert "help" in [m["text"] for m in msgs if m["type"] == "text"]


async def test_continuous_speech_is_cut_at_limit_plus_grace(limited_server):
    async with connect(limited_server.ws("speech/asr")) as ws:
        msgs = await send_and_collect(ws, speech_like(4.0))
    steps = [m for m in msgs if m["type"] == "step"]
    assert msgs[-1]["type"] == "end_of_stream"
    assert steps[-1]["total_duration_s"] == pytest.approx(MAX_S + GRACE_S, abs=0.081)


def test_cli_reads_stream_limit_from_env(monkeypatch):
    from gradium_local.__main__ import parse_args

    assert parse_args([]).stt_max_stream_s == 27 * 60
    monkeypatch.setenv("GRADIUM_LOCAL_STT_MAX_STREAM_S", "30")
    monkeypatch.setenv("GRADIUM_LOCAL_STT_MAX_STREAM_GRACE_S", "5")
    args = parse_args([])
    assert (args.stt_max_stream_s, args.stt_max_stream_grace_s) == (30.0, 5.0)


async def test_default_server_does_not_end_short_streams(server):
    async with connect(server.ws("speech/asr")) as ws:
        await ws.send(stt_setup())
        assert (await recv_json(ws))["type"] == "ready"
        for frame in frames(silence(3.0)):
            await ws.send(audio_msg(frame))
        await ws.send(json.dumps({"type": "end_of_stream"}))
        types = []
        while (m := await recv_json(ws))["type"] != "end_of_stream":
            types.append(m["type"])
    assert types.count("step") == round(3.0 / 0.08)
