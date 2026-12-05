"""Transport-level behavior shared by both endpoints: paths, auth, errors,
health and the server entry point."""

import json

import httpx
import pytest
import websockets
from conftest import audio_msg
from conftest import connect
from conftest import recv_json
from conftest import recv_until
from conftest import silence
from conftest import stt_setup
from conftest import tts_setup

ENDPOINTS = [("speech/asr", stt_setup), ("speech/tts", tts_setup)]


@pytest.mark.parametrize("endpoint,setup", ENDPOINTS)
async def test_doubled_slash_in_path_is_accepted(server, endpoint, setup):
    # gradbot's Python default base URL ends with '/', giving "api//speech/..."
    async with connect(server.ws(endpoint, path_prefix="/api//")) as ws:
        await ws.send(setup())
        assert (await recv_json(ws))["type"] == "ready"


@pytest.mark.parametrize("endpoint,setup", ENDPOINTS)
async def test_any_or_no_api_key_is_accepted(server, endpoint, setup):
    for headers in ({"x-api-key": "local-dummy"}, {}):
        async with websockets.connect(
            server.ws(endpoint), additional_headers=headers, ping_interval=None
        ) as ws:
            await ws.send(setup())
            assert (await recv_json(ws))["type"] == "ready"


@pytest.mark.parametrize(
    "bad",
    [
        "not json",
        json.dumps(["a", "list"]),
        json.dumps({"no": "type"}),
        json.dumps({"type": "launch_rockets"}),
        json.dumps({"type": "audio", "audio": "%%% not base64 %%%"}),
    ],
)
async def test_malformed_stt_message_yields_error_and_stream_survives(
    server, bad
):
    async with connect(server.ws("speech/asr")) as ws:
        await ws.send(stt_setup())
        await recv_json(ws)
        await ws.send(bad)
        err = await recv_json(ws)
        assert err["type"] == "error"
        assert isinstance(err["code"], int)
        assert isinstance(err["message"], str) and err["message"]
        await ws.send(audio_msg(silence(0.08)))
        assert (await recv_json(ws))["type"] == "step"


@pytest.mark.parametrize(
    "bad", ["{oops", json.dumps({"type": "text", "text": 42})]
)
async def test_malformed_tts_message_yields_error(server, bad):
    async with connect(server.ws("speech/tts")) as ws:
        await ws.send(tts_setup())
        await recv_json(ws)
        await ws.send(bad)
        assert (await recv_json(ws))["type"] == "error"


async def test_binary_frame_yields_error(server):
    async with connect(server.ws("speech/asr")) as ws:
        await ws.send(stt_setup())
        await recv_json(ws)
        await ws.send(b"\x00\x01")
        assert (await recv_json(ws))["type"] == "error"


@pytest.mark.parametrize("endpoint", ["speech/asr", "speech/tts"])
async def test_missing_setup_yields_error(server, endpoint):
    async with connect(server.ws(endpoint)) as ws:
        await ws.send(json.dumps({"type": "end_of_stream"}))
        msgs = await recv_until(ws, "error")
    assert msgs[0]["type"] == "error"


def test_health_endpoint_reports_ok(server):
    for path in ("/health", "/api/health"):
        r = httpx.get(f"http://127.0.0.1:{server.port}{path}")
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "ok"
        assert body["stt"] == "stub" and body["tts"] == "stub"


def test_binds_loopback_by_default():
    from gradium_local.__main__ import parse_args

    args = parse_args([])
    assert args.host == "127.0.0.1"
    assert args.port == 8765
