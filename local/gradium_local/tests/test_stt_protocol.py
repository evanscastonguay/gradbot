"""STT websocket protocol (`speech/asr`) as gradbot's Gradium client sees it."""

from conftest import audio_msg
from conftest import connect
from conftest import recv_json
from conftest import stt_setup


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
