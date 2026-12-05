"""Audio plumbing shared by the session probes (simple_chat, fantasy_shop)."""

import asyncio
import time
import wave

import pytest

from localmode.probe_audio import CHUNK
from localmode.probe_audio import CHUNK_S
from localmode.probe_audio import RATE
from localmode.probe_audio import read_pcm_wav
from localmode.probe_audio import send_paced


def write_wav(path, rate=RATE, channels=1, width=2, frames=480):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(width)
        w.setframerate(rate)
        w.writeframes(bytes(frames * channels * width))
    return str(path)


def test_reads_24khz_mono_s16le(tmp_path):
    assert read_pcm_wav(write_wav(tmp_path / "ok.wav")) == bytes(960)


@pytest.mark.parametrize(
    "kwargs, problem",
    [
        ({"rate": 16_000}, "16000 Hz"),
        ({"channels": 2}, "2 channels"),
        ({"width": 1}, "8-bit"),
    ],
)
def test_wrong_wav_format_is_a_clear_error(tmp_path, kwargs, problem):
    path = write_wav(tmp_path / "bad.wav", **kwargs)
    with pytest.raises(ValueError, match=problem) as e:
        read_pcm_wav(path)
    assert "24000 Hz mono 16-bit" in str(e.value)


def test_sends_chunks_in_real_time_until_done():
    sent: list[bytes] = []
    after: list[int] = []
    done = asyncio.Event()

    async def send(chunk: bytes) -> None:
        sent.append(chunk)
        if len(sent) == 3:
            done.set()

    async def go() -> float:
        t0 = time.monotonic()
        await send_paced(send, lambda idx: bytes([idx]) * 2 * CHUNK, done, after.append)
        return time.monotonic() - t0

    elapsed = asyncio.run(go())
    assert [c[0] for c in sent] == [0, 1, 2]
    assert all(len(c) == 2 * CHUNK for c in sent)
    assert after == [1, 2, 3]
    assert elapsed >= 2.5 * CHUNK_S
