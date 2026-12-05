"""Audio plumbing shared by the session probes (session_probe, shop_probe).

The probes stand in for a browser microphone: 24 kHz mono s16le PCM sent
to gradbot in 80 ms chunks, in real time. Stdlib only; the probes run as
scripts under the demos' interpreter and import this as `probe_audio`.
"""

from __future__ import annotations

import asyncio
import time
import wave
from collections.abc import Awaitable
from collections.abc import Callable

RATE = 24_000
CHUNK = 1920  # samples per send: 80 ms
CHUNK_S = CHUNK / RATE
CHUNK_BYTES = CHUNK * 2


def read_pcm_wav(path: str) -> bytes:
    """The PCM frames of a 24 kHz mono 16-bit WAV; ValueError otherwise."""
    with wave.open(path, "rb") as w:
        problems = []
        if w.getframerate() != RATE:
            problems.append(f"{w.getframerate()} Hz")
        if w.getnchannels() != 1:
            problems.append(f"{w.getnchannels()} channels")
        if w.getsampwidth() != 2:
            problems.append(f"{8 * w.getsampwidth()}-bit")
        if problems:
            raise ValueError(
                f"{path}: expected a {RATE} Hz mono 16-bit WAV, got "
                + ", ".join(problems)
            )
        return w.readframes(w.getnframes())


async def send_paced(
    send: Callable[[bytes], Awaitable[None]],
    next_chunk: Callable[[int], bytes],
    done: asyncio.Event,
    after_send: Callable[[int], None] | None = None,
) -> None:
    """Send `next_chunk(idx)` every CHUNK_S (idx = 0, 1, ...) until `done`.

    `after_send(n)` runs after the n-th chunk is sent, before the pause.
    """
    idx = 0
    start = time.monotonic()
    while not done.is_set():
        await send(next_chunk(idx))
        idx += 1
        if after_send is not None:
            after_send(idx)
        delay = start + idx * CHUNK_S - time.monotonic()
        if delay > 0:
            await asyncio.sleep(delay)
