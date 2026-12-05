"""Speech Backend interface.

The protocol layer (`gradium_local.server`) only ever talks to these types.
A backend never sees JSON, base64 or websockets; the server never sees model
code. Backend methods are synchronous and may block: the server calls them
from a worker thread while holding the shared inference lock, so a backend
does not need to be thread-safe.

Lifecycle: a backend is constructed once at startup (load weights in
`__init__`), `warmup()` is called once before the server reports healthy,
then `new_stream()` is called for every websocket connection.
"""

from __future__ import annotations

from abc import ABC
from abc import abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass
from dataclasses import field

import numpy as np


class BackendLoadError(RuntimeError):
    """A backend cannot load (e.g. weights missing from the offline cache).
    The message is shown to the operator as-is, without a traceback."""


class OfflineCheck:
    """Mixin for backend classes: `missing_offline()` lists what the backend
    would need to fetch from the network to load (one human-readable line
    per item), without loading anything. Default: nothing."""

    @classmethod
    def missing_offline(cls) -> list[str]:
        return []


# --------------------------------------------------------------------------
# STT
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class SttWord:
    """A recognized word. `start_s` is relative to the stream start."""

    text: str
    start_s: float


@dataclass(frozen=True)
class VadPrediction:
    """Probability that the user has stopped talking within `horizon_s`."""

    horizon_s: float
    inactivity_prob: float


# Horizon labels of the 4 VAD predictions every STT step carries (Kyutai
# STT's 4 heads); gradbot reads entry 2.
HORIZONS_S = (0.5, 1.0, 2.0, 3.0)


@dataclass(frozen=True)
class SttStep:
    """Output for one frame of input audio.

    `vad` is ordered by horizon; gradbot reads entry 2 (the protocol layer
    pads the list to at least 3 entries by repeating the last one).
    """

    vad: list[VadPrediction]
    words: list[SttWord] = field(default_factory=list)


class SttStream(ABC):
    """One STT conversation. Time starts at 0 for every stream."""

    @abstractmethod
    def step(self, frame: np.ndarray) -> SttStep:
        """Consume exactly one frame (`frame_size` float32 samples in
        [-1, 1], mono, at `sample_rate`) and return its step output."""

    def close(self) -> None:  # noqa: B027 - optional hook
        """Release per-stream state."""


class SttBackend(OfflineCheck, ABC):
    name: str = "?"
    sample_rate: int = 24_000
    frame_size: int = 1920  # 80 ms at 24 kHz
    delay_in_frames: float = 0.0

    @abstractmethod
    def warmup(self) -> None:
        """Exercise the model once so the first real turn is not cold."""

    @abstractmethod
    def new_stream(self, language: str) -> SttStream: ...


# --------------------------------------------------------------------------
# TTS
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class TtsWord:
    """Word timing relative to the start of the chunk it belongs to."""

    text: str
    start_s: float
    stop_s: float


@dataclass(frozen=True)
class TtsChunk:
    """Synthesized audio (float32 mono in [-1, 1]) plus the words it speaks.

    Any sample rate is fine; the protocol layer resamples to 48 kHz.
    """

    pcm: np.ndarray
    sample_rate: int
    words: list[TtsWord] = field(default_factory=list)


class TtsStream(ABC):
    """One TTS request: text arrives word by word, then `finish()`.

    Both methods return iterators so a backend can stream audio as it is
    generated; buffering policy (per word, per sentence...) is the
    backend's business.
    """

    @abstractmethod
    def push_text(self, text: str) -> Iterator[TtsChunk]: ...

    @abstractmethod
    def finish(self) -> Iterator[TtsChunk]:
        """Client sent end_of_stream: synthesize whatever is buffered."""

    # Optional idle flush: if set, and no client message arrives for this
    # many seconds after some text, the server calls `flush_idle()` once.
    # Lets a buffering backend speak a partial clause while the LLM stalls.
    idle_flush_s: float | None = None

    def flush_idle(self) -> Iterator[TtsChunk]:
        """Synthesize whatever is buffered (text is still incoming)."""
        return iter(())

    def close(self) -> None:  # noqa: B027 - optional hook
        """Release per-stream state."""


class TtsBackend(OfflineCheck, ABC):
    name: str = "?"
    # False for a backend whose synthesis is a network wait rather than
    # local compute: the server then runs its calls outside the shared
    # inference lock, so they never stall STT.
    uses_inference_lock: bool = True

    @abstractmethod
    def warmup(self) -> None: ...

    @abstractmethod
    def new_stream(self, voice_id: str | None) -> TtsStream:
        """`voice_id` is the raw Gradium voice id from the client (may be
        None or unknown); map it to a local voice, never fail on it."""
