"""Deterministic stub Speech Backends (no models).

STT: energy-based "VAD" + scripted words. Non-silent frames get a low
inactivity probability; silent frames a high one. One scripted word is
emitted every few non-silent frames; any words left when the utterance ends
(first silent frame) are emitted then, so each utterance yields the whole
script. Words come from `GRADIUM_LOCAL_STUB_WORDS` (default below).

TTS: each text chunk becomes a short quiet tone (24 kHz, to exercise the
server's resampling) with its words spread evenly across it.
"""

from __future__ import annotations

import os
from collections.abc import Iterator

import numpy as np

from .base import SttBackend
from .base import SttStep
from .base import SttStream
from .base import SttWord
from .base import TtsBackend
from .base import TtsChunk
from .base import TtsStream
from .base import TtsWord
from .base import VadPrediction

DEFAULT_WORDS = "hello can you help me"
HORIZONS_S = (0.5, 1.0, 2.0, 3.0)
SPEECH_PROB = 0.05
SILENCE_PROB = 0.95
RMS_THRESHOLD = 0.01
FRAMES_PER_WORD = 3


def _vad(prob: float) -> list[VadPrediction]:
    return [VadPrediction(h, prob) for h in HORIZONS_S]


class StubSttStream(SttStream):
    def __init__(self, words: list[str], frame_s: float):
        self._words = words
        self._frame_s = frame_s
        self._idx = 0
        self._speech_frames = 0
        self._next_word = 0

    def step(self, frame: np.ndarray) -> SttStep:
        t = self._idx * self._frame_s
        self._idx += 1
        rms = float(np.sqrt(np.mean(np.square(frame)))) if len(frame) else 0.0
        if rms > RMS_THRESHOLD:
            out = []
            if (
                self._speech_frames % FRAMES_PER_WORD == 0
                and self._next_word < len(self._words)
            ):
                out.append(SttWord(self._words[self._next_word], t))
                self._next_word += 1
            self._speech_frames += 1
            return SttStep(vad=_vad(SPEECH_PROB), words=out)
        out = []
        if self._speech_frames:
            out = [SttWord(w, t) for w in self._words[self._next_word :]]
            self._speech_frames = 0
            self._next_word = 0
        return SttStep(vad=_vad(SILENCE_PROB), words=out)


class StubSttBackend(SttBackend):
    name = "stub"

    def __init__(self, words: str | None = None):
        words = words or os.environ.get("GRADIUM_LOCAL_STUB_WORDS", DEFAULT_WORDS)
        self.words = words.split()

    def warmup(self) -> None:
        stream = self.new_stream("en")
        stream.step(np.zeros(self.frame_size, dtype=np.float32))

    def new_stream(self, language: str) -> SttStream:
        return StubSttStream(self.words, self.frame_size / self.sample_rate)


STUB_TTS_RATE = 24_000
SECONDS_PER_WORD = 0.25


class StubTtsStream(TtsStream):
    def push_text(self, text: str) -> Iterator[TtsChunk]:
        words = text.split()
        if not words:
            return
        n = int(len(words) * SECONDS_PER_WORD * STUB_TTS_RATE)
        t = np.arange(n) / STUB_TTS_RATE
        pcm = (0.1 * np.sin(2 * np.pi * 330 * t)).astype(np.float32)
        dur = n / STUB_TTS_RATE
        per = dur / len(words)
        timed = [TtsWord(w, i * per, (i + 1) * per) for i, w in enumerate(words)]
        yield TtsChunk(pcm=pcm, sample_rate=STUB_TTS_RATE, words=timed)

    def finish(self) -> Iterator[TtsChunk]:
        return iter(())


class StubTtsBackend(TtsBackend):
    name = "stub"

    def warmup(self) -> None:
        for _ in self.new_stream(None).push_text("warm up"):
            pass

    def new_stream(self, voice_id: str | None) -> TtsStream:
        return StubTtsStream()
