"""Kokoro TTS Speech Backend (default TTS).

`KokoroTtsBackend` owns the Gradium-facing behaviour: Voice Mapping, text
buffering and word timings. The model sits behind a small synthesizer
interface (`synthesize(text, voice) -> Iterator[Segment]`); the real one,
`KokoroSynthesizer`, wraps the `kokoro` package (`KPipeline`, CPU) and is the
only place torch/kokoro are imported.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from ..voices import kokoro_voice
from .base import TtsBackend
from .base import TtsChunk
from .base import TtsStream
from .base import TtsWord

KOKORO_RATE = 24_000

# A boundary is punctuation followed by whitespace, i.e. confirmed by the
# next word (so "3." then "5" is not a sentence end). Sentence ends always
# split; clause marks only once the clause is long enough to sound natural.
_BOUNDARY = re.compile(r"([.!?]+|[,;:])[\"')\]]*(?=\s)")
MIN_CLAUSE_CHARS = 10


@dataclass(frozen=True)
class Token:
    """A misaki token: `whitespace` is the text that follows it; times are
    seconds from the start of its segment, or None when Kokoro has none."""

    text: str
    whitespace: str
    start_ts: float | None
    end_ts: float | None


@dataclass(frozen=True)
class Segment:
    """One Kokoro result: 24 kHz float32 audio for `graphemes`."""

    audio: np.ndarray
    graphemes: str
    tokens: list[Token] | None


class Synthesizer(Protocol):
    def warmup(self) -> None: ...

    def synthesize(self, text: str, voice: str) -> Iterator[Segment]: ...


def _token_words(tokens: list[Token] | None) -> list[tuple[float, float]] | None:
    """Group tokens into whitespace-separated words (punctuation sticks to
    its neighbour) and return each word's (start, stop), or None if any
    word lacks timestamps."""
    if not tokens:
        return None
    spans: list[tuple[float, float]] = []
    group: list[Token] = []
    for i, tok in enumerate(tokens):
        group.append(tok)
        if tok.whitespace or i == len(tokens) - 1:
            starts = [t.start_ts for t in group if t.start_ts is not None]
            stops = [t.end_ts for t in group if t.end_ts is not None]
            if not starts or not stops:
                return None
            spans.append((min(starts), max(stops)))
            group = []
    return spans


def _timed_words(words: list[str], segment: Segment, dur: float) -> list[TtsWord]:
    if not words:
        return []
    spans = _token_words(segment.tokens)
    if spans is not None and len(spans) == len(words):
        return [TtsWord(w, a, b) for w, (a, b) in zip(words, spans)]
    per = dur / len(words)
    return [TtsWord(w, i * per, (i + 1) * per) for i, w in enumerate(words)]


class KokoroTtsStream(TtsStream):
    def __init__(self, synth: Synthesizer, voice: str, idle_flush_s: float | None):
        self._synth = synth
        self._voice = voice
        self._buffer = ""
        self.idle_flush_s = idle_flush_s

    def push_text(self, text: str) -> Iterator[TtsChunk]:
        self._buffer += text
        cut = 0
        for m in _BOUNDARY.finditer(self._buffer):
            sentence_end = m.group(1)[0] in ".!?"
            if sentence_end or len(self._buffer[cut : m.end()].strip()) >= (
                MIN_CLAUSE_CHARS
            ):
                cut = m.end()
        if not cut:
            return iter(())
        text, self._buffer = self._buffer[:cut], self._buffer[cut:]
        return self._speak(text)

    def finish(self) -> Iterator[TtsChunk]:
        text, self._buffer = self._buffer, ""
        return self._speak(text)

    def flush_idle(self) -> Iterator[TtsChunk]:
        return self.finish()

    def _speak(self, text: str) -> Iterator[TtsChunk]:
        words = text.split()
        if not words:
            return
        segments = self._synth.synthesize(text.strip(), self._voice)
        cursor = 0
        held = next(segments, None)
        while held is not None:
            following = next(segments, None)
            if following is None:
                seg_words = words[cursor:]
            else:
                seg_words = words[cursor : cursor + len(held.graphemes.split())]
            cursor += len(seg_words)
            pcm = np.asarray(held.audio, dtype=np.float32).reshape(-1)
            dur = len(pcm) / KOKORO_RATE
            yield TtsChunk(
                pcm=pcm,
                sample_rate=KOKORO_RATE,
                words=_timed_words(seg_words, held, dur),
            )
            held = following


class KokoroTtsBackend(TtsBackend):
    name = "kokoro"

    def __init__(
        self,
        synthesizer: Synthesizer | None = None,
        idle_flush_s: float | None = None,
    ):
        self._synth = synthesizer
        self.idle_flush_s = idle_flush_s

    def warmup(self) -> None:
        self._synth.warmup()

    def new_stream(self, voice_id: str | None) -> TtsStream:
        return KokoroTtsStream(
            self._synth, kokoro_voice(voice_id), self.idle_flush_s
        )
