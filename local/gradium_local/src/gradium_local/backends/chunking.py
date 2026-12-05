"""Text buffering for TTS backends that synthesize whole chunks of text.

Shared by Kokoro and Kyutai TTS. gradbot sends the reply word by word; a
`ChunkedTtsStream` decides when buffered text is worth speaking:

- the first chunk of a stream is cut early (first boundary after a few
  words, or `first_words` confirmed words) for a fast first audio;
- later chunks wait for a sentence end or a long-enough clause;
- optionally ("starving" cut), the complete words buffered are spoken as
  soon as the audio produced so far is about to run out.

Subclasses implement `_speak(text)`, which yields the chunk's audio and
calls `_produced(seconds)` for every piece of audio it yields.
"""

from __future__ import annotations

import os
import re
import time
from collections.abc import Iterator

from .base import BackendLoadError
from .base import TtsChunk
from .base import TtsStream

# A boundary is punctuation followed by whitespace, i.e. confirmed by the
# next word (so "3." then "5" is not a sentence end). Sentence ends always
# split; clause marks only once the clause is long enough to sound natural.
_BOUNDARY = re.compile(r"([.!?]+|[,;:])[\"')\]]*(?=\s)")
MIN_CLAUSE_CHARS = 10
# The first chunk of a stream is the reply's first audio: speak it at the
# first boundary after at least FIRST_CHUNK_MIN_WORDS words, or after
# FIRST_CHUNK_WORDS confirmed words, instead of waiting for a sentence
# (which costs ~1 s of LLM tokens + synthesis). Shorter first chunks are a
# blip of audio followed by a gap.
# Default 3 (measured with Kokoro: 5 -> 3 words cut median end-of-speech ->
# first audio from 1.97 s to 1.62 s with qwen2.5:3b). The minimum at a
# boundary is capped to it.
FIRST_CHUNK_WORDS = 3
FIRST_CHUNK_MIN_WORDS = 3
# Later chunks wait for a sentence/clause, unless the audio produced so far
# is about to run out: then the complete words buffered (at least
# STARVING_MIN_WORDS) are spoken right away rather than leaving a gap.
STARVING_LEAD_S = 0.5
STARVING_MIN_WORDS = 3
_WORD = re.compile(r"\S+(?=\s)")
# Speak buffered text with no boundary yet after this much client silence.
DEFAULT_IDLE_S = 0.4
WARMUP_TEXT = "Hello there, warming up."


def chunking_config(
    prefix: str, idle_flush_s: float | None, first_words: int | None
) -> tuple[float | None, int]:
    """Resolve a chunked backend's `(idle_flush_s, first_words)`.

    Arguments left as None are read from `{prefix}_IDLE_S` and
    `{prefix}_FIRST_WORDS` (defaults `DEFAULT_IDLE_S`, `FIRST_CHUNK_WORDS`).
    An idle flush of 0 disables it (None). Bad values raise
    `BackendLoadError`, reported without a traceback.
    """
    if idle_flush_s is None:
        name = f"{prefix}_IDLE_S"
        raw = os.environ.get(name, str(DEFAULT_IDLE_S))
        try:
            idle_flush_s = float(raw)
        except ValueError:
            raise BackendLoadError(f"{name} must be a number: {raw!r}") from None
    if first_words is None:
        name = f"{prefix}_FIRST_WORDS"
        raw = os.environ.get(name, str(FIRST_CHUNK_WORDS))
        try:
            first_words = int(raw)
        except ValueError:
            raise BackendLoadError(f"{name} must be an integer: {raw!r}") from None
        if first_words < 1:
            raise BackendLoadError(f"{name} must be >= 1: {first_words}")
    elif first_words < 1:
        raise BackendLoadError(f"first_words must be >= 1: {first_words}")
    return idle_flush_s or None, first_words


class ChunkedTtsStream(TtsStream):
    def __init__(
        self,
        idle_flush_s: float | None,
        first_words: int = FIRST_CHUNK_WORDS,
        starving_cut: bool = True,
    ):
        self._first_words = first_words
        self._starving = starving_cut
        self._buffer = ""
        self._first = True
        # Wall-clock time at which the audio produced so far ends, assuming
        # playback starts when the first chunk is ready (real-time pacing).
        self._audio_until: float | None = None
        self.idle_flush_s = idle_flush_s

    def _speak(self, text: str) -> Iterator[TtsChunk]:
        raise NotImplementedError

    def _produced(self, seconds: float) -> None:
        now = time.monotonic()
        self._audio_until = max(self._audio_until or now, now) + seconds

    def push_text(self, text: str) -> Iterator[TtsChunk]:
        self._buffer += text
        if self._first:
            cut = self._first_cut()
        else:
            cut = self._sentence_cut() or self._starving_cut()
        if not cut:
            return iter(())
        text, self._buffer = self._buffer[:cut], self._buffer[cut:]
        self._first = False
        return self._speak(text)

    def finish(self) -> Iterator[TtsChunk]:
        text, self._buffer = self._buffer, ""
        if text.strip():
            self._first = False
        return self._speak(text)

    def flush_idle(self) -> Iterator[TtsChunk]:
        return self.finish()

    def _sentence_cut(self) -> int:
        cut = 0
        for m in _BOUNDARY.finditer(self._buffer):
            sentence_end = m.group(1)[0] in ".!?"
            if sentence_end or len(self._buffer[cut : m.end()].strip()) >= (
                MIN_CLAUSE_CHARS
            ):
                cut = m.end()
        return cut

    def _starving_cut(self) -> int:
        if not self._starving or self._audio_until is None:
            return 0
        if time.monotonic() < self._audio_until - STARVING_LEAD_S:
            return 0
        words = list(_WORD.finditer(self._buffer))
        return words[-1].end() if len(words) >= STARVING_MIN_WORDS else 0

    def _first_cut(self) -> int:
        words = list(_WORD.finditer(self._buffer))
        cuts = [
            m.end()
            for m in _BOUNDARY.finditer(self._buffer)
            if len(self._buffer[: m.end()].split())
            >= min(FIRST_CHUNK_MIN_WORDS, self._first_words)
        ]
        if len(words) >= self._first_words:
            cuts.append(words[self._first_words - 1].end())
        return min(cuts, default=0)
