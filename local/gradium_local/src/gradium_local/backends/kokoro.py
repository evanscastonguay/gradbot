"""Kokoro TTS Speech Backend (default TTS).

`KokoroTtsBackend` owns the Gradium-facing behaviour: Voice Mapping, text
buffering and word timings. The model sits behind a small synthesizer
interface (`synthesize(text, voice) -> Iterator[Segment]`); the real one,
`KokoroSynthesizer`, wraps the `kokoro` package (`KPipeline`, CPU) and is the
only place torch/kokoro are imported.

Config (env):
- `GRADIUM_LOCAL_KOKORO_DEVICE` (default `cpu`; MPS measured slower on M1)
- `GRADIUM_LOCAL_KOKORO_FIRST_WORDS` (default 3): first-chunk length cap
- `GRADIUM_LOCAL_KOKORO_IDLE_S` (default 0.4): speak buffered text that has
  no clause boundary yet after this much silence from the client.

Buffering: the first chunk of a stream is cut early (first boundary after
3+ words, or `FIRST_CHUNK_WORDS` words) for a fast first audio; later chunks
wait for a sentence end or a long-enough clause, unless the audio produced
so far is about to run out (then the complete words buffered are spoken).
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import tempfile
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from ..voices import DEFAULT_KOKORO_VOICE
from ..voices import kokoro_voice
from ..voices import kokoro_voices_in_use
from .base import TtsBackend
from .base import TtsChunk
from .base import TtsStream
from .base import TtsWord

log = logging.getLogger("gradium_local.kokoro")

KOKORO_RATE = 24_000
KOKORO_REPO = "hexgrad/Kokoro-82M"
# Pinned so a cached snapshot is found offline and never silently changes.
KOKORO_REVISION = "f3ff3571791e39611d31c381e3a41a3af07b4987"
KOKORO_WEIGHTS = "kokoro-v1_0.pth"
DEFAULT_IDLE_S = 0.4
WARMUP_TEXT = "Hello there, warming up."
# espeak-ng keeps its data path in a fixed 160-byte buffer and silently
# falls back to a bogus build path (then aborts) when it is longer.
ESPEAK_MAX_PATH = 160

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
# Default 3 (measured: 5 -> 3 words cut median end-of-speech -> first audio
# from 1.97 s to 1.62 s with qwen2.5:3b); `GRADIUM_LOCAL_KOKORO_FIRST_WORDS`
# overrides it. The minimum at a boundary is capped to it.
FIRST_CHUNK_WORDS = 3
FIRST_CHUNK_MIN_WORDS = 3
# Later chunks wait for a sentence/clause, unless the audio produced so far
# is about to run out: then the complete words buffered (at least
# STARVING_MIN_WORDS) are spoken right away rather than leaving a gap.
STARVING_LEAD_S = 0.5
STARVING_MIN_WORDS = 3
_WORD = re.compile(r"\S+(?=\s)")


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
    def __init__(
        self,
        synth: Synthesizer,
        voice: str,
        idle_flush_s: float | None,
        first_words: int = FIRST_CHUNK_WORDS,
    ):
        self._synth = synth
        self._first_words = first_words
        self._voice = voice
        self._buffer = ""
        self._first = True
        # Wall-clock time at which the audio produced so far ends, assuming
        # playback starts when the first chunk is ready (real-time pacing).
        self._audio_until: float | None = None
        self.idle_flush_s = idle_flush_s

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
        if self._audio_until is None:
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

    def finish(self) -> Iterator[TtsChunk]:
        text, self._buffer = self._buffer, ""
        if text.strip():
            self._first = False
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
            now = time.monotonic()
            self._audio_until = max(self._audio_until or now, now) + dur
            yield TtsChunk(
                pcm=pcm,
                sample_rate=KOKORO_RATE,
                words=_timed_words(seg_words, held, dur),
            )
            held = following


def _patterns(voices: set[str]) -> list[str]:
    return ["config.json", KOKORO_WEIGHTS, *(f"voices/{v}.pt" for v in sorted(voices))]


def _model_files(voices: set[str]) -> Path:
    """Snapshot dir holding config, weights and `voices`: cache first (no
    network), download only if something is missing (i.e. during setup)."""
    from huggingface_hub import snapshot_download

    patterns = _patterns(voices)

    def complete(root: str) -> bool:
        return all((Path(root) / p).is_file() for p in patterns)

    try:
        root = snapshot_download(
            KOKORO_REPO,
            revision=KOKORO_REVISION,
            allow_patterns=patterns,
            local_files_only=True,
        )
        if complete(root):
            return Path(root)
    except Exception:  # not cached yet
        pass
    log.info("downloading Kokoro weights (%s) ...", KOKORO_REPO)
    root = snapshot_download(
        KOKORO_REPO, revision=KOKORO_REVISION, allow_patterns=patterns
    )
    if not complete(root):
        raise RuntimeError(f"Kokoro snapshot incomplete at {root}")
    return Path(root)


def _ensure_short_espeak_data_path() -> None:
    """misaki points espeak-ng at the data bundled in `espeakng_loader`; in a
    deep checkout that path exceeds espeak's limit, so copy the data (~19 MB)
    to a short cache dir. A symlink does not help (it gets resolved)."""
    import espeakng_loader
    from phonemizer.backend.espeak.wrapper import EspeakWrapper

    src = espeakng_loader.get_data_path()
    if len(src) < ESPEAK_MAX_PATH:
        return
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    dest = cache / "gradium-local" / "espeak-ng-data"
    if not (dest / "phontab").is_file():
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(tempfile.mkdtemp(dir=dest.parent))
        shutil.copytree(src, tmp / "data")
        shutil.rmtree(dest, ignore_errors=True)
        (tmp / "data").rename(dest)
        shutil.rmtree(tmp, ignore_errors=True)
    if len(str(dest)) >= ESPEAK_MAX_PATH:
        raise RuntimeError(f"espeak-ng data path too long even in cache: {dest}")
    EspeakWrapper.set_data_path(str(dest))


class KokoroSynthesizer:
    """The real model: one `KModel` shared by one `KPipeline` per language
    prefix (`a` US, `b` GB), every mapped voice preloaded."""

    def __init__(self, voices: set[str], device: str = "cpu"):
        root = _model_files(voices)
        from kokoro import KModel  # also imports misaki.espeak (sets its path)
        from kokoro import KPipeline

        _ensure_short_espeak_data_path()
        model = KModel(
            repo_id=KOKORO_REPO,
            config=str(root / "config.json"),
            model=str(root / KOKORO_WEIGHTS),
        )
        self._model = model.to(device).eval()
        self._pipelines = {
            lang: KPipeline(lang_code=lang, repo_id=KOKORO_REPO, model=self._model)
            for lang in sorted({v[0] for v in voices})
        }
        self._voices = {v: str(root / "voices" / f"{v}.pt") for v in voices}
        for voice, path in self._voices.items():
            self._pipelines[voice[0]].load_voice(path)

    def warmup(self) -> None:
        for voice in sorted(self._voices):
            for _ in self.synthesize(WARMUP_TEXT, voice):
                pass

    def synthesize(self, text: str, voice: str) -> Iterator[Segment]:
        if voice not in self._voices:
            voice = DEFAULT_KOKORO_VOICE
        pipeline = self._pipelines[voice[0]]
        for r in pipeline(text, voice=self._voices[voice], split_pattern=None):
            if r.audio is None:
                continue
            tokens = None
            if r.tokens:
                tokens = [
                    Token(t.text, t.whitespace or "", t.start_ts, t.end_ts)
                    for t in r.tokens
                ]
            yield Segment(
                audio=r.audio.detach().cpu().numpy().astype(np.float32),
                graphemes=r.graphemes,
                tokens=tokens,
            )


class KokoroTtsBackend(TtsBackend):
    name = "kokoro"

    @classmethod
    def missing_offline(cls) -> list[str]:
        import importlib.util

        from huggingface_hub import snapshot_download

        missing = []
        patterns = _patterns(kokoro_voices_in_use())
        try:
            root = Path(
                snapshot_download(
                    KOKORO_REPO,
                    revision=KOKORO_REVISION,
                    allow_patterns=patterns,
                    local_files_only=True,
                )
            )
            absent = [p for p in patterns if not (root / p).is_file()]
        except Exception:  # nothing cached for this revision
            absent = patterns
        if absent:
            missing.append(
                f"Kokoro TTS weights not cached: {KOKORO_REPO}@{KOKORO_REVISION[:8]} "
                f"({', '.join(absent)})"
            )
        if importlib.util.find_spec("en_core_web_sm") is None:
            missing.append("spaCy model en_core_web_sm is not installed")
        return missing

    def __init__(
        self,
        synthesizer: Synthesizer | None = None,
        idle_flush_s: float | None = None,
        first_words: int | None = None,
    ):
        if synthesizer is None:
            device = os.environ.get("GRADIUM_LOCAL_KOKORO_DEVICE", "cpu")
            synthesizer = KokoroSynthesizer(kokoro_voices_in_use(), device)
        if idle_flush_s is None:
            idle_flush_s = float(
                os.environ.get("GRADIUM_LOCAL_KOKORO_IDLE_S", DEFAULT_IDLE_S)
            )
        if first_words is None:
            first_words = int(
                os.environ.get("GRADIUM_LOCAL_KOKORO_FIRST_WORDS", FIRST_CHUNK_WORDS)
            )
        if first_words < 1:
            raise ValueError(f"GRADIUM_LOCAL_KOKORO_FIRST_WORDS must be >= 1: {first_words}")
        self._synth = synthesizer
        self.idle_flush_s = idle_flush_s or None
        self.first_words = first_words

    def warmup(self) -> None:
        self._synth.warmup()

    def new_stream(self, voice_id: str | None) -> TtsStream:
        voice = kokoro_voice(voice_id)
        log.info("TTS stream: voice_id %s -> Kokoro %s", voice_id, voice)
        return KokoroTtsStream(self._synth, voice, self.idle_flush_s, self.first_words)
