"""Cerence TTS Speech Backend (Cerence Mode): Cerence cloud TTS over gRPC.

`cerence.internal.tts.v1alpha1.TTSService/Speak`, requested like the XUI
audio server does (plain text, 16 kHz PCM, early emission, word markers).
gradbot's word-by-word text is buffered by the shared `ChunkedTtsStream`
(same first-chunk/sentence rules as Kokoro); each chunk is one `Speak` call
whose audio is forwarded as it streams in.

Word timings come from Cerence's word markers: each marker gives the
word's position in the request text (`inpos`) and its first output sample
(`outpos`). A word's stop is the next word's start. Cerence marks only some
words, never a request's last one: unmarked words between two markers
share that interval evenly with the marked word before them, and the words
from the last marker on share the audio left evenly. With no markers at
all, the words are spread evenly over the call's last audio (Kokoro's
fallback).

The network wait happens outside the shared inference lock
(`uses_inference_lock = False`), so it never stalls STT.

Config (env): see `cerence_common`, plus `GRADIUM_LOCAL_CERENCE_TTS_IDLE_S`
and `GRADIUM_LOCAL_CERENCE_TTS_FIRST_WORDS` (as for Kokoro).
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from .base import BackendLoadError
from .base import TtsBackend
from .base import TtsChunk
from .base import TtsStream
from .base import TtsWord
from .cerence_common import LANGUAGE
from .cerence_common import CerenceConfig
from .cerence_common import Connection
from .cerence_common import is_transient
from .cerence_common import missing_packages
from .cerence_common import unreachable
from .chunking import WARMUP_TEXT
from .chunking import ChunkedTtsStream
from .chunking import chunking_config

log = logging.getLogger("gradium_local.cerence_tts")

RATE = 16_000
# Forward audio in pieces of at least this much (Cerence packets: ~0.1 s).
BATCH_SAMPLES = int(0.16 * RATE)
TIMEOUT_S = 8.0  # whole Speak call; a sentence chunk takes ~1-2 s
_WORD = re.compile(r"\S+")


@dataclass(frozen=True)
class Audio:
    pcm: bytes  # s16le mono at RATE


@dataclass(frozen=True)
class Marker:
    inpos: int  # character offset in the request text
    outpos: int  # first output sample of the word


class Speaker(Protocol):
    def warmup(self) -> None: ...

    def speak(self, text: str) -> Iterator[Audio | Marker]: ...


class CerenceSpeaker:
    """The real service: one `Speak` call per text, events as they arrive."""

    def __init__(self, cfg: CerenceConfig):
        from cerence.internal.tts.v1alpha1.tts_service_pb2_grpc import TTSServiceStub

        self._cfg = cfg
        self._conn = Connection(cfg.tts_host)
        self._stub_class = TTSServiceStub

    def _request(self, text: str):
        from cerence.internal.tts.v1alpha1.tts_codec_pb2 import Codec
        from cerence.internal.tts.v1alpha1.tts_request_pb2 import SpeakRequest

        req = SpeakRequest(
            input=text,
            voice=self._cfg.voice,
            language=LANGUAGE,
            style="Conversational",
            genre="polyglot",
            cid=self._cfg.tts_cid,
            type=SpeakRequest.TTSInputType.TTS_INPUT_TYPE_TEXT,
            enable_audible_segments=True,
        )
        req.codec.pcm.sample_rate = Codec.PcmCodec.SampleRate.SAMPLE_RATE_PCM_16_16K
        req.supported_features.append(
            SpeakRequest.TTSFeature.TTS_FEATURE_TTS_EARLY_EMISSION_FLAG
        )
        req.marker_types.append(SpeakRequest.TTSMarkerType.TTS_MARKER_TYPE_WORD)
        return req

    def warmup(self) -> None:
        import grpc

        try:
            for _ in self.speak(WARMUP_TEXT):
                pass
        except grpc.RpcError as e:
            raise BackendLoadError(unreachable("TTS", self._cfg.tts_host, e)) from None

    def speak(self, text: str) -> Iterator[Audio | Marker]:
        """One `Speak` call. If it fails before producing anything with a
        transient error (dead or unreachable connection), retry once on a
        new connection."""
        import grpc

        for attempt in (1, 2):
            call = None
            produced = False
            try:
                stub = self._stub_class(self._conn.get())
                call = stub.Speak(
                    self._request(text),
                    metadata=self._cfg.metadata(),
                    timeout=TIMEOUT_S,
                )
                for resp in call:
                    kind = resp.WhichOneof("element")
                    if kind == "audio" and resp.audio.data:
                        produced = True
                        yield Audio(resp.audio.data)
                    elif kind == "metadata":
                        for event in resp.metadata.event:
                            produced = True
                            yield from _markers(event.info_json)
                return
            except grpc.RpcError as e:
                self._conn.reset()
                if produced or attempt == 2 or not is_transient(e):
                    raise
                log.warning(
                    "Cerence TTS call failed (%s); retrying on a new connection",
                    e.code().name,
                )
            finally:
                if call is not None:
                    call.cancel()  # no-op when complete; stops an interrupted reply


def _markers(info_json: str) -> Iterator[Marker]:
    try:
        items = json.loads(info_json)
    except ValueError:
        return
    for item in items if isinstance(items, list) else [items]:
        if isinstance(item, dict) and item.get("type") == "word":
            yield Marker(int(item.get("inpos", 0)), int(item.get("outpos", 0)))


class CerenceTtsStream(ChunkedTtsStream):
    def __init__(self, speaker: Speaker, idle_flush_s: float | None, first_words: int):
        super().__init__(idle_flush_s, first_words)
        self._speaker = speaker

    def _speak(self, text: str) -> Iterator[TtsChunk]:
        text = text.strip()
        spans = [(m.group(), m.start(), m.end()) for m in _WORD.finditer(text)]
        if not spans:
            return
        timer = _WordTimer(spans)
        pcm: list[np.ndarray] = []
        # One full batch is held back so the call's last chunk always has
        # audio: the trailing words (Cerence sends no marker for a request's
        # last word) are timed within it, never on an empty chunk.
        held: list[np.ndarray] | None = None
        for event in self._speaker.speak(text):
            if isinstance(event, Marker):
                timer.mark(event)
                continue
            pcm.append(np.frombuffer(event.pcm, dtype="<i2"))
            if sum(len(p) for p in pcm) >= BATCH_SAMPLES:
                if held is not None:
                    yield self._chunk(timer, held, final=False)
                held, pcm = pcm, []
        if pcm:
            if held is not None:
                yield self._chunk(timer, held, final=False)
            held = pcm
        if held is not None or timer.pending():
            yield self._chunk(timer, held or [], final=True)

    def _chunk(self, timer: _WordTimer, pcm: list[np.ndarray], final: bool) -> TtsChunk:
        audio = np.concatenate(pcm) if pcm else np.zeros(0, dtype="<i2")
        words = timer.take(len(audio), final)
        self._produced(len(audio) / RATE)
        return TtsChunk(
            pcm=audio.astype(np.float32) / 32768.0, sample_rate=RATE, words=words
        )


class _WordTimer:
    """Turns word markers into per-chunk `TtsWord`s as audio is forwarded."""

    def __init__(self, spans: list[tuple[str, int, int]]):
        self._spans = spans
        self._starts: list[int | None] = [None] * len(spans)
        self._next = 0  # first word not yet given to a chunk
        self._s0 = 0  # first sample of the current chunk
        self._any_marker = False

    def pending(self) -> bool:
        return self._next < len(self._spans)

    def mark(self, marker: Marker) -> None:
        for i, (_, a, b) in enumerate(self._spans):
            if a <= marker.inpos < b:
                if self._starts[i] is None:
                    self._starts[i] = marker.outpos
                    self._any_marker = True
                    self._drop_misplaced(i)
                return

    def _drop_misplaced(self, i: int) -> None:
        """Cerence sometimes places a sentence's last word at the next
        sentence's start ("Welcome traveler! I": "traveler" and "I" share
        a position). Two words cannot start together: the earlier marker is
        the wrong one, so that word goes back to being unmarked (unless it
        was already timed)."""
        for p in range(i - 1, self._next - 1, -1):
            if self._starts[p] is not None:
                if self._starts[p] >= self._starts[i]:
                    self._starts[p] = None
                return

    def _start(self, i: int) -> int | None:
        """Word i's start. Unmarked words between two marked ones share
        that interval evenly with the word before them; before the first
        marker they inherit its start; after the last one: unknown (None)."""
        if self._starts[i] is not None:
            return self._starts[i]
        q = next(
            (j for j in range(i + 1, len(self._spans)) if self._starts[j] is not None),
            None,
        )
        if q is None:
            return None
        p = next((j for j in range(i - 1, -1, -1) if self._starts[j] is not None), None)
        if p is None:
            return self._starts[q]
        a, b = self._starts[p], self._starts[q]
        return a + (b - a) * (i - p) // (q - p)

    def take(self, n_samples: int, final: bool) -> list[TtsWord]:
        s0, s1 = self._s0, self._s0 + n_samples
        self._s0 = s1
        words: list[TtsWord] = []
        begin: float | None = None  # where the evenly split tail starts
        while self._next < len(self._spans):
            start = self._start(self._next)
            if start is None or (start >= s1 and not final):
                break
            last = self._next + 1 == len(self._spans)
            following = None if last else self._start(self._next + 1)
            start = min(max(start, s0), s1)
            if final and following is None and not last:
                # The last marked word and the unmarked words after it
                # (always at least the request's last word) share the rest.
                begin = (start - s0) / RATE
                break
            stop = s1 if following is None else min(following, s1)
            words.append(
                TtsWord(
                    self._spans[self._next][0],
                    (start - s0) / RATE,
                    (max(stop, start) - s0) / RATE,
                )
            )
            self._next += 1
        if final and self.pending():
            # No markers for the rest: spread them over this chunk's audio.
            rest = self._spans[self._next :]
            if begin is None:
                begin = words[-1].stop_s if words else 0.0
            dur = (s1 - s0) / RATE
            per = max(dur - begin, 0.0) / len(rest)
            for k, (text, _, _) in enumerate(rest):
                words.append(TtsWord(text, begin + k * per, begin + (k + 1) * per))
            self._next = len(self._spans)
            if not self._any_marker:
                log.debug("Cerence TTS returned no word markers; even split")
        return words


class CerenceTtsBackend(TtsBackend):
    name = "cerence"
    # Synthesis is a network wait, not local compute: run it unlocked.
    uses_inference_lock = False

    @classmethod
    def missing_offline(cls) -> list[str]:
        return missing_packages()

    def __init__(
        self,
        speaker: Speaker | None = None,
        idle_flush_s: float | None = None,
        first_words: int | None = None,
    ):
        self.idle_flush_s, self.first_words = chunking_config(
            "GRADIUM_LOCAL_CERENCE_TTS", idle_flush_s, first_words
        )
        if speaker is None:
            missing = missing_packages()
            if missing:
                raise BackendLoadError(missing[0])
            cfg = CerenceConfig.from_env()
            log.info("Cerence TTS: %s voice=%s", cfg.tts_host, cfg.voice)
            speaker = CerenceSpeaker(cfg)
        self._speaker = speaker

    def warmup(self) -> None:
        self._speaker.warmup()

    def new_stream(self, voice_id: str | None) -> TtsStream:
        # Voice Mapping: every Gradium voice id speaks with the one Cerence
        # voice (GRADIUM_LOCAL_CERENCE_VOICE).
        return CerenceTtsStream(self._speaker, self.idle_flush_s, self.first_words)
