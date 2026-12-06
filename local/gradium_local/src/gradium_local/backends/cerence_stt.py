"""Cerence ASR Speech Backend (Cerence Mode): words from Cerence cloud ASR,
inactivity probability from local Kyutai STT.

gradbot's turn-taking needs two signals (see CONTEXT.md): words as soon as
they are heard (barge-in, end-of-turn eligibility) and an inactivity
probability every 80 ms (end of turn). Cerence ASR gives words but no
per-frame probability, so this backend runs two engines on the same audio:

- **Words**: `cerence.internal.asr.v1alpha5.SpeechService/StreamingRecognize`,
  configured like the XUI audio server (16 kHz LINEAR16, `nav` datapack,
  250 ms utterance detection, unstable word streaming). A background thread
  streams every frame to it and reopens a call whenever one ends.
- **Inactivity probability**: the Kyutai STT stream, whose own words are
  only used as "speech was heard" evidence (never forwarded).

Words: Cerence marks every partial word unstable and often revises them
("sword and a shield" streams as "stored on the Shield"), so partials only
serve barge-in: the first word of each utterance is forwarded as soon as a
partial has one (gradbot interrupts on any word while the bot speaks). The
rest of the utterance comes from Cerence's final, skipping as many words as
were already forwarded. End of turn waits for the final anyway (below), so
the turn text is the final's, except possibly its first word.

End-of-turn hold: Cerence trails the audio by ~1 s, so Kyutai may declare
end of turn before Cerence has delivered the last words (they would then
spill into the next turn and look like a barge-in). Speech evidence (Kyutai
words, Cerence partial words) is tracked in stream time; while some lies
beyond the audio Cerence has finalized (its last final / nomatch covers all
audio it had received), the probability is capped at `HOLD_PROB` (between
the barge-in and end-of-turn thresholds), for at most `MAX_HOLD_S` of wall
time after the newest evidence.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from collections import deque
from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from .base import BackendLoadError
from .base import SttBackend
from .base import SttStep
from .base import SttStream
from .base import SttWord
from .base import VadPrediction
from .cerence_common import CerenceConfig
from .cerence_common import Connection
from .cerence_common import missing_packages
from .cerence_common import unreachable

log = logging.getLogger("gradium_local.cerence_stt")

ASR_RATE = 16_000
# Above gradbot's barge-in threshold (0.4), below end of turn (0.8).
HOLD_PROB = 0.5
MAX_HOLD_S = 2.0
RETRY_S = 0.5
# Kyutai heard speech but Cerence answered nothing for this long: the call
# is presumed dead (connection dropped silently); cancel it and reopen on a
# new connection. Cerence normally answers within ~1 s.
STALL_S = 4.0
# ...counting only Kyutai words for audio Cerence has not finalized (Kyutai
# reports words late, often after Cerence's final for the same audio), and
# at least this many (Kyutai sometimes reports a stray word in silence).
STALL_MIN_WORDS = 2
WARMUP_TIMEOUT_S = 10.0


@dataclass(frozen=True)
class AsrWord:
    text: str
    start_s: float  # relative to the start of its Cerence call
    end_s: float


@dataclass(frozen=True)
class AsrResult:
    kind: str  # "partial" | "final" | "nomatch" | "done"
    words: tuple[AsrWord, ...] = ()


class Recognizer(Protocol):
    def warmup(self) -> None: ...

    def recognize(
        self, audio: Iterable[bytes], on_call: Callable[[Callable], None] | None = None
    ) -> Iterator[AsrResult]:
        """One Cerence call: stream s16le 16 kHz chunks, yield results.
        `on_call` receives a function that cancels the call."""
        ...

    def reset(self) -> None:
        """Use a new connection for the next call."""
        ...


class CerenceRecognizer:
    def __init__(self, cfg: CerenceConfig):
        from cerence.internal.asr.v1alpha5.asr_pb2_grpc import SpeechServiceStub

        self._cfg = cfg
        self._conn = Connection(cfg.asr_host)
        self._stub_class = SpeechServiceStub

    def reset(self) -> None:
        self._conn.reset()

    def _config_request(self):
        from cerence.internal.asr.v1alpha5.asr_pb2 import StreamingRecognizeRequest
        from google.protobuf.json_format import ParseDict

        # The XUI audio server's `asrrequesttemplate` (eng-USA, no inline LMA).
        template = {
            "streaming_config": {
                "config": {
                    "encoding": "AUDIO_ENCODING_LINEAR16",
                    "sample_rate": "AUDIO_SAMPLE_RATE_RATE_16000_HZ",
                    "recognition_cid": {"configuration_id": self._cfg.asr_cid},
                    "max_alternatives": 1,
                    "enable_automatic_punctuation": False,
                    "recognition_datapack_parameters": {
                        "config_names": ["nav"],
                        "active_domain": "default",
                    },
                },
                "utterance_detection_config": {
                    "enabled": {
                        "utterance_detection_duration": (
                            "UTTERANCE_DETECTION_DURATION_AVERAGE"
                        ),
                        "utterance_detection_duration_custom_value": 250,
                    }
                },
                "word_streaming_config": {
                    "enabled": {
                        "word_streaming_stability": (
                            "WORD_STREAMING_STABILITY_STREAMING_UNSTABLE"
                        )
                    }
                },
            }
        }
        return ParseDict(template, StreamingRecognizeRequest())

    def warmup(self) -> None:
        import grpc

        silence = [b"\0" * 2560] * 6  # 0.48 s
        try:
            for _ in self.recognize(silence, timeout=WARMUP_TIMEOUT_S):
                pass
        except grpc.RpcError as e:
            raise BackendLoadError(unreachable("ASR", self._cfg.asr_host, e)) from None

    def recognize(
        self,
        audio: Iterable[bytes],
        on_call: Callable[[Callable], None] | None = None,
        timeout: float | None = None,
    ) -> Iterator[AsrResult]:
        from cerence.internal.asr.v1alpha5.asr_pb2 import StreamingRecognizeRequest

        def requests():
            yield self._config_request()
            for pcm in audio:
                yield StreamingRecognizeRequest(audio_content=pcm)

        stub = self._stub_class(self._conn.get())
        call = stub.StreamingRecognize(
            requests(), metadata=self._cfg.metadata(), timeout=timeout
        )
        if on_call is not None:
            on_call(call.cancel)
        try:
            for resp in call:
                results = resp.response.results
                kind = results.WhichOneof("speech_recognition_result_union")
                if kind in ("intermediate_alternatives", "final_alternatives"):
                    alts = getattr(results, kind).alternatives.alternatives
                    words = alts[0].pre_formatted_tokens.words if alts else []
                    yield AsrResult(
                        "partial" if kind.startswith("intermediate") else "final",
                        tuple(
                            AsrWord(
                                w.literal,
                                w.start_time.ToMilliseconds() / 1000,
                                w.end_time.ToMilliseconds() / 1000,
                            )
                            for w in words
                        ),
                    )
                elif kind in ("nomatch", "done"):
                    yield AsrResult(kind)
        finally:
            call.cancel()


def _clean(literal: str) -> str:
    """Cerence tags some words ("I\\pronoun"): keep the spoken form."""
    return literal.split("\\", 1)[0].strip()


def _to_asr_pcm(frame: np.ndarray, rate: int) -> bytes:
    frame = np.asarray(frame, dtype=np.float32).reshape(-1)
    if rate != ASR_RATE and len(frame):
        n_out = int(round(len(frame) * ASR_RATE / rate))
        x = np.arange(n_out) * (rate / ASR_RATE)
        frame = np.interp(x, np.arange(len(frame)), frame)
    return (np.clip(frame, -1.0, 1.0) * 32767).astype("<i2").tobytes()


class CerenceSttStream(SttStream):
    def __init__(
        self,
        inner: SttStream,
        recognizer: Recognizer,
        sample_rate: int,
        frame_size: int,
        clock=time.monotonic,
    ):
        self._inner = inner
        self._rec = recognizer
        self._rate = sample_rate
        self._frame_s = frame_size / sample_rate
        self._clock = clock
        self._audio: queue.Queue[tuple[float, bytes] | None] = queue.Queue()
        self._words: deque[SttWord] = deque()
        self._lock = threading.Lock()
        self._sent_in_utterance = 0  # words forwarded since the last final
        # Stream time up to which speech was heard / Cerence has finalized.
        self._heard_until = -1.0
        self._heard_wall = 0.0
        self._final_until = -1.0
        self._consumed = 0.0  # stream time of the audio sent to Cerence
        self._cancel_call: Callable | None = None  # cancels the current call
        self._unanswered_since: float | None = None  # speech, no Cerence reply
        self._unanswered_words = 0
        self._idx = 0
        self._closed = threading.Event()
        self._thread = threading.Thread(
            target=self._run, name="cerence-asr", daemon=True
        )
        self._thread.start()

    # -- gradbot side (called once per 80 ms frame) -------------------------

    def step(self, frame: np.ndarray) -> SttStep:
        t = self._idx * self._frame_s
        self._idx += 1
        inner = self._inner.step(frame)
        self._audio.put((t, _to_asr_pcm(frame, self._rate)))
        for w in inner.words:
            self._heard(w.start_s)
        with self._lock:
            final_until = self._final_until
        self._check_stall(sum(w.start_s > final_until for w in inner.words))
        words = []
        while self._words:
            words.append(self._words.popleft())
        vad = inner.vad
        if self._holding():
            vad = [
                VadPrediction(v.horizon_s, min(v.inactivity_prob, HOLD_PROB))
                for v in vad
            ]
        return SttStep(vad=vad, words=words)

    def close(self) -> None:
        self._closed.set()
        self._audio.put(None)
        self._inner.close()
        with self._lock:
            cancel = self._cancel_call
        if cancel is not None:
            cancel()  # do not leave a call open on a dead connection

    def _check_stall(self, new_words: int) -> None:
        with self._lock:
            now = self._clock()
            if new_words and self._unanswered_since is None:
                self._unanswered_since = now
            self._unanswered_words += new_words
            stalled = (
                self._unanswered_since is not None
                and self._unanswered_words >= STALL_MIN_WORDS
                and now - self._unanswered_since > STALL_S
            )
            if stalled:
                self._unanswered_since = None
                self._unanswered_words = 0
            cancel = self._cancel_call if stalled else None
        if cancel is not None:
            log.warning(
                "Cerence ASR silent for %.0f s while speech was heard; "
                "reopening on a new connection",
                STALL_S,
            )
            cancel()

    def _heard(self, stream_t: float) -> None:
        with self._lock:
            if stream_t > self._heard_until:
                self._heard_until = stream_t
                self._heard_wall = self._clock()

    def _holding(self) -> bool:
        with self._lock:
            if self._heard_until <= self._final_until:
                return False
            return self._clock() - self._heard_wall < MAX_HOLD_S

    # -- Cerence side (background thread) -----------------------------------

    def _run(self) -> None:
        while not self._closed.is_set():
            offset: list[float] = []  # stream time of this call's first audio
            try:
                for result in self._rec.recognize(
                    self._call_audio(offset), on_call=self._set_cancel
                ):
                    self._on_result(result, offset[0] if offset else 0.0)
            except Exception as e:  # network blip or stall: new connection
                if self._closed.is_set():
                    return
                code = getattr(e, "code", lambda: None)()
                log.warning(
                    "Cerence ASR call ended (%s); reopening",
                    code.name if code is not None else e,
                )
                self._rec.reset()
                self._closed.wait(RETRY_S)

    def _set_cancel(self, cancel: Callable) -> None:
        with self._lock:
            self._cancel_call = cancel

    def _call_audio(self, offset: list[float]) -> Iterator[bytes]:
        while not self._closed.is_set():
            try:
                item = self._audio.get(timeout=0.1)
            except queue.Empty:
                continue
            if item is None:
                return
            t, pcm = item
            if not offset:
                offset.append(t)
            self._consumed = t + self._frame_s
            yield pcm

    def _on_result(self, result: AsrResult, offset: float) -> None:
        with self._lock:
            self._unanswered_since = None
            self._unanswered_words = 0
        if result.kind == "partial":
            if result.words:
                self._heard(offset + result.words[-1].start_s)
            if not self._sent_in_utterance:
                self._forward(result.words[:1], offset)
        elif result.kind == "final":
            self._forward(result.words[self._sent_in_utterance :], offset)
        if result.kind in ("final", "nomatch", "done"):
            self._sent_in_utterance = 0
            with self._lock:
                self._final_until = max(self._final_until, self._consumed)

    def _forward(self, words: Iterable[AsrWord], offset: float) -> None:
        for w in words:
            text = _clean(w.text)
            if text:
                self._words.append(SttWord(text, round(offset + w.start_s, 3)))
                self._sent_in_utterance += 1


class CerenceSttBackend(SttBackend):
    name = "cerence"
    sample_rate = 24_000
    frame_size = 1920

    @classmethod
    def missing_offline(cls) -> list[str]:
        from .kyutai_stt import KyutaiSttBackend

        return [*missing_packages(), *KyutaiSttBackend.missing_offline()]

    def __init__(
        self,
        inner: SttBackend | None = None,
        recognizer: Recognizer | None = None,
    ):
        if recognizer is None:
            missing = missing_packages()
            if missing:
                raise BackendLoadError(missing[0])
            cfg = CerenceConfig.from_env()
            log.info("Cerence ASR: %s cid=%s", cfg.asr_host, cfg.asr_cid)
            recognizer = CerenceRecognizer(cfg)
        if inner is None:
            from .kyutai_stt import KyutaiSttBackend

            inner = KyutaiSttBackend()
        self._inner = inner
        self._rec = recognizer
        self.delay_in_frames = inner.delay_in_frames

    def warmup(self) -> None:
        self._inner.warmup()
        self._rec.warmup()

    def new_stream(self, language: str) -> CerenceSttStream:
        return CerenceSttStream(
            self._inner.new_stream(language),
            self._rec,
            self.sample_rate,
            self.frame_size,
        )
