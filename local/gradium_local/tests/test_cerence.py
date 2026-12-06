"""Cerence Speech Backends with the Cerence services faked (no network).

The fakes replace only the gRPC boundary (`Speaker` / `Recognizer`); word
timing, word forwarding, the end-of-turn hold and call reopening are the
real code.
"""

import threading
import time

import grpc
import numpy as np

from gradium_local.backends import Backends
from gradium_local.backends.base import HORIZONS_S
from gradium_local.backends.base import SttStep
from gradium_local.backends.base import SttStream
from gradium_local.backends.base import SttWord
from gradium_local.backends.base import VadPrediction
from gradium_local.backends.cerence_common import IDLE_RESET_S
from gradium_local.backends.cerence_common import CerenceConfig
from gradium_local.backends.cerence_common import Connection
from gradium_local.backends.cerence_stt import HOLD_PROB
from gradium_local.backends.cerence_stt import MAX_HOLD_S
from gradium_local.backends.cerence_stt import STALL_S
from gradium_local.backends.cerence_stt import AsrResult
from gradium_local.backends.cerence_stt import AsrWord
from gradium_local.backends.cerence_stt import CerenceSttStream
from gradium_local.backends.cerence_tts import RATE
from gradium_local.backends.cerence_tts import Audio
from gradium_local.backends.cerence_tts import CerenceSpeaker
from gradium_local.backends.cerence_tts import CerenceTtsBackend
from gradium_local.backends.cerence_tts import Marker
from gradium_local.backends.stub import StubSttBackend
from gradium_local.voices import VOICES
from gradium_local.voices import catalog
from gradium_local.voices import voice_entry

FRAME = 1920
SR = 24_000


def _audio(seconds: float) -> Audio:
    return Audio(b"\0\0" * int(seconds * RATE))


# --------------------------------------------------------------------------
# TTS
# --------------------------------------------------------------------------


class FakeSpeaker:
    def __init__(self, script):
        self.script = script  # text -> list of events
        self.texts: list[str] = []

    def warmup(self) -> None:
        pass

    def speak(self, text):
        self.texts.append(text)
        yield from self.script(text)


def _speak_all(backend: CerenceTtsBackend, text: str):
    stream = backend.new_stream("any-voice")
    return [*stream.push_text(text), *stream.finish()]


def test_tts_word_timings_follow_markers():
    def script(text):
        # "Hello there." : Hello at 0, there. at 0.3 s; audio 0.3 s + 0.3 s.
        yield Marker(0, 0)
        yield _audio(0.3)
        yield Marker(text.index("there"), int(0.3 * RATE))
        yield _audio(0.3)

    backend = CerenceTtsBackend(FakeSpeaker(script), idle_flush_s=0, first_words=5)
    chunks = _speak_all(backend, "Hello there.")
    assert [round(len(c.pcm) / c.sample_rate, 2) for c in chunks] == [0.3, 0.3]
    assert [(w.text, w.start_s, w.stop_s) for w in chunks[0].words] == [
        ("Hello", 0.0, 0.3)
    ]
    assert [(w.text, w.start_s, w.stop_s) for w in chunks[1].words] == [
        ("there.", 0.0, 0.3)
    ]


def test_tts_without_markers_spreads_words_evenly():
    backend = CerenceTtsBackend(
        FakeSpeaker(lambda text: iter([_audio(0.2)])), idle_flush_s=0, first_words=5
    )
    (chunk,) = _speak_all(backend, "one two")
    assert [(w.text, round(w.start_s, 2), round(w.stop_s, 2)) for w in chunk.words] == [
        ("one", 0.0, 0.1),
        ("two", 0.1, 0.2),
    ]


def test_tts_unmarked_word_shares_the_interval_between_markers():
    def script(text):
        yield Marker(0, 0)
        yield Marker(text.index("c"), int(0.2 * RATE))  # no marker for "b"
        yield _audio(0.4)

    backend = CerenceTtsBackend(FakeSpeaker(script), idle_flush_s=0, first_words=5)
    (chunk,) = _speak_all(backend, "a b c")
    assert [(w.text, round(w.start_s, 2), round(w.stop_s, 2)) for w in chunk.words] == [
        ("a", 0.0, 0.1),
        ("b", 0.1, 0.2),
        ("c", 0.2, 0.4),
    ]


def test_tts_runs_outside_the_inference_lock():
    """A Cerence call is a network wait: it must not need the STT lock."""
    tts = CerenceTtsBackend(
        FakeSpeaker(lambda text: iter([_audio(0.3)])), idle_flush_s=0, first_words=5
    )
    assert tts.uses_inference_lock is False
    backends = Backends(stt=StubSttBackend(), tts=tts)
    with backends.lock:  # STT busy: a locked TTS call would deadlock here
        done = threading.Event()
        threading.Thread(target=lambda: (_speak_all(tts, "hi"), done.set())).start()
        assert done.wait(2)


def test_catalog_lists_one_cerence_voice_and_resolves_every_mapped_id():
    voices = catalog("cerence")
    assert len(voices) == 1 and "Cerence" in voices[0]["name"]
    for uid in VOICES:
        assert voice_entry(uid, "cerence")["uid"] == uid
    assert voice_entry("unknown", "cerence") is None
    assert len(catalog("kokoro")) == len(VOICES)


# --------------------------------------------------------------------------
# STT
# --------------------------------------------------------------------------


class FakeInner(SttStream):
    """Kyutai stand-in: scripted words per step, fixed probability."""

    def __init__(self, words_at=(), prob=0.95):
        # step index -> the word's start_s (a set means start_s 0.0)
        self.words_at = (
            dict(words_at)
            if isinstance(words_at, dict)
            else dict.fromkeys(words_at, 0.0)
        )
        self.prob = prob
        self.idx = 0
        self.closed = False

    def step(self, frame):
        idx, self.idx = self.idx, self.idx + 1
        words = [SttWord("kyutai", self.words_at[idx])] if idx in self.words_at else []
        return SttStep(
            vad=[VadPrediction(h, self.prob) for h in HORIZONS_S], words=words
        )

    def close(self):
        self.closed = True


class FakeRecognizer:
    """Each call: after reading N chunks, yield the scripted result."""

    def __init__(self, *calls):
        self.calls = list(calls)  # per call: list of (after_chunks, AsrResult)
        self.opened = 0

    def warmup(self):
        pass

    def reset(self):
        self.resets = getattr(self, "resets", 0) + 1

    def recognize(self, audio, on_call=None):
        script = self.calls[self.opened] if self.opened < len(self.calls) else []
        self.opened += 1
        chunks = iter(audio)
        read = 0
        for after, result in script:
            while read < after:
                next(chunks)
                read += 1
            yield result
        if not script:  # last call: keep consuming until the stream closes
            for _ in chunks:
                pass


def _w(text, start, end):
    return AsrWord(text, start, end)


def _run(stream, n, until=None, timeout=2.0):
    """Step n silent frames, then keep stepping until `until(words)`."""
    words, steps = [], []
    frame = np.zeros(FRAME, np.float32)
    for _ in range(n):
        s = stream.step(frame)
        words += s.words
        steps.append(s)
    deadline = time.monotonic() + timeout
    while until is not None and not until(words) and time.monotonic() < deadline:
        time.sleep(0.01)
        s = stream.step(frame)
        words += s.words
        steps.append(s)
    return words, steps


def test_partials_forward_only_the_first_word_and_the_final_the_rest():
    rec = FakeRecognizer(
        [
            (2, AsrResult("partial", (_w("hello", 0.0, 0.3),))),
            (
                3,
                AsrResult(
                    "partial", (_w("Hello", 0.0, 0.3), _w("I\\pronoun", 0.4, 0.5))
                ),
            ),
            (
                4,
                AsrResult(
                    "final",
                    # Final re-times words and inserts "a": no duplicates.
                    (
                        _w("hello", 0.0, 0.35),
                        _w("i", 0.35, 0.5),
                        _w("buy", 0.5, 0.7),
                        _w("a", 0.7, 0.8),
                        _w("sword", 0.8, 1.2),
                    ),
                ),
            ),
        ]
    )
    stream = CerenceSttStream(FakeInner(), rec, SR, FRAME)
    words, _ = _run(stream, 6, until=lambda w: len(w) >= 5)
    stream.close()
    # "hello" from the first partial (fast barge-in); the rest from the
    # final, skipping its first word (already forwarded); "I\\pronoun" from
    # the second partial is never forwarded.
    assert [w.text for w in words] == ["hello", "i", "buy", "a", "sword"]
    assert [w.start_s for w in words] == [0.0, 0.35, 0.5, 0.7, 0.8]


def test_word_times_are_offset_by_the_calls_first_audio():
    rec = FakeRecognizer(
        [(1, AsrResult("done"))],
        [(1, AsrResult("final", (_w("again", 0.1, 0.4),)))],
    )
    stream = CerenceSttStream(FakeInner(), rec, SR, FRAME)
    words, _ = _run(stream, 4, until=lambda w: w)
    stream.close()
    assert rec.opened >= 2
    # The second call started at the 2nd frame (t = 0.08 s).
    assert [(w.text, w.start_s) for w in words] == [("again", 0.18)]


class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


def test_end_of_turn_is_held_until_cerence_finalizes():
    gate = threading.Event()

    class GatedRecognizer(FakeRecognizer):
        def recognize(self, audio, on_call=None):
            chunks = iter(audio)
            next(chunks)
            gate.wait(2)
            yield AsrResult("final", (_w("yes", 0.0, 0.3),))
            for _ in chunks:
                pass

    clock = Clock()
    inner = FakeInner(words_at={0}, prob=0.95)
    stream = CerenceSttStream(inner, GatedRecognizer(), SR, FRAME, clock=clock)
    _, steps = _run(stream, 3)
    # Kyutai heard speech, Cerence has not finalized: held below end of turn.
    assert steps[-1].vad[2].inactivity_prob == HOLD_PROB
    gate.set()
    words, steps = _run(stream, 1, until=lambda w: w)
    _, steps = _run(stream, 1)
    stream.close()
    assert [w.text for w in words] == ["yes"]
    assert steps[-1].vad[2].inactivity_prob == 0.95


def test_end_of_turn_hold_expires():
    clock = Clock()
    stream = CerenceSttStream(
        FakeInner(words_at={0}, prob=0.95), FakeRecognizer(), SR, FRAME, clock=clock
    )
    _, steps = _run(stream, 2)
    assert steps[-1].vad[2].inactivity_prob == HOLD_PROB
    clock.t += MAX_HOLD_S + 0.1
    _, steps = _run(stream, 1)
    stream.close()
    assert steps[-1].vad[2].inactivity_prob == 0.95


def test_speech_probabilities_below_the_hold_are_untouched():
    stream = CerenceSttStream(
        FakeInner(words_at={0}, prob=0.1), FakeRecognizer(), SR, FRAME
    )
    _, steps = _run(stream, 2)
    stream.close()
    assert steps[-1].vad[2].inactivity_prob == 0.1


def test_late_kyutai_words_for_finalized_audio_do_not_hold_end_of_turn():
    gate = threading.Event()

    class FinalAfterSixChunks(FakeRecognizer):
        def recognize(self, audio, on_call=None):
            chunks = iter(audio)
            for _ in range(6):  # audio up to 0.48 s
                next(chunks)
            yield AsrResult("final", (_w("yes", 0.0, 0.3),))
            gate.set()
            for _ in chunks:
                pass

    # Kyutai's words lag: at step 8 it reports a word that started at 0.2 s
    # (finalized by Cerence), at step 12 one at 0.9 s (new speech).
    inner = FakeInner(words_at={8: 0.2, 12: 0.9}, prob=0.95)
    stream = CerenceSttStream(inner, FinalAfterSixChunks(), SR, FRAME)
    _run(stream, 6)
    assert gate.wait(2)
    _, steps = _run(stream, 4)  # steps 6..9
    assert steps[-1].vad[2].inactivity_prob == 0.95
    _, steps = _run(stream, 4)  # steps 10..13
    stream.close()
    assert steps[-1].vad[2].inactivity_prob == HOLD_PROB


def test_tts_words_after_the_last_marker_share_the_rest_evenly():
    def script(text):
        # Cerence never marks a request's last word.
        yield Marker(0, 0)
        yield Marker(text.index("sale"), int(0.2 * RATE))
        yield _audio(0.6)

    backend = CerenceTtsBackend(FakeSpeaker(script), idle_flush_s=0, first_words=5)
    (chunk,) = _speak_all(backend, "for sale today.")
    assert [(w.text, round(w.start_s, 2), round(w.stop_s, 2)) for w in chunk.words] == [
        ("for", 0.0, 0.2),
        ("sale", 0.2, 0.4),
        ("today.", 0.4, 0.6),
    ]


def test_tts_last_chunk_always_carries_audio():
    def script(text):
        yield Marker(0, 0)
        for _ in range(3):
            yield _audio(0.2)  # each a full batch

    backend = CerenceTtsBackend(FakeSpeaker(script), idle_flush_s=0, first_words=5)
    chunks = _speak_all(backend, "one two")
    assert all(len(c.pcm) for c in chunks)
    assert [w.text for c in chunks for w in c.words] == ["one", "two"]


def test_tts_marker_shared_with_the_next_word_is_ignored():
    def script(text):
        # Measured: "traveler" and "I" both at the end of "Welcome traveler!".
        yield Marker(0, 0)
        yield Marker(text.index("traveler"), int(0.4 * RATE))
        yield Marker(text.index("I"), int(0.4 * RATE))
        yield _audio(0.6)

    backend = CerenceTtsBackend(FakeSpeaker(script), idle_flush_s=0, first_words=5)
    (chunk,) = _speak_all(backend, "Welcome traveler! I")
    assert [(w.text, round(w.start_s, 2), round(w.stop_s, 2)) for w in chunk.words] == [
        ("Welcome", 0.0, 0.2),
        ("traveler!", 0.2, 0.4),
        ("I", 0.4, 0.6),
    ]


# --------------------------------------------------------------------------
# Resilience: dead or dropped connections (the VPN drops idle connections)
# --------------------------------------------------------------------------


def test_asr_call_silent_while_speech_is_heard_is_reopened():
    cancelled = threading.Event()

    class SilentRecognizer(FakeRecognizer):
        """First call never answers (dead connection) until cancelled."""

        def recognize(self, audio, on_call=None):
            self.opened += 1
            if self.opened == 1:
                on_call(cancelled.set)
                chunks = iter(audio)
                while not cancelled.is_set():
                    next(chunks)
                raise RuntimeError("cancelled")
            yield AsrResult("final", (_w("hello", 0.0, 0.3),))
            for _ in audio:
                pass

    clock = Clock()
    rec = SilentRecognizer()
    stream = CerenceSttStream(
        FakeInner(words_at={0: 0.0, 1: 0.1}, prob=0.1), rec, SR, FRAME, clock=clock
    )
    _run(stream, 2)
    assert not cancelled.is_set()
    clock.t += STALL_S + 0.1
    words, _ = _run(stream, 1, until=lambda w: w)
    stream.close()
    assert cancelled.is_set()
    assert rec.resets == 1 and rec.opened == 2
    assert [w.text for w in words] == ["hello"]


class _Transient(grpc.RpcError):
    def code(self):
        return grpc.StatusCode.UNAVAILABLE


def _speaker(stub_class):
    speaker = CerenceSpeaker(CerenceConfig.from_env())
    speaker._stub_class = stub_class
    speaker._conn = Connection("unused", clock=Clock())
    speaker._conn.get = lambda: None  # no real channel
    return speaker


class _Resp:
    def __init__(self, data):
        self.audio = type("A", (), {"data": data})()

    def WhichOneof(self, _):
        return "audio"


def test_tts_retries_once_on_a_new_connection_before_any_audio():
    attempts = []

    class Stub:
        def __init__(self, channel):
            pass

        def Speak(self, request, metadata, timeout):
            attempts.append(1)
            if len(attempts) == 1:
                raise _Transient()
            call = iter([_Resp(b"\0\0" * 160)])
            return type(
                "Call", (), {"__iter__": lambda s: call, "cancel": lambda s: None}
            )()

    events = list(_speaker(Stub).speak("hi"))
    assert len(attempts) == 2
    assert [type(e).__name__ for e in events] == ["Audio"]


def test_tts_does_not_retry_after_audio_was_produced():
    class Stub:
        def __init__(self, channel):
            pass

        def Speak(self, request, metadata, timeout):
            def gen():
                yield _Resp(b"\0\0" * 160)
                raise _Transient()

            it = gen()
            return type(
                "Call", (), {"__iter__": lambda s: it, "cancel": lambda s: None}
            )()

    speaker = _speaker(Stub)
    got = []
    try:
        for e in speaker.speak("hi"):
            got.append(e)
    except grpc.RpcError:
        pass
    else:
        raise AssertionError("expected the error to propagate")
    assert len(got) == 1


def test_connection_is_renewed_after_idle_time(monkeypatch):
    from gradium_local.backends import cerence_common

    made = []
    monkeypatch.setattr(
        cerence_common, "secure_channel", lambda h: made.append(h) or object()
    )
    clock = Clock()
    conn = Connection("h", clock=clock)
    first = conn.get()
    clock.t += IDLE_RESET_S - 1
    assert conn.get() is first
    clock.t += IDLE_RESET_S + 1
    assert conn.get() is not first
    conn.reset()
    conn.get()
    assert len(made) == 3


class NeverAnswers(FakeRecognizer):
    def __init__(self):
        super().__init__()
        self.cancelled = threading.Event()

    def recognize(self, audio, on_call=None):
        self.opened += 1
        on_call(self.cancelled.set)
        for _ in audio:
            if self.cancelled.is_set():
                raise RuntimeError("cancelled")
        return
        yield


def test_a_single_stray_kyutai_word_does_not_reopen_the_call():
    clock = Clock()
    rec = NeverAnswers()
    stream = CerenceSttStream(
        FakeInner(words_at={0: 0.0}, prob=0.95), rec, SR, FRAME, clock=clock
    )
    _run(stream, 2)
    clock.t += STALL_S + 1
    _run(stream, 2)
    stream.close()
    assert rec.opened == 1 and not getattr(rec, "resets", 0)


def test_late_kyutai_words_for_finalized_audio_do_not_reopen_the_call():
    finalized = threading.Event()

    class FinalThenSilent(NeverAnswers):
        def recognize(self, audio, on_call=None):
            self.opened += 1
            on_call(self.cancelled.set)
            chunks = iter(audio)
            for _ in range(6):  # audio up to 0.48 s
                next(chunks)
            yield AsrResult("final", (_w("hi", 0.0, 0.3),))
            finalized.set()
            for _ in chunks:
                if self.cancelled.is_set():
                    raise RuntimeError("cancelled")

    clock = Clock()
    rec = FinalThenSilent()
    # After the final, Kyutai reports two words for audio before 0.48 s.
    inner = FakeInner(words_at={8: 0.1, 9: 0.3}, prob=0.95)
    stream = CerenceSttStream(inner, rec, SR, FRAME, clock=clock)
    _run(stream, 6)
    assert finalized.wait(2)
    _run(stream, 4)
    clock.t += STALL_S + 1
    _run(stream, 2)
    stream.close()
    # No stall-triggered reopen (close() itself cancels without a reset).
    assert rec.opened == 1 and not getattr(rec, "resets", 0)
