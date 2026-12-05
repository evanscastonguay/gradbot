"""Reusable helpers for the ticket-01 STT spike (fixture generation + measurements)."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
import tempfile
import wave
from pathlib import Path

import numpy as np

SAMPLE_RATE = 24000
FRAME_SIZE = 1920  # 80 ms at 24 kHz


def _write_wav(path: Path, pcm: np.ndarray) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(pcm.astype("<i2").tobytes())


def read_wav(path: Path | str) -> np.ndarray:
    """Read a 24 kHz mono s16le WAV as int16 samples."""
    with wave.open(str(path), "rb") as w:
        assert w.getframerate() == SAMPLE_RATE and w.getnchannels() == 1 and w.getsampwidth() == 2
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")


def frames(pcm: np.ndarray, size: int = FRAME_SIZE):
    """Yield float32 frames in [-1, 1) of `size` samples; the last one is zero-padded."""
    x = pcm.astype(np.float32) / 32768.0
    for i in range(0, len(x), size):
        f = x[i : i + size]
        if len(f) < size:
            f = np.pad(f, (0, size - len(f)))
        yield f


STEP_S = FRAME_SIZE / SAMPLE_RATE

SPEECH_MAX = 0.4  # gradbot barge-in threshold: must stay below while the user talks
END_OF_TURN = 0.8  # gradbot end-of-turn threshold
MAX_RISE_S = 1.0


@dataclass
class VadVerdict:
    max_in_speech: float
    rise_s: float | None  # seconds after speech end until the first step > END_OF_TURN

    @property
    def passed(self) -> bool:
        return self.max_in_speech < SPEECH_MAX and self.rise_s is not None and self.rise_s <= MAX_RISE_S


def vad_verdict(probs, speech_end_s: float, warmup_steps: int = 0, step_s: float = STEP_S) -> VadVerdict:
    """Judge a per-step inactivity-probability series against the ticket-01 bar.

    Step i covers audio [i*step_s, (i+1)*step_s). Steps fully before `speech_end_s` (after the
    first `warmup_steps`) count as speech; steps starting at/after it count as trailing silence."""
    speech = [p for i, p in enumerate(probs) if i >= warmup_steps and (i + 1) * step_s <= speech_end_s + 1e-9]
    rise = None
    for i, p in enumerate(probs):
        if i * step_s >= speech_end_s - 1e-9 and p > END_OF_TURN:
            rise = (i + 1) * step_s - speech_end_s
            break
    return VadVerdict(max_in_speech=max(speech, default=0.0), rise_s=rise)


def make_fixture(text: str, out: Path | str, trailing_silence_s: float = 1.5, voice: str | None = None) -> Path:
    """Synthesize `text` with macOS `say` to a 24 kHz mono s16le WAV, trimmed of the
    synthesizer's own trailing quiet, followed by exactly `trailing_silence_s` of zeros."""
    out = Path(out)
    with tempfile.TemporaryDirectory() as td:
        raw = Path(td) / "say.wav"
        cmd = ["say", "-o", str(raw), "--file-format=WAVE", f"--data-format=LEI16@{SAMPLE_RATE}"]
        if voice:
            cmd += ["-v", voice]
        subprocess.run(cmd + [text], check=True)
        pcm = read_wav(raw)
    loud = np.nonzero(np.abs(pcm.astype(np.int32)) > 300)[0]
    speech = pcm[: loud[-1] + 1] if len(loud) else pcm
    silence = np.zeros(int(round(trailing_silence_s * SAMPLE_RATE)), dtype=np.int16)
    _write_wav(out, np.concatenate([speech, silence]))
    return out
