import numpy as np

from spike_lib import frames, vad_verdict


def test_frames_are_80ms_float_and_last_is_zero_padded():
    pcm = np.full(1920 * 2 + 10, 16384, dtype=np.int16)
    out = list(frames(pcm))
    assert len(out) == 3
    assert all(f.shape == (1920,) and f.dtype == np.float32 for f in out)
    assert out[0][0] == 0.5
    assert out[2][9] == 0.5 and out[2][10] == 0.0


def test_vad_verdict_passes_when_low_in_speech_and_rises_within_a_second():
    # steps every 80 ms; speech ends at 0.8 s (step 10). First 2 steps are warm-up noise.
    probs = [0.9, 0.9] + [0.1] * 8 + [0.2, 0.5, 0.7, 0.85, 0.95, 0.99]
    v = vad_verdict(probs, speech_end_s=0.8, warmup_steps=2)
    assert v.max_in_speech == 0.1
    # first step > 0.8 is index 13 -> t = 14 * 0.08 = 1.12 s (end of that step) -> 0.32 s after speech end
    assert abs(v.rise_s - 0.32) < 1e-9
    assert v.passed


def test_vad_verdict_fails_when_speech_prob_too_high_or_never_rises():
    assert not vad_verdict([0.1, 0.5, 0.1, 0.9], speech_end_s=0.24).passed
    v = vad_verdict([0.1, 0.1, 0.1, 0.5, 0.6], speech_end_s=0.24)
    assert v.rise_s is None and not v.passed
