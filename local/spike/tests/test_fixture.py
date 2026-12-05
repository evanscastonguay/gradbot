import wave

import numpy as np

from spike_lib import make_fixture


def test_fixture_is_24k_mono_s16le_with_trailing_silence(tmp_path):
    out = tmp_path / "utt.wav"
    make_fixture("Hello there, how are you today?", out, trailing_silence_s=1.5)

    with wave.open(str(out), "rb") as w:
        assert w.getframerate() == 24000
        assert w.getnchannels() == 1
        assert w.getsampwidth() == 2
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")

    tail = pcm[-int(1.5 * 24000):]
    assert np.all(tail == 0)
    speech = pcm[: -int(1.5 * 24000)]
    assert len(speech) > 24000 * 0.5  # at least half a second of speech
    assert np.abs(speech).max() > 1000
