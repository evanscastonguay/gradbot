"""Regenerate the reusable STT fixture: one English utterance + 1.5 s digital silence.

    uv run python make_fixture.py
"""

import json
from pathlib import Path

from spike_lib import SAMPLE_RATE, make_fixture, read_wav

TEXT = "Hi there. Can you tell me what the weather will be like in Paris tomorrow?"
SILENCE_S = 1.5
OUT = Path(__file__).resolve().parents[1] / "gradium_local/tests/fixtures/weather_question.wav"

if __name__ == "__main__":
    make_fixture(TEXT, OUT, trailing_silence_s=SILENCE_S, voice="Samantha")
    n = len(read_wav(OUT))
    meta = {
        "text": TEXT,
        "sample_rate": SAMPLE_RATE,
        "format": "s16le mono",
        "duration_s": n / SAMPLE_RATE,
        "speech_end_s": n / SAMPLE_RATE - SILENCE_S,
        "trailing_silence_s": SILENCE_S,
        "source": "macOS `say -v Samantha`, regenerate with local/spike/make_fixture.py",
    }
    OUT.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2), OUT.stat().st_size, "bytes")
