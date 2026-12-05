"""Voice Mapping: Gradium `voice_id` -> local Kokoro voice.

The one table to edit when a demo uses a new Gradium voice. Unknown or
missing ids fall back to `DEFAULT_KOKORO_VOICE`; mapping never fails.
Kokoro voice names start with their language: `a*` American English,
`b*` British English (the backend loads one pipeline per prefix).
"""

from __future__ import annotations

DEFAULT_KOKORO_VOICE = "af_heart"

KOKORO_VOICES: dict[str, str] = {
    # demos/simple_chat DEFAULT_VOICE_ID
    "cLONiZ4hQ8VpQ4Sz": "af_heart",
    # fantasy_shop voices (ticket 06) go here.
}


def kokoro_voice(voice_id: str | None) -> str:
    """The Kokoro voice for a Gradium voice id (default for None/unknown)."""
    if voice_id is None:
        return DEFAULT_KOKORO_VOICE
    return KOKORO_VOICES.get(voice_id, DEFAULT_KOKORO_VOICE)


def kokoro_voices_in_use() -> set[str]:
    """Every Kokoro voice the table can produce (preloaded at warm-up)."""
    return {DEFAULT_KOKORO_VOICE, *KOKORO_VOICES.values()}
