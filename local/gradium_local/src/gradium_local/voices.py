"""Voice Mapping: Gradium `voice_id` -> local Kokoro voice.

The one table to edit when a demo uses a new Gradium voice. Unknown or
missing ids fall back to `DEFAULT_KOKORO_VOICE`; mapping never fails.
Kokoro voice names start with their language: `a*` American English,
`b*` British English (the backend loads one pipeline per prefix), then
`f`/`m` for female/male.

The same table is served as the voice catalog (`GET .../voices/`), so the
demos' voice pickers list exactly the voices that work offline.
"""

from __future__ import annotations

from typing import NamedTuple

DEFAULT_KOKORO_VOICE = "af_heart"


class MappedVoice(NamedTuple):
    name: str  # Gradium's name for the voice (shown in the voice picker)
    kokoro: str


# Order = catalog order; the first entry is the voice pickers' default.
VOICES: dict[str, MappedVoice] = {
    # demos/simple_chat DEFAULT_VOICE_ID
    "cLONiZ4hQ8VpQ4Sz": MappedVoice("Skyler", "af_heart"),
    # demos/fantasy_shop/game.py VOICES (English): attendant "Grumbold"
    # (Gradium: Toby) and manager "Princess Celestia" (Gradium: Pippa), as
    # set by the spec; distinct accent and timbre make the switch audible.
    "dME3IWyZBvmh1n1q": MappedVoice("Toby", "bm_george"),
    "uem82D50GRv2Dwma": MappedVoice("Pippa", "af_bella"),
}
KOKORO_VOICES: dict[str, str] = {uid: v.kokoro for uid, v in VOICES.items()}

_REGIONS = {"a": "us", "b": "gb"}
_GENDERS = {"f": "female", "m": "male"}


def kokoro_voice(voice_id: str | None) -> str:
    """The Kokoro voice for a Gradium voice id (default for None/unknown)."""
    if voice_id is None:
        return DEFAULT_KOKORO_VOICE
    return KOKORO_VOICES.get(voice_id, DEFAULT_KOKORO_VOICE)


def kokoro_voices_in_use() -> set[str]:
    """Every Kokoro voice the table can produce (preloaded at warm-up)."""
    return {DEFAULT_KOKORO_VOICE, *KOKORO_VOICES.values()}


def catalog() -> list[dict]:
    """The mapped voices in Gradium's voice-catalog shape (what the Python
    `gradium` client's `voice_get` returns); region/gender describe the
    local voice actually heard."""
    return [
        {
            "uid": uid,
            "name": v.name,
            "language": "en",
            "description": f"Local voice (Kokoro {v.kokoro})",
            "tags": [
                {"category": "region", "value": _REGIONS.get(v.kokoro[0], "us")},
                {"category": "gender", "value": _GENDERS.get(v.kokoro[1], "")},
            ],
        }
        for uid, v in VOICES.items()
    ]
