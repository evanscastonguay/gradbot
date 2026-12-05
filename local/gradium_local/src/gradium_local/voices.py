"""Voice Mapping: Gradium `voice_id` -> local Kokoro / Kyutai TTS voice.

The one table to edit when a demo uses a new Gradium voice. Unknown or
missing ids fall back to `DEFAULT_KOKORO_VOICE`; mapping never fails.
Kokoro voice names start with their language: `a*` American English,
`b*` British English (the backend loads one pipeline per prefix), then
`f`/`m` for female/male. Kyutai TTS voices are paths of voice embeddings
in the `kyutai/tts-voices` repo (without the model-specific suffix); each
voice's dataset licence is noted next to it.

The same table is served as the voice catalog (`GET .../voices/`), so the
demos' voice pickers list exactly the voices that work offline.
"""

from __future__ import annotations

import os
from typing import NamedTuple

DEFAULT_KOKORO_VOICE = "af_heart"
# Cerence Mode: every Gradium voice id speaks with this one Cerence voice
# (mirrors cerence_common.VOICE; GRADIUM_LOCAL_CERENCE_VOICE overrides it).
DEFAULT_CERENCE_VOICE = "jenna_genai_polyglot"
# Kyutai's own recording used by unmute.sh (CC0): clear US female voice.
DEFAULT_KYUTAI_VOICE = "unmute-prod-website/default_voice.wav"


class MappedVoice(NamedTuple):
    name: str  # Gradium's name for the voice (shown in the voice picker)
    kokoro: str
    kyutai: str


# Order = catalog order; the first entry is the voice pickers' default.
VOICES: dict[str, MappedVoice] = {
    # demos/simple_chat DEFAULT_VOICE_ID
    "cLONiZ4hQ8VpQ4Sz": MappedVoice("Skyler", "af_heart", DEFAULT_KYUTAI_VOICE),
    # demos/fantasy_shop/game.py VOICES (English): attendant "Grumbold"
    # (Gradium: Toby) and manager "Princess Celestia" (Gradium: Pippa), as
    # set by the spec; distinct accent and timbre make the switch audible.
    # Kyutai: VCTK speakers (CC BY 4.0): p237 deep Scottish male (gruff
    # shopkeeper), p225 southern-English female (princess).
    "dME3IWyZBvmh1n1q": MappedVoice("Toby", "bm_george", "vctk/p237_023.wav"),
    "uem82D50GRv2Dwma": MappedVoice("Pippa", "af_bella", "vctk/p225_023.wav"),
}
KOKORO_VOICES: dict[str, str] = {uid: v.kokoro for uid, v in VOICES.items()}
KYUTAI_VOICES: dict[str, str] = {uid: v.kyutai for uid, v in VOICES.items()}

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


def kyutai_voice(voice_id: str | None) -> str:
    """The Kyutai TTS voice for a Gradium voice id (default for None/unknown)."""
    if voice_id is None:
        return DEFAULT_KYUTAI_VOICE
    return KYUTAI_VOICES.get(voice_id, DEFAULT_KYUTAI_VOICE)


def kyutai_voices_in_use() -> set[str]:
    """Every Kyutai TTS voice the table can produce (downloaded by setup)."""
    return {DEFAULT_KYUTAI_VOICE, *KYUTAI_VOICES.values()}


def _cerence_voice(uid: str) -> dict:
    voice = os.environ.get("GRADIUM_LOCAL_CERENCE_VOICE", DEFAULT_CERENCE_VOICE)
    return {
        "uid": uid,
        "name": "Jenna (Cerence)" if voice == DEFAULT_CERENCE_VOICE else voice,
        "language": "en",
        "description": f"Cerence cloud voice {voice}",
        "tags": [
            {"category": "region", "value": "us"},
            {"category": "gender", "value": "female"},
        ],
    }


def voice_entry(uid: str, tts: str = "kokoro") -> dict | None:
    """One voice of the catalog by uid. With Cerence TTS every mapped id
    resolves (to the Cerence voice), even those the list does not show."""
    if tts == "cerence" and uid in VOICES:
        return _cerence_voice(uid)
    return next((v for v in catalog(tts) if v["uid"] == uid), None)


def catalog(tts: str = "kokoro") -> list[dict]:
    """The mapped voices in Gradium's voice-catalog shape (what the Python
    `gradium` client's `voice_get` returns); region/gender describe the
    local voice actually heard. With Cerence TTS every id sounds the same,
    so the catalog lists just one voice (the pickers' default)."""
    if tts == "cerence":
        return [_cerence_voice(next(iter(VOICES)))]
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
