"""Local Mode constants and the environment every started process gets."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path

LOCAL = Path(__file__).resolve().parents[3]  # <repo>/local
REPO = LOCAL.parent
DEMOS_DIR = REPO / "demos"
GRADIUM_DIR = LOCAL / "gradium_local"
LOGS_DIR = LOCAL / "logs"
CARGO_TARGET_DIR = LOCAL / ".cache" / "cargo-target"

HOST = "127.0.0.1"
OLLAMA_PORT = 11434
# Overridable so a second (developer) stack can run beside a live demo.
GRADIUM_PORT = int(os.environ.get("LOCAL_GRADIUM_PORT") or 8765)
LAUNCHER_PORT = int(os.environ.get("LOCAL_LAUNCHER_PORT") or 8000)
# gradbot -> LLM shim -> Ollama (shim re-chunks streamed text at word ends).
LLM_SHIM_PORT = int(os.environ.get("LOCAL_LLM_SHIM_PORT") or 11435)

OLLAMA_URL = f"http://{HOST}:{OLLAMA_PORT}"
GRADIUM_URL = f"http://{HOST}:{GRADIUM_PORT}"
LAUNCHER_URL = f"http://{HOST}:{LAUNCHER_PORT}"
LLM_SHIM_URL = f"http://{HOST}:{LLM_SHIM_PORT}"

DEFAULT_LLM = "qwen2.5:3b"
FALLBACK_LLM = "qwen3:8b"
DEMOS = ("simple_chat", "fantasy_shop")

# TTS Speech Backend: Kokoro by default; `LOCAL_TTS=kyutai` opts in to
# Kyutai TTS (setup then also downloads its ~4 GB of weights and voices).
# Mirrors gradium_local.backends.DEFAULT_TTS: localmode is stdlib-only (it
# runs before gradium_local is installed), so it cannot import it.
DEFAULT_TTS = "kokoro"


DEFAULT_STT = "kyutai"
# Cerence Mode: `LOCAL_SPEECH=cerence` selects Cerence cloud ASR and TTS
# (Speech Backends named "cerence"); LOCAL_STT / LOCAL_TTS still win, so
# either one can be mixed with a local backend. Needs the Cerence VPN and
# the `cerence` extra (setup installs it when Cerence is selected).
CERENCE = "cerence"


def selected_tts(environ: Mapping[str, str]) -> str:
    return (
        environ.get("LOCAL_TTS")
        or environ.get("GRADIUM_LOCAL_TTS")
        or environ.get("LOCAL_SPEECH")
        or DEFAULT_TTS
    )


def selected_stt(environ: Mapping[str, str]) -> str:
    return (
        environ.get("LOCAL_STT")
        or environ.get("GRADIUM_LOCAL_STT")
        or environ.get("LOCAL_SPEECH")
        or DEFAULT_STT
    )


def uses_cerence(environ: Mapping[str, str]) -> bool:
    return CERENCE in (selected_stt(environ), selected_tts(environ))


def tts_backends(environ: Mapping[str, str]) -> list[str]:
    """TTS backends setup must make available offline (default first).
    Cerence TTS has no weights: nothing to fetch for it."""
    selected = selected_tts(environ)
    extra = selected not in (DEFAULT_TTS, CERENCE)
    return [DEFAULT_TTS] + ([selected] if extra else [])


def llm_models(environ: Mapping[str, str]) -> list[str]:
    """LLMs setup pulls: the default, the fallback (unless
    LOCAL_SKIP_FALLBACK_LLM=1) and an LLM_MODEL override, so that `run`
    with the same override works offline."""
    models = [DEFAULT_LLM]
    if environ.get("LOCAL_SKIP_FALLBACK_LLM") != "1":
        models.append(FALLBACK_LLM)
    override = environ.get("LLM_MODEL")
    if override and override not in models:
        models.append(override)
    return models


# Interpreters and entry points created by setup.
GRADIUM_PY = GRADIUM_DIR / ".venv" / "bin" / "python"
GRADIUM_CLI = GRADIUM_DIR / ".venv" / "bin" / "gradium-local"
DEMOS_PY = DEMOS_DIR / ".venv" / "bin" / "python"
DEMOS_UVICORN = DEMOS_DIR / ".venv" / "bin" / "uvicorn"

# Would send sessions to a remote gradbot_server instead of the local stack.
_REMOTE_VARS = ("GRADBOT_URL", "GRADBOT_API_KEY")


def local_env(environ: Mapping[str, str]) -> dict[str, str]:
    """`environ` plus Local Mode settings: Gradium -> Fake Gradium Server,
    LLM -> Ollama (model overridable with LLM_MODEL), model hubs offline,
    launcher allowlist."""
    env = {k: v for k, v in environ.items() if k not in _REMOTE_VARS}
    env.update(
        GRADIUM_BASE_URL=f"{GRADIUM_URL}/api",
        GRADIUM_API_KEY="local-dummy",
        LLM_BASE_URL=f"{LLM_SHIM_URL}/v1",
        LLM_API_KEY="ollama",
        LLM_MODEL=environ.get("LLM_MODEL") or DEFAULT_LLM,
        GRADBOT_DEMOS=",".join(DEMOS),
        GRADIUM_LOCAL_STT=selected_stt(environ),
        GRADIUM_LOCAL_TTS=selected_tts(environ),
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
    )
    if env["LLM_MODEL"].startswith("qwen3"):
        # Thinking costs seconds per turn; gradbot's config merges
        # LLM__EXTRA_CONFIG into every chat request. Ollama's /v1 endpoint
        # ignores its native "think" flag (the reply then arrives as
        # `reasoning`, gradbot gets empty content); "reasoning_effort" works.
        env["LLM__EXTRA_CONFIG"] = '{"reasoning_effort": "none"}'
    return env
