"""Ollama's native HTTP API, the bits `setup` and `run` need (stdlib only).

Residency: gradbot talks to the OpenAI-compatible endpoint, where each
request resets the model's keep-alive to the server default (5 min unless
OLLAMA_KEEP_ALIVE is set, which we cannot do for an Ollama we did not
start). `run` therefore re-pins the model (`keep_alive: -1`) periodically.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request


def _get(url: str, timeout: float) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read())


def _post(url: str, body: dict, timeout: float) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def is_running(base_url: str) -> bool:
    try:
        _get(f"{base_url}/api/version", timeout=1.0)
        return True
    except (urllib.error.URLError, OSError, ValueError):
        return False


def local_models(base_url: str) -> dict[str, int]:
    """Pulled models: name -> size in bytes."""
    tags = _get(f"{base_url}/api/tags", timeout=5.0)
    return {m["name"]: int(m.get("size", 0)) for m in tags.get("models", [])}


def warm(base_url: str, model: str, timeout: float = 300.0) -> None:
    """Load the model and run one tiny chat turn (prompt path compiled),
    keeping it resident indefinitely."""
    _post(
        f"{base_url}/api/chat",
        {
            "model": model,
            "messages": [{"role": "user", "content": "Say hi."}],
            "stream": False,
            "keep_alive": -1,
            "think": False,
            "options": {"num_predict": 4},
        },
        timeout=timeout,
    )


def pin(base_url: str, model: str) -> None:
    """Re-assert indefinite residency (loads nothing new if resident)."""
    _post(
        f"{base_url}/api/generate",
        {"model": model, "keep_alive": -1, "stream": False},
        timeout=60.0,
    )


def unpin(base_url: str, model: str) -> None:
    """Drop an indefinite pin: with no `keep_alive`, the server's own default
    applies again (the model stays loaded until it expires, if ever)."""
    _post(f"{base_url}/api/generate", {"model": model, "stream": False}, 60.0)


def unload(base_url: str, model: str) -> None:
    _post(
        f"{base_url}/api/generate",
        {"model": model, "keep_alive": 0, "stream": False},
        timeout=30.0,
    )
