"""Speech Backend registry and loading.

To add a backend: implement `SttBackend`/`TtsBackend` from `.base` in a new
module, then add one line to `STT_BACKENDS` or `TTS_BACKENDS` below. Heavy
imports (mlx, torch...) belong inside that module, which is imported only
when the backend is selected.

Selection: `GRADIUM_LOCAL_STT` / `GRADIUM_LOCAL_TTS` env vars (or the
`selection` argument); default "kyutai" for STT, "kokoro" for TTS.
"""

from __future__ import annotations

import importlib
import os
import threading
from collections.abc import Callable
from dataclasses import dataclass
from dataclasses import field
from typing import Any
from typing import TypeVar

from .base import SttBackend
from .base import TtsBackend

STT_BACKENDS: dict[str, str] = {
    "stub": "gradium_local.backends.stub:StubSttBackend",
    "kyutai": "gradium_local.backends.kyutai_stt:KyutaiSttBackend",
}
TTS_BACKENDS: dict[str, str] = {
    "stub": "gradium_local.backends.stub:StubTtsBackend",
    "kokoro": "gradium_local.backends.kokoro:KokoroTtsBackend",
}

DEFAULT_STT = "kyutai"
DEFAULT_TTS = "kokoro"

T = TypeVar("T")


@dataclass
class Backends:
    """The loaded backends plus the lock that serializes all inference."""

    stt: SttBackend
    tts: TtsBackend
    lock: threading.Lock = field(default_factory=threading.Lock)

    def run_locked(self, fn: Callable[..., T], *args: Any) -> T:
        """Call `fn(*args)` while holding the inference lock (blocking;
        the server invokes this from a worker thread)."""
        with self.lock:
            return fn(*args)

    def warmup(self) -> None:
        with self.lock:
            self.stt.warmup()
            self.tts.warmup()


def _instantiate(registry: dict[str, str], name: str, kind: str):
    try:
        target = registry[name]
    except KeyError:
        known = ", ".join(sorted(registry))
        raise ValueError(f"unknown {kind} backend {name!r} (known: {known})")
    module_name, cls_name = target.split(":")
    cls = getattr(importlib.import_module(module_name), cls_name)
    return cls()


def load_backends(selection: dict[str, str] | None = None) -> Backends:
    selection = selection or {}
    stt_name = selection.get("stt") or os.environ.get("GRADIUM_LOCAL_STT", DEFAULT_STT)
    tts_name = selection.get("tts") or os.environ.get("GRADIUM_LOCAL_TTS", DEFAULT_TTS)
    return Backends(
        stt=_instantiate(STT_BACKENDS, stt_name, "STT"),
        tts=_instantiate(TTS_BACKENDS, tts_name, "TTS"),
    )
