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
    "cerence": "gradium_local.backends.cerence_stt:CerenceSttBackend",
}
TTS_BACKENDS: dict[str, str] = {
    "stub": "gradium_local.backends.stub:StubTtsBackend",
    "kokoro": "gradium_local.backends.kokoro:KokoroTtsBackend",
    "kyutai": "gradium_local.backends.kyutai_tts:KyutaiTtsBackend",
    "cerence": "gradium_local.backends.cerence_tts:CerenceTtsBackend",
}

DEFAULT_STT = "kyutai"
# Mirrored in localmode.config.DEFAULT_TTS (stdlib-only, cannot import this).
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


def _backend_class(registry: dict[str, str], name: str, kind: str):
    try:
        target = registry[name]
    except KeyError:
        known = ", ".join(sorted(registry))
        raise ValueError(f"unknown {kind} backend {name!r} (known: {known})")
    module_name, cls_name = target.split(":")
    return getattr(importlib.import_module(module_name), cls_name)


def _selected(selection: dict[str, str] | None) -> tuple[str, str]:
    selection = selection or {}
    stt_name = selection.get("stt") or os.environ.get("GRADIUM_LOCAL_STT", DEFAULT_STT)
    tts_name = selection.get("tts") or os.environ.get("GRADIUM_LOCAL_TTS", DEFAULT_TTS)
    return stt_name, tts_name


def load_backends(selection: dict[str, str] | None = None) -> Backends:
    stt_name, tts_name = _selected(selection)
    return Backends(
        stt=_backend_class(STT_BACKENDS, stt_name, "STT")(),
        tts=_backend_class(TTS_BACKENDS, tts_name, "TTS")(),
    )


def missing_offline(selection: dict[str, str] | None = None) -> list[str]:
    """What the selected backends would have to download to load (empty
    when everything is cached). Loads no model and never hits the network."""
    stt_name, tts_name = _selected(selection)
    return [
        *_backend_class(STT_BACKENDS, stt_name, "STT").missing_offline(),
        *_backend_class(TTS_BACKENDS, tts_name, "TTS").missing_offline(),
    ]
