"""Settings shared by the Cerence Speech Backends (Cerence Mode).

Both talk gRPC over TLS to Cerence's internal cloud services, the same ones
the XUI audio server uses (`oci/xui-audio-server`,
`default_xui_audio_server_config.yaml`). The defaults below are that
server's eng-USA settings: its configuration IDs (CIDs), its
`cerence-cli-configuration-id` and its default voice. No token is sent:
access is gated by the network (Cerence VPN), as for the audio server.

Config (env, read when a backend is constructed):
- `GRADIUM_LOCAL_CERENCE_ASR_HOST`, `GRADIUM_LOCAL_CERENCE_ASR_CID`
- `GRADIUM_LOCAL_CERENCE_TTS_HOST`, `GRADIUM_LOCAL_CERENCE_TTS_CID`
- `GRADIUM_LOCAL_CERENCE_VOICE` (every Gradium voice id maps to it)
- `GRADIUM_LOCAL_CERENCE_CLI_ID` (`cerence-cli-configuration-id` header)
"""

from __future__ import annotations

import importlib.util
import os
import threading
import time
import uuid
from dataclasses import dataclass

ASR_HOST = "asr.prod.na.oc.cerence.net:443"
# The audio server's eng-USA ASR CID ("FIGS with Europe POI data").
ASR_CID = "asr:xui-xeu-72b1f18b-f44f-6265-d89a-1d9273c65f2e"
TTS_HOST = "tts.prod.na.oc.cerence.net:443"
TTS_CID = "tts:xui-2cbadbc3-f822-bcfb-f4f8-cc86d66787d5"
# Mirrored in voices.DEFAULT_CERENCE_VOICE.
VOICE = "jenna_genai_polyglot"
CLI_ID = "xuigen2"
LANGUAGE = "eng-USA"

_MODULES = ("cerence.internal.asr.v1alpha5.asr_pb2", "grpc")


@dataclass(frozen=True)
class CerenceConfig:
    asr_host: str
    asr_cid: str
    tts_host: str
    tts_cid: str
    voice: str
    cli_id: str

    @classmethod
    def from_env(cls) -> CerenceConfig:
        env = os.environ.get
        return cls(
            asr_host=env("GRADIUM_LOCAL_CERENCE_ASR_HOST", ASR_HOST),
            asr_cid=env("GRADIUM_LOCAL_CERENCE_ASR_CID", ASR_CID),
            tts_host=env("GRADIUM_LOCAL_CERENCE_TTS_HOST", TTS_HOST),
            tts_cid=env("GRADIUM_LOCAL_CERENCE_TTS_CID", TTS_CID),
            voice=env("GRADIUM_LOCAL_CERENCE_VOICE", VOICE),
            cli_id=env("GRADIUM_LOCAL_CERENCE_CLI_ID", CLI_ID),
        )

    def metadata(self) -> list[tuple[str, str]]:
        """gRPC headers for one call (fresh correlation ids, like XUI)."""
        return [
            ("cerence-cli-configuration-id", self.cli_id),
            ("cerence-xui-session-id", str(uuid.uuid4())),
            ("cerence-xui-conversation-id", str(uuid.uuid4())),
        ]


def missing_packages() -> list[str]:
    """The `cerence` extra, if it is not installed (no import, no network)."""
    try:
        absent = [m for m in _MODULES if importlib.util.find_spec(m) is None]
    except ModuleNotFoundError:  # parent package `cerence` itself missing
        absent = list(_MODULES)
    if not absent:
        return []
    return [
        "Cerence packages not installed (cerence-apis, grpcio): run "
        "`uv sync --extra cerence` in local/gradium_local with "
        "UV_INDEX_CERENCE_USERNAME/UV_INDEX_CERENCE_PASSWORD set"
    ]


def secure_channel(host: str):
    import grpc

    return grpc.secure_channel(host, grpc.ssl_channel_credentials())


# A connection left idle can die silently (VPN / NAT drop it): the next call
# then hangs until its deadline. Like the XUI audio server (one channel per
# session), use a fresh channel after this much idle time.
IDLE_RESET_S = 30.0


class Connection:
    """A gRPC channel to one host, renewed after idle time or on `reset()`.

    Old channels are dropped, not closed: calls still running on them (an
    other session's ASR stream) finish normally."""

    def __init__(self, host: str, clock=time.monotonic):
        self._host = host
        self._clock = clock
        self._lock = threading.Lock()
        self._channel = None
        self._used = 0.0

    def get(self):
        with self._lock:
            now = self._clock()
            if self._channel is None or now - self._used > IDLE_RESET_S:
                self._channel = secure_channel(self._host)
            self._used = now
            return self._channel

    def reset(self) -> None:
        with self._lock:
            self._channel = None


def is_transient(err: Exception) -> bool:
    """A failure a new connection may cure (dead or unreachable channel)."""
    import grpc

    code = getattr(err, "code", lambda: None)()
    return code in (grpc.StatusCode.UNAVAILABLE, grpc.StatusCode.DEADLINE_EXCEEDED)


def unreachable(service: str, host: str, err: Exception) -> str:
    """Operator-facing message for a failed Cerence call at startup."""
    detail = getattr(err, "details", lambda: None)() or type(err).__name__
    code = getattr(err, "code", lambda: None)()
    code = f"{code.name}: " if code is not None else ""
    return (
        f"Cerence {service} is not answering at {host} ({code}{detail}). "
        "Cerence Mode needs the Cerence network: is the VPN connected?"
    )
