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


def unreachable(service: str, host: str, err: Exception) -> str:
    """Operator-facing message for a failed Cerence call at startup."""
    detail = getattr(err, "details", lambda: None)() or type(err).__name__
    code = getattr(err, "code", lambda: None)()
    code = f"{code.name}: " if code is not None else ""
    return (
        f"Cerence {service} is not answering at {host} ({code}{detail}). "
        "Cerence Mode needs the Cerence network: is the VPN connected?"
    )
