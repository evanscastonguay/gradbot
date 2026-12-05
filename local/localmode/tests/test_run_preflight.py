"""`local/bin/run` refuses to start, clearly, when something is missing.

Drives the real entry point; needs setup to have built the environments
(skipped otherwise) and ports 8000/8765 free. Nothing is started because the
preflight fails before any process is launched.
"""

import os
import socket
import subprocess

import pytest

from localmode.checks import port_in_use
from localmode.config import DEMOS_PY
from localmode.config import DEMOS_UVICORN
from localmode.config import GRADIUM_CLI
from localmode.config import LOCAL

RUN = LOCAL / "bin" / "run"

pytestmark = [
    # Every environment run checks first: with one missing, run stops at
    # "run local/bin/setup first" before the checks under test.
    pytest.mark.skipif(
        not all(p.exists() for p in (GRADIUM_CLI, DEMOS_UVICORN, DEMOS_PY)),
        reason="environments not built (run local/bin/setup): needs "
        "local/gradium_local/.venv and demos/.venv",
    ),
    pytest.mark.skipif(
        port_in_use(8000) or port_in_use(8765), reason="Local Mode ports in use"
    ),
]


def run(env_extra: dict | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        [str(RUN)],
        env={**os.environ, **(env_extra or {})},
        capture_output=True,
        text=True,
        timeout=60,
    )


def test_taken_port_is_reported():
    with socket.socket() as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(("127.0.0.1", 8765))
        s.listen()
        proc = run()
    assert proc.returncode == 1
    assert "8765" in proc.stderr and "in use" in proc.stderr
    assert "Traceback" not in proc.stderr
    assert not port_in_use(8000)


def test_unpulled_llm_is_reported():
    proc = run({"LLM_MODEL": "no-such-model:1b"})
    assert proc.returncode == 1
    assert "ollama pull no-such-model:1b" in proc.stderr
    assert not port_in_use(8000) and not port_in_use(8765)


def test_uncached_speech_models_are_reported(tmp_path):
    proc = run(
        {
            "HF_HUB_CACHE": str(tmp_path / "empty-hub"),
            "HF_HOME": str(tmp_path / "hf-home"),
        }
    )
    assert proc.returncode == 1
    assert "kyutai/stt-1b-en_fr-candle" in proc.stderr
    assert "Kokoro-82M" in proc.stderr
    assert "setup" in proc.stderr
    assert "Traceback" not in proc.stderr
    assert not port_in_use(8000) and not port_in_use(8765)
