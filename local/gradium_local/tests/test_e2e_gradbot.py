"""End to end: the real gradbot engine against the Fake Gradium Server.

gradbot (Rust engine + Python bindings) runs in its own Python environment;
this test starts the Fake Gradium Server via its CLI (stub backends) and a
stub OpenAI-compatible LLM, then runs `e2e/drive_gradbot.py` under gradbot's
interpreter. Interpreter: $GRADBOT_PYTHON, else `local/.venv-gradbot`. Build:

    uv venv -p 3.12 local/.venv-gradbot
    uv pip install --python local/.venv-gradbot/bin/python ./gradbot_py

Backends default to stub (fast, deterministic); set `E2E_STT` / `E2E_TTS`
to run the same turn through real ones, e.g. `E2E_TTS=kokoro`. With a real
STT (`E2E_STT=kyutai`) the user speaks the weather fixture WAV instead of a
tone, and gradbot must hear "weather".
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest

from conftest import RunningServer
from conftest import free_port
from e2e.stub_llm import TOOL_NAME
from e2e.stub_llm import create_stub_llm

TESTS = Path(__file__).resolve().parent
REPO = TESTS.parents[2]


def gradbot_python() -> Path | None:
    candidate = Path(
        os.environ.get("GRADBOT_PYTHON", REPO / "local/.venv-gradbot/bin/python")
    )
    if not candidate.exists():
        return None
    probe = subprocess.run(
        [str(candidate), "-c", "import gradbot"], capture_output=True
    )
    return candidate if probe.returncode == 0 else None


GRADBOT_PY = gradbot_python()
E2E_STT = os.environ.get("E2E_STT", "stub")
# What the simulated user says, and a word gradbot must then hear.
USER_WAV = None if E2E_STT == "stub" else TESTS / "fixtures" / "weather_question.wav"
EXPECTED_WORD = "help" if E2E_STT == "stub" else "weather"


@pytest.fixture
def fake_gradium_cli():
    port = free_port()
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "gradium_local",
            "--port",
            str(port),
            "--stt",
            E2E_STT,
            "--tts",
            os.environ.get("E2E_TTS", "stub"),
            "--log-level",
            "warning",
        ],
    )
    try:
        deadline = time.monotonic() + 120  # real backends load + warm up
        while True:
            try:
                if httpx.get(f"http://127.0.0.1:{port}/health").status_code == 200:
                    break
            except httpx.TransportError:
                pass
            if time.monotonic() > deadline or proc.poll() is not None:
                raise RuntimeError("fake gradium server did not become healthy")
            time.sleep(0.1)
        yield f"http://127.0.0.1:{port}/api"
    finally:
        proc.terminate()
        proc.wait(timeout=10)


@pytest.mark.skipif(
    GRADBOT_PY is None,
    reason="gradbot not installed; build it into local/.venv-gradbot "
    "(see module docstring) or set GRADBOT_PYTHON",
)
def test_gradbot_completes_a_turn_with_a_tool_call(fake_gradium_cli):
    llm_app = create_stub_llm()
    with RunningServer(llm_app) as llm:
        env = {
            **os.environ,
            "GRADIUM_BASE_URL": fake_gradium_cli,
            "LLM_BASE_URL": f"http://127.0.0.1:{llm.port}/v1",
            "E2E_TIMEOUT_S": "45",
        }
        if USER_WAV is not None:
            env["E2E_INPUT_WAV"] = str(USER_WAV)
        proc = subprocess.run(
            [str(GRADBOT_PY), str(TESTS / "e2e" / "drive_gradbot.py")],
            env=env,
            capture_output=True,
            text=True,
            timeout=90,
        )
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("E2E_SUMMARY ")]
    assert proc.returncode == 0 and lines, proc.stderr[-4000:]
    summary = json.loads(lines[-1].removeprefix("E2E_SUMMARY "))
    context = json.dumps(summary, indent=1) + "\n" + proc.stderr[-3000:]

    # The user's words reached gradbot through our STT endpoint...
    assert EXPECTED_WORD in " ".join(summary["stt_text"]).lower(), context
    # ...and were pushed to the LLM, which asked for a tool call...
    user_msgs = [
        m
        for r in llm_app.state.requests
        for m in r["messages"]
        if m.get("role") == "user"
    ]
    assert user_msgs, context
    assert [c["name"] for c in summary["tool_calls"]] == [TOOL_NAME], context
    # ...and the answer after the tool result was spoken through our TTS.
    assert summary["audio_bytes_after_tool"] > 0, context
    assert summary["done"], context
