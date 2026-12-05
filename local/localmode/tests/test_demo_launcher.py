"""The combined demo launcher (`demos/app.py`) mounts only allowlisted demos.

`GRADBOT_DEMOS` is a comma-separated list of demo names; unset (or empty)
keeps upstream behaviour: every demo folder with a `main.py` is mounted.

The launcher lives in the demos' environment (gradbot, fastapi), so it is
imported in a subprocess with that interpreter; the test is skipped when the
demos environment has not been built (`local/bin/setup` builds it).
"""

import json
import os
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
DEMOS = REPO / "demos"
DEMOS_PY = DEMOS / ".venv" / "bin" / "python"

PROBE = """
import json
import app
mounted = sorted(
    r.path.strip("/") for r in app.app.routes if type(r).__name__ == "Mount"
)
print("MOUNTED " + json.dumps(mounted))
"""

pytestmark = pytest.mark.skipif(
    not DEMOS_PY.exists(), reason="demos environment not built (run local/bin/setup)"
)


def mounted_demos(allowlist: str | None) -> list[str]:
    env = {k: v for k, v in os.environ.items() if k != "GRADBOT_DEMOS"}
    # Demos read keys at import; dummy values keep them importable offline.
    env.update(GRADIUM_API_KEY="dummy", LLM_API_KEY="dummy", OPENAI_API_KEY="dummy")
    if allowlist is not None:
        env["GRADBOT_DEMOS"] = allowlist
    proc = subprocess.run(
        [str(DEMOS_PY), "-c", PROBE],
        cwd=DEMOS,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("MOUNTED ")]
    assert proc.returncode == 0 and lines, proc.stderr[-3000:]
    return json.loads(lines[-1].removeprefix("MOUNTED "))


def demo_folders() -> list[str]:
    return sorted(d.name for d in DEMOS.iterdir() if (d / "main.py").exists())


def test_allowlist_mounts_only_listed_demos():
    assert mounted_demos("simple_chat,fantasy_shop") == ["fantasy_shop", "simple_chat"]


def test_allowlist_tolerates_spaces_and_unknown_names():
    assert mounted_demos(" simple_chat , nope ") == ["simple_chat"]


@pytest.mark.parametrize("allowlist", [None, ""])
def test_unset_allowlist_mounts_every_demo_that_loads(allowlist):
    mounted = mounted_demos(allowlist)
    # Upstream behaviour: every demo folder is tried; some may fail to load
    # (missing optional deps/keys) and are skipped with a warning.
    assert set(mounted) <= set(demo_folders())
    assert {"simple_chat", "fantasy_shop"} <= set(mounted)
    assert len(mounted) > 2


GRADIUM_CLI = REPO / "local" / "gradium_local" / ".venv" / "bin" / "gradium-local"

VOICES_PROBE = """
import json
from fastapi.testclient import TestClient
import app
client = TestClient(app.app)
for demo in ("simple_chat", "fantasy_shop"):
    r = client.get(f"/{demo}/api/voices")
    body = r.json() if r.status_code == 200 else None
    print("VOICES " + json.dumps([demo, r.status_code, body]))
"""


@pytest.fixture
def stub_gradium_server():
    if not GRADIUM_CLI.exists():
        pytest.skip("Fake Gradium Server environment not built")
    import socket
    import time
    import urllib.request

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    proc = subprocess.Popen(
        [str(GRADIUM_CLI), "--port", str(port), "--stt", "stub", "--tts", "stub"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        deadline = time.monotonic() + 30
        while True:
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1)
                break
            except OSError:
                assert time.monotonic() < deadline, "gradium-local did not start"
                time.sleep(0.2)
        yield f"http://127.0.0.1:{port}/api"
    finally:
        proc.terminate()
        proc.wait(timeout=10)


def test_voice_pickers_list_local_voices_offline(stub_gradium_server):
    env = {k: v for k, v in os.environ.items() if k != "GRADBOT_DEMOS"}
    env.update(
        GRADIUM_API_KEY="local-dummy",
        GRADIUM_BASE_URL=stub_gradium_server,
        LLM_API_KEY="dummy",
        GRADBOT_DEMOS="simple_chat,fantasy_shop",
    )
    proc = subprocess.run(
        [str(DEMOS_PY), "-c", VOICES_PROBE],
        cwd=DEMOS,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr[-3000:]
    results = {}
    for line in proc.stdout.splitlines():
        if line.startswith("VOICES "):
            demo, status, body = json.loads(line.removeprefix("VOICES "))
            results[demo] = (status, body)
    status, body = results["simple_chat"]
    assert status == 200
    # simple_chat's picker selects the first voice; a session needs one.
    assert body["voices"][0]["voice_id"] == "cLONiZ4hQ8VpQ4Sz"
    assert body["voices"][0]["name"] == "Skyler"
    # fantasy_shop has no voice picker (its voices come from the game).
    assert results["fantasy_shop"][0] == 404
