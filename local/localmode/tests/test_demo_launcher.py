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
