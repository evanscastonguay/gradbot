"""The server process exits cleanly (code 0, no signal) when stopped.

With both real backends loaded, sentencepiece's C++ static destructors
(absl flags) crash the interpreter at exit with SIGBUS (exit 138, macOS crash
report) once spaCy is loaded too: `import sentencepiece, spacy;
spacy.blank("en")` is enough. Every sentencepiece wheel tried (0.2.0, 0.2.1;
0.1.99 has no py3.12 wheel and a source build failed) does it. The CLI
therefore skips static destructors (`os._exit`) after a clean shutdown.
"""

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest

from conftest import free_port

SLOW_ENV = {**os.environ, "HF_HUB_OFFLINE": "1"}
CRASH_REPORTS = Path.home() / "Library" / "Logs" / "DiagnosticReports"


@pytest.fixture
def no_new_crash_report():
    """Fail if macOS wrote a Python crash report while the test ran."""

    def reports():
        return set(CRASH_REPORTS.glob("Python-*.ips"))

    before = reports()
    yield
    time.sleep(1.0)  # ReportCrash writes asynchronously
    assert reports() - before == set()


def wait_healthy(proc, port, timeout=180):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        assert proc.poll() is None, proc.stderr.read()
        try:
            if httpx.get(f"http://127.0.0.1:{port}/health").status_code == 200:
                return
        except httpx.TransportError:
            pass
        time.sleep(0.2)
    raise AssertionError("server did not become healthy")


@pytest.mark.slow
@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM])
def test_server_with_real_backends_exits_0_when_stopped(sig, no_new_crash_report):
    port = free_port()
    proc = subprocess.Popen(
        [sys.executable, "-m", "gradium_local", "--port", str(port)],
        env=SLOW_ENV,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        wait_healthy(proc, port)
        proc.send_signal(sig)
        assert proc.wait(timeout=30) == 0
    finally:
        if proc.poll() is None:
            proc.kill()


@pytest.mark.slow
def test_download_with_both_real_backends_exits_0(no_new_crash_report):
    """setup's download step loads both backends in one process."""
    proc = subprocess.run(
        [sys.executable, "-m", "gradium_local", "--download"],
        env=SLOW_ENV,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert "cached" in proc.stdout


def test_download_with_stub_backends_exits_0():
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "gradium_local",
            "--download",
            "--stt",
            "stub",
            "--tts",
            "stub",
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
