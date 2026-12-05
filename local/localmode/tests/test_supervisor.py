"""The process supervisor behind `run`: it stops exactly what it started."""

import os
import subprocess
import sys
import time

import pytest

from localmode.procs import ProcessDied
from localmode.procs import Supervisor

SLEEPER = [sys.executable, "-c", "import time; print('up', flush=True); time.sleep(60)"]
# A child that spawns a grandchild (like `ollama serve` and its runners).
PARENT = [
    sys.executable,
    "-c",
    "import subprocess, sys, time;"
    "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']);"
    "print(p.pid, flush=True); time.sleep(60)",
]


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    # A zombie still answers kill(0); ask ps for its state.
    state = subprocess.run(
        ["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True
    ).stdout.strip()
    return bool(state) and not state.startswith("Z")


def wait_for_line(path, timeout=5.0) -> str:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        text = path.read_text() if path.exists() else ""
        if text.strip():
            return text.strip().splitlines()[0]
        time.sleep(0.05)
    raise AssertionError(f"nothing written to {path}")


def test_stop_all_stops_children_and_their_children(tmp_path):
    sup = Supervisor(tmp_path)
    a = sup.start("a", SLEEPER)
    b = sup.start("b", PARENT)
    grandchild = int(wait_for_line(tmp_path / "b.log"))
    assert alive(a.pid) and alive(b.pid) and alive(grandchild)
    sup.stop_all()
    assert not alive(a.pid) and not alive(b.pid)
    deadline = time.monotonic() + 5
    while alive(grandchild) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not alive(grandchild)


def test_processes_it_did_not_start_survive(tmp_path):
    outsider = subprocess.Popen(SLEEPER, stdout=subprocess.DEVNULL)
    try:
        sup = Supervisor(tmp_path)
        sup.start("mine", SLEEPER)
        sup.stop_all()
        assert outsider.poll() is None
    finally:
        outsider.kill()
        outsider.wait()


def test_output_goes_to_a_per_process_log(tmp_path):
    sup = Supervisor(tmp_path)
    sup.start("svc", SLEEPER)
    try:
        assert wait_for_line(tmp_path / "svc.log") == "up"
    finally:
        sup.stop_all()


def test_children_ignore_terminal_ctrl_c(tmp_path):
    """Children run in their own session, so the terminal's SIGINT reaches
    only `run`, which then stops them in order."""
    sup = Supervisor(tmp_path)
    p = sup.start("svc", SLEEPER)
    try:
        assert os.getpgid(p.pid) != os.getpgid(0)
    finally:
        sup.stop_all()


def test_check_alive_names_a_dead_child(tmp_path):
    sup = Supervisor(tmp_path)
    sup.start("quitter", [sys.executable, "-c", "raise SystemExit(3)"])
    time.sleep(0.5)
    with pytest.raises(ProcessDied, match="quitter"):
        sup.check_alive()
    sup.stop_all()


def test_stop_all_escalates_to_kill(tmp_path):
    stubborn = [
        sys.executable,
        "-c",
        "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN);"
        "print('up', flush=True); time.sleep(60)",
    ]
    sup = Supervisor(tmp_path)
    p = sup.start("stubborn", stubborn)
    wait_for_line(tmp_path / "stubborn.log")
    t0 = time.monotonic()
    sup.stop_all(timeout=0.5)
    assert not alive(p.pid)
    assert time.monotonic() - t0 < 5
