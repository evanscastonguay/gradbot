"""Start, watch and stop the processes `run` owns.

Each child gets its own session (process group) and a log file
`<logs>/<name>.log`. The terminal's Ctrl-C therefore reaches only `run`,
which stops its children in reverse start order (SIGTERM to the whole
group, then SIGKILL after a timeout). Nothing it did not start is touched.
"""

from __future__ import annotations

import os
import signal
import subprocess
import time
from collections.abc import Mapping
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path


class ProcessDied(RuntimeError):
    pass


@dataclass
class Child:
    name: str
    proc: subprocess.Popen
    log_path: Path

    @property
    def pid(self) -> int:
        return self.proc.pid


class Supervisor:
    def __init__(self, logs_dir: Path):
        self.logs_dir = Path(logs_dir)
        self.children: list[Child] = []

    def start(
        self,
        name: str,
        argv: Sequence[str],
        env: Mapping[str, str] | None = None,
        cwd: Path | None = None,
    ) -> Child:
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        log_path = self.logs_dir / f"{name}.log"
        with open(log_path, "ab") as log:
            proc = subprocess.Popen(
                list(argv),
                env=dict(env) if env is not None else None,
                cwd=cwd,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        child = Child(name, proc, log_path)
        self.children.append(child)
        return child

    def check_alive(self) -> None:
        for c in self.children:
            code = c.proc.poll()
            if code is not None:
                raise ProcessDied(f"{c.name} exited with code {code}; see {c.log_path}")

    def stop_all(self, timeout: float = 10.0) -> None:
        for c in reversed(self.children):
            _stop(c.proc, timeout)
        self.children.clear()


def _signal_group(proc: subprocess.Popen, sig: int) -> None:
    try:
        os.killpg(proc.pid, sig)  # pgid == pid (start_new_session)
    except (ProcessLookupError, PermissionError):
        pass


def _stop(proc: subprocess.Popen, timeout: float) -> None:
    _signal_group(proc, signal.SIGTERM)
    deadline = time.monotonic() + timeout
    try:
        proc.wait(timeout=max(deadline - time.monotonic(), 0))
    except subprocess.TimeoutExpired:
        pass
    # Kill whatever is left in the group (stubborn leader or grandchildren).
    _signal_group(proc, signal.SIGKILL)
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass
