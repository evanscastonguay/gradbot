"""Prerequisite checks (setup) and offline preflight checks (run).

Each check returns human-readable problems (empty = fine) so the commands
can report everything at once and stop before doing anything.
"""

from __future__ import annotations

import platform
import shutil
import socket
import subprocess
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from .config import HOST

GB = 1024**3
MIN_RAM_BYTES = 16 * GB
# qwen2.5:7b 4.7 + qwen3:8b 5.2 + STT 2.2 + TTS 0.3 + envs ~3 + build ~3
MIN_FREE_DISK_BYTES = 20 * GB


@dataclass(frozen=True)
class Machine:
    system: str
    arch: str
    ram_bytes: int
    free_disk_bytes: int
    tools: dict[str, bool]


def probe_machine(disk_path: Path) -> Machine:
    try:
        ram = int(
            subprocess.run(
                ["sysctl", "-n", "hw.memsize"], capture_output=True, text=True
            ).stdout.strip()
        )
    except (OSError, ValueError):
        ram = 0
    return Machine(
        system=platform.system(),
        arch=platform.machine(),
        ram_bytes=ram,
        free_disk_bytes=shutil.disk_usage(disk_path).free,
        tools={
            t: shutil.which(t) is not None for t in ("ollama", "uv", "cargo", "rustc")
        },
    )


def prerequisite_problems(m: Machine) -> list[str]:
    problems = []
    if m.system != "Darwin" or m.arch != "arm64":
        problems.append(
            f"Apple Silicon Mac required (found {m.system} {m.arch}): the speech "
            "models run on MLX"
        )
    if m.ram_bytes < MIN_RAM_BYTES:
        problems.append(
            f"at least 16 GB of RAM required (found {m.ram_bytes / GB:.0f} GB)"
        )
    if m.free_disk_bytes < MIN_FREE_DISK_BYTES:
        problems.append(
            f"not enough free disk: {m.free_disk_bytes / GB:.0f} GB free, "
            f"{MIN_FREE_DISK_BYTES / GB:.0f} GB needed"
        )
    if not m.tools.get("ollama"):
        problems.append("ollama not found: install it with `brew install ollama`")
    if not m.tools.get("uv"):
        problems.append("uv not found: install it with `brew install uv`")
    if not (m.tools.get("cargo") and m.tools.get("rustc")):
        problems.append(
            "Rust toolchain (cargo, rustc) not found: install it from https://rustup.rs"
        )
    return problems


def port_in_use(port: int, host: str = HOST) -> bool:
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex((host, port)) == 0


def busy_ports(ports: Iterable[int], host: str = HOST) -> list[str]:
    return [
        f"port {port} on {host} is already in use (stop whatever is listening: "
        f"`lsof -nP -iTCP:{port} -sTCP:LISTEN`)"
        for port in ports
        if port_in_use(port, host)
    ]


def _normalize_tag(name: str) -> str:
    return name if ":" in name else f"{name}:latest"


def llm_missing(model: str, available: Iterable[str]) -> str | None:
    """Problem text if `model` is not among Ollama's local models."""
    if _normalize_tag(model) in {_normalize_tag(a) for a in available}:
        return None
    return f"LLM {model} is not pulled in Ollama: run `ollama pull {model}` (or setup)"


def missing_files(paths: Iterable[Path], hint: str) -> list[str]:
    return [f"{p} is missing: {hint}" for p in paths if not p.exists()]
