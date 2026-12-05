"""Prerequisite checks (setup) and offline preflight checks (run)."""

import socket

import pytest

from localmode.checks import Machine
from localmode.checks import busy_ports
from localmode.checks import llm_missing
from localmode.checks import prerequisite_problems

GB = 1024**3
TOOLS = {"ollama": True, "uv": True, "cargo": True, "rustc": True}


def m1(**kw) -> Machine:
    base = dict(
        system="Darwin",
        arch="arm64",
        ram_bytes=16 * GB,
        free_disk_bytes=200 * GB,
        tools=dict(TOOLS),
    )
    base.update(kw)
    return Machine(**base)


def test_presenter_laptop_passes():
    assert prerequisite_problems(m1()) == []


@pytest.mark.parametrize(
    "machine, expected",
    [
        (m1(arch="x86_64"), "Apple Silicon"),
        (m1(system="Linux"), "Apple Silicon"),
        (m1(ram_bytes=8 * GB), "16 GB"),
        (m1(free_disk_bytes=5 * GB), "disk"),
        (m1(tools={**TOOLS, "ollama": False}), "ollama"),
        (m1(tools={**TOOLS, "uv": False}), "uv"),
        (m1(tools={**TOOLS, "cargo": False}), "Rust"),
    ],
)
def test_each_missing_prerequisite_is_named(machine, expected):
    problems = prerequisite_problems(machine)
    assert len(problems) == 1
    assert expected in problems[0]


def test_all_problems_reported_at_once():
    machine = m1(arch="x86_64", ram_bytes=8 * GB, tools={**TOOLS, "uv": False})
    assert len(prerequisite_problems(machine)) == 3


def test_busy_port_is_reported_free_port_is_not():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen()
        taken = s.getsockname()[1]
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            free = probe.getsockname()[1]
        problems = busy_ports([taken, free])
    assert len(problems) == 1
    assert str(taken) in problems[0]


@pytest.mark.parametrize(
    "available, missing",
    [
        (["qwen2.5:7b", "llama3.2:1b"], False),
        (["qwen2.5:3b"], True),
        ([], True),
    ],
)
def test_llm_missing(available, missing):
    result = llm_missing("qwen2.5:7b", available)
    assert (result is not None) == missing
    if missing:
        assert "ollama pull qwen2.5:7b" in result


def test_llm_latest_tag_is_implied():
    assert llm_missing("mistral", ["mistral:latest"]) is None
