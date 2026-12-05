"""`gradium-local --check`: are the selected backends' models cached locally?

`run` calls this as its offline preflight, so it must answer without
loading any model or touching the network, and name what is missing.
"""

import os
import subprocess
import sys

import pytest


def check(tmp_path, *args, cache=None):
    env = {**os.environ, "HF_HUB_OFFLINE": "1"}
    if cache is None:
        env["HF_HUB_CACHE"] = str(tmp_path / "empty-cache")
        env["HF_HOME"] = str(tmp_path / "hf-home")
    return subprocess.run(
        [sys.executable, "-m", "gradium_local", "--check", *args],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )


def test_empty_cache_names_every_missing_model(tmp_path):
    proc = check(tmp_path, "--stt", "kyutai", "--tts", "kokoro")
    assert proc.returncode == 1
    assert "kyutai/stt-1b-en_fr-candle" in proc.stdout
    assert "hexgrad/Kokoro-82M" in proc.stdout
    assert "Traceback" not in proc.stderr


def test_stub_backends_need_nothing(tmp_path):
    proc = check(tmp_path, "--stt", "stub", "--tts", "stub")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "ok" in proc.stdout.lower()


def test_opt_in_kyutai_tts_names_its_weights(tmp_path):
    proc = check(tmp_path, "--stt", "stub", "--tts", "kyutai")
    assert proc.returncode == 1
    assert "kyutai/tts-1.6b-en_fr" in proc.stdout
    assert "Traceback" not in proc.stderr


@pytest.mark.slow
def test_kyutai_tts_cache_is_complete_when_opted_in(tmp_path):
    """Needs `LOCAL_TTS=kyutai local/bin/setup` (weights + mapped voices)."""
    proc = check(tmp_path, "--stt", "stub", "--tts", "kyutai", cache="default")
    assert proc.returncode == 0, proc.stdout + proc.stderr


@pytest.mark.slow
def test_real_cache_is_complete(tmp_path):
    """Needs setup to have run (weights in the default HF cache)."""
    proc = check(tmp_path, "--stt", "kyutai", "--tts", "kokoro", cache="default")
    assert proc.returncode == 0, proc.stdout + proc.stderr
