"""`local/bin/setup`: install everything Local Mode needs, while online.

Idempotent: every step is skipped or quick when already done, so an
interrupted setup can simply be re-run. Steps:
1. prerequisites (Apple Silicon, >= 16 GB RAM, Ollama, uv, Rust, free disk)
2. LLMs: `ollama pull qwen2.5:3b`, the `qwen3:8b` fallback and the
   `LLM_MODEL` override, if any
3. Fake Gradium Server environment (`local/gradium_local/.venv`, pinned lock)
4. STT/TTS weights (Kyutai STT, Kokoro + voices; spaCy model is a pinned dep)
   downloaded by loading the backends once, then verified offline; with
   `LOCAL_TTS=kyutai` also Kyutai TTS + its mapped voices (opt-in)
5. demos environment with gradbot built from this checkout (`demos/.venv`)
6. disk report
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

from . import ollama
from .checks import llm_missing
from .checks import prerequisite_problems
from .checks import probe_machine
from .config import CARGO_TARGET_DIR
from .config import DEMOS_DIR
from .config import DEMOS_PY
from .config import GRADIUM_CLI
from .config import GRADIUM_DIR
from .config import HOST
from .config import LOCAL
from .config import LOGS_DIR
from .config import OLLAMA_PORT
from .config import OLLAMA_URL
from .config import REPO
from .config import llm_models
from .config import tts_backends
from .config import uses_cerence
from .disk import human
from .disk import tree_size
from .procs import Supervisor

HF_REPOS = ("kyutai/stt-1b-en_fr-candle", "hexgrad/Kokoro-82M")
# Only when opted in (LOCAL_TTS=kyutai).
KYUTAI_TTS_REPOS = ("kyutai/tts-1.6b-en_fr", "kyutai/tts-voices")


def step(msg: str) -> None:
    print(f"\n[setup] {msg}", flush=True)


def sh(argv: list[str], **kw) -> None:
    print("  $ " + " ".join(str(a) for a in argv), flush=True)
    subprocess.run([str(a) for a in argv], check=True, **kw)


def hf_cache() -> Path:
    if os.environ.get("HF_HUB_CACHE"):
        return Path(os.environ["HF_HUB_CACHE"])
    home = os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface"
    return Path(home) / "hub"


def fetch_speech_models(selection: list[str]) -> None:
    """Make the selected backends' weights available offline: nothing to do
    if `--check` passes, else load them once with downloads allowed."""
    check = subprocess.run(
        [GRADIUM_CLI, "--check", *selection],
        env={**os.environ, "HF_HUB_OFFLINE": "1"},
        capture_output=True,
        text=True,
    )
    if check.returncode == 0:
        print("  already cached")
    else:
        env = {
            k: v
            for k, v in os.environ.items()
            if k not in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")
        }
        # Loads the backends once, fetching what is missing; exits via
        # os._exit (sentencepiece + spaCy crash at normal interpreter exit).
        sh([GRADIUM_CLI, "--download", *selection], env=env)
    sh(
        [GRADIUM_CLI, "--check", *selection],
        env={**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
    )


def pull_llms(models: list[str]) -> dict[str, int]:
    """Pull missing models; return name -> size for `models`."""
    sup = Supervisor(LOGS_DIR)
    try:
        if not ollama.is_running(OLLAMA_URL):
            print("  starting a temporary `ollama serve`", flush=True)
            sup.start(
                "ollama-setup",
                ["ollama", "serve"],
                env={**os.environ, "OLLAMA_HOST": f"{HOST}:{OLLAMA_PORT}"},
            )
            deadline = time.monotonic() + 30
            while not ollama.is_running(OLLAMA_URL):
                sup.check_alive()
                if time.monotonic() > deadline:
                    raise RuntimeError("ollama serve did not start")
                time.sleep(0.2)
        env = {**os.environ, "OLLAMA_HOST": f"{HOST}:{OLLAMA_PORT}"}
        for model in models:
            if llm_missing(model, ollama.local_models(OLLAMA_URL)) is None:
                print(f"  {model}: already pulled", flush=True)
            else:
                sh(["ollama", "pull", model], env=env)
        pulled = ollama.local_models(OLLAMA_URL)
        return {m: pulled.get(m, 0) for m in models}
    finally:
        sup.stop_all()


def report_disk(
    llm_sizes: dict[str, int], free_before: int, hf_repos: tuple[str, ...]
) -> None:
    import shutil

    step("disk used by Local Mode")
    sizes = {f"Ollama {m}": size for m, size in llm_sizes.items()}
    for repo in hf_repos:
        sizes[f"HF {repo}"] = tree_size(
            hf_cache() / f"models--{repo.replace('/', '--')}"
        )
    sizes["Fake Gradium Server env (local/gradium_local/.venv)"] = tree_size(
        GRADIUM_DIR / ".venv"
    )
    sizes["demos env (demos/.venv)"] = tree_size(DEMOS_DIR / ".venv")
    sizes["gradbot build cache (local/.cache/cargo-target)"] = tree_size(
        CARGO_TARGET_DIR
    )
    width = max(len(k) for k in sizes)
    for k, v in sizes.items():
        print(f"  {k:<{width}}  {human(v):>9}")
    print(f"  {'total':<{width}}  {human(sum(sizes.values())):>9}")
    used = free_before - shutil.disk_usage(REPO).free
    print(f"  free disk change during this setup run: {human(max(used, 0))}")


def main() -> None:
    import shutil

    tts = tts_backends(os.environ)
    step("checking prerequisites")
    problems = prerequisite_problems(probe_machine(REPO))
    if problems:
        print("[setup] cannot continue:", file=sys.stderr)
        for p in problems:
            print(f"  - {p}", file=sys.stderr)
        sys.exit(1)
    print("  ok: Apple Silicon, RAM, ollama, uv, Rust, disk")
    free_before = shutil.disk_usage(REPO).free

    try:
        step("pulling LLMs with Ollama")
        llm_sizes = pull_llms(llm_models(os.environ))

        step("Fake Gradium Server environment")
        # Cerence Mode: cerence-apis comes from Cerence's Artifactory
        # (UV_INDEX_CERENCE_USERNAME / UV_INDEX_CERENCE_PASSWORD).
        extra = ["--extra", "cerence"] if uses_cerence(os.environ) else []
        sh(["uv", "sync", "--frozen", *extra, "--project", GRADIUM_DIR])

        step("STT/TTS weights (Kyutai STT ~2.2 GB, Kokoro ~0.3 GB)")
        fetch_speech_models([])
        if "kyutai" in tts:
            step("Kyutai TTS weights + mapped voices (~4.1 GB, opted in: LOCAL_TTS)")
            fetch_speech_models(["--stt", "stub", "--tts", "kyutai"])

        step("demos environment with gradbot built from this checkout")
        print("  (first build compiles gradbot's Rust code: a few minutes)")
        sh(
            ["uv", "sync", "--frozen", "--reinstall-package", "gradbot"],
            cwd=DEMOS_DIR,
            env={**os.environ, "CARGO_TARGET_DIR": str(CARGO_TARGET_DIR)},
        )
        sh(
            [
                DEMOS_PY,
                "-c",
                "import gradbot; gradbot.AudioFormat.Pcm; print('  gradbot ok')",
            ]
        )
    except subprocess.CalledProcessError as e:
        print(
            f"\n[setup] failed: {e}. Fix the error above and re-run "
            "local/bin/setup (finished steps are skipped).",
            file=sys.stderr,
        )
        sys.exit(1)
    except RuntimeError as e:
        print(f"\n[setup] failed: {e}", file=sys.stderr)
        sys.exit(1)

    report_disk(
        llm_sizes,
        free_before,
        HF_REPOS + (KYUTAI_TTS_REPOS if "kyutai" in tts else ()),
    )
    network = (
        "Cerence Mode: needs the Cerence VPN"
        if uses_cerence(os.environ)
        else "Wi-Fi may be off"
    )
    print(f"\n[setup] done. Start the demo ({network}) with: {LOCAL}/bin/run")


if __name__ == "__main__":
    main()
