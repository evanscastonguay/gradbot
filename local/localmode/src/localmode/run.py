"""`local/bin/run`: start Local Mode, warm it up, print the demo URLs.

Order: offline preflight -> Ollama (only if not already running) -> LLM
shim (gradbot -> shim -> Ollama, see llm_shim.py) -> Fake
Gradium Server (health = models loaded and warm) -> demo launcher (allowlist)
-> warm-up (LLM resident, STT + TTS round trip) -> URLs. Ctrl-C stops exactly
the processes started here; a pre-existing Ollama keeps running with its
model loaded (run only drops its own pin, see `release_llm`).
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

from . import ollama
from .checks import busy_ports
from .checks import llm_missing
from .checks import missing_files
from .config import DEMOS
from .config import DEMOS_DIR
from .config import DEMOS_PY
from .config import DEMOS_UVICORN
from .config import GRADIUM_CLI
from .config import GRADIUM_PORT
from .config import GRADIUM_URL
from .config import HOST
from .config import LAUNCHER_PORT
from .config import LAUNCHER_URL
from .config import LLM_SHIM_PORT
from .config import LLM_SHIM_URL
from .config import LOGS_DIR
from .config import OLLAMA_PORT
from .config import OLLAMA_URL
from .config import local_env
from .config import uses_cerence
from .procs import ProcessDied
from .procs import Supervisor

PIN_EVERY_S = 60
WARMUP = os.path.join(os.path.dirname(__file__), "speech_warmup.py")
PROBE = os.path.join(os.path.dirname(__file__), "session_probe.py")


def say(msg: str) -> None:
    print(f"[run] {msg}", flush=True)


def fail(problems: list[str]) -> None:
    print("[run] cannot start Local Mode:", file=sys.stderr)
    for p in problems:
        print(f"  - {p}", file=sys.stderr)
    sys.exit(1)


def preflight(env: dict[str, str]) -> list[str]:
    problems = missing_files(
        [GRADIUM_CLI, DEMOS_UVICORN, DEMOS_PY], "run local/bin/setup first"
    )
    problems += busy_ports([LAUNCHER_PORT, GRADIUM_PORT, LLM_SHIM_PORT])
    if GRADIUM_CLI.exists():
        check = subprocess.run(
            [str(GRADIUM_CLI), "--check"], env=env, capture_output=True, text=True
        )
        if check.returncode != 0:
            problems += [
                ln.removeprefix("missing: ") + " (run local/bin/setup while online)"
                for ln in check.stdout.splitlines()
                if ln.startswith("missing: ")
            ] or [f"speech model check failed: {check.stderr.strip()[-500:]}"]
    return problems


def wait_http(url: str, timeout: float, sup: Supervisor, what: str) -> None:
    deadline = time.monotonic() + timeout
    while True:
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.status == 200:
                    return
        except (urllib.error.URLError, OSError):
            pass
        sup.check_alive()
        if time.monotonic() > deadline:
            raise ProcessDied(f"{what} not ready after {timeout:.0f}s ({url})")
        time.sleep(0.2)


def _interrupt(*_) -> None:
    raise KeyboardInterrupt


def release_llm(base_url: str, model: str, started_ollama: bool) -> None:
    """Give back the LLM memory run claimed, touching nothing it didn't start.

    An Ollama run started is about to be stopped: unload the model first. A
    pre-existing one (the presenter's, or a live demo's) keeps the model;
    only run's indefinite pin is dropped, so the server's own keep-alive
    applies again.
    """
    if started_ollama:
        ollama.unload(base_url, model)
    else:
        ollama.unpin(base_url, model)


def main() -> None:
    env = local_env(os.environ)
    model = env["LLM_MODEL"]
    problems = preflight(env)
    if problems:
        fail(problems)
    if uses_cerence(env):
        say(
            f"Cerence Mode (STT {env['GRADIUM_LOCAL_STT']}, TTS "
            f"{env['GRADIUM_LOCAL_TTS']}): speech goes to Cerence cloud, "
            "the Cerence VPN must be up"
        )

    # SIGTERM behaves like Ctrl-C so the cleanup below always runs.
    signal.signal(signal.SIGTERM, _interrupt)
    sup = Supervisor(LOGS_DIR)
    warmed = threading.Event()
    stop_pinning = threading.Event()
    t_start = time.monotonic()
    try:
        if ollama.is_running(OLLAMA_URL):
            say(f"Ollama already running on {HOST}:{OLLAMA_PORT}; leaving it alone")
        else:
            say("starting Ollama")
            sup.start(
                "ollama",
                ["ollama", "serve"],
                env={
                    **env,
                    "OLLAMA_HOST": f"{HOST}:{OLLAMA_PORT}",
                    "OLLAMA_KEEP_ALIVE": "-1",
                },
            )
            wait_http(f"{OLLAMA_URL}/api/version", 30, sup, "Ollama")
        problem = llm_missing(model, ollama.local_models(OLLAMA_URL))
        if problem:
            raise ProcessDied(problem)

        llm_error: list[BaseException] = []

        def warm_llm() -> None:
            try:
                t0 = time.monotonic()
                ollama.warm(OLLAMA_URL, model)
                say(f"LLM {model} loaded and resident ({time.monotonic() - t0:.1f}s)")
                warmed.set()
            except BaseException as e:  # reported by the main thread
                llm_error.append(e)

        llm_thread = threading.Thread(target=warm_llm, daemon=True)
        llm_thread.start()

        # gradbot reaches Ollama through the shim: word-sized text chunks
        # let it stream the reply's first words to TTS (~0.5 s sooner).
        sup.start(
            "llm-shim",
            [sys.executable, "-m", "localmode.llm_shim", "--host", HOST]
            + ["--port", str(LLM_SHIM_PORT), "--upstream", OLLAMA_URL],
            env={**env, "PYTHONPATH": os.path.dirname(os.path.dirname(__file__))},
        )
        wait_http(f"{LLM_SHIM_URL}/api/version", 30, sup, "LLM shim")

        say("starting the Fake Gradium Server (loads and warms STT + TTS)")
        sup.start(
            "gradium-local",
            [str(GRADIUM_CLI), "--host", HOST, "--port", str(GRADIUM_PORT)],
            env=env,
        )
        wait_http(f"{GRADIUM_URL}/health", 300, sup, "Fake Gradium Server")
        say("Fake Gradium Server healthy")

        say(f"starting the demo launcher ({', '.join(DEMOS)})")
        sup.start(
            "launcher",
            [
                str(DEMOS_UVICORN),
                "app:app",
                "--host",
                HOST,
                "--port",
                str(LAUNCHER_PORT),
            ],
            env=env,
            cwd=DEMOS_DIR,
        )
        wait_http(f"{LAUNCHER_URL}/healthz", 120, sup, "demo launcher")
        for demo in DEMOS:
            wait_http(f"{LAUNCHER_URL}/{demo}/", 10, sup, f"{demo} page")

        warm = subprocess.run(
            [str(DEMOS_PY), WARMUP, f"ws://{HOST}:{GRADIUM_PORT}/api"],
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        if warm.returncode != 0:
            raise ProcessDied(warm.stderr.strip() or "speech warm-up failed")
        say(f"speech warm-up: {warm.stdout.strip()}")

        llm_thread.join(timeout=300)
        if llm_error or not warmed.is_set():
            raise ProcessDied(f"LLM warm-up failed: {llm_error or 'timeout'}")

        # One real simple_chat greeting through gradbot: caches the demo's
        # system prompt in Ollama (a cold prompt costs ~5-10 s on an M1).
        t0 = time.monotonic()
        probe = subprocess.run(
            [str(DEMOS_PY), PROBE, "--greeting-only"],
            env=env,
            capture_output=True,
            text=True,
            timeout=180,
        )
        if probe.returncode != 0:
            raise ProcessDied(
                "simple_chat warm-up session failed: "
                + (probe.stderr.strip()[-800:] or probe.stdout.strip()[-800:])
            )
        say(f"simple_chat warm-up: first audio after {time.monotonic() - t0:.1f}s")

        def keep_pinned() -> None:
            while not stop_pinning.wait(PIN_EVERY_S):
                try:
                    ollama.pin(OLLAMA_URL, model)
                except Exception:
                    pass

        threading.Thread(target=keep_pinned, daemon=True).start()

        say(f"ready in {time.monotonic() - t_start:.0f}s. Open in Chrome (headphones):")
        for demo in DEMOS:
            print(f"    {LAUNCHER_URL}/{demo}/", flush=True)
        say(f"logs: {LOGS_DIR}/   Ctrl-C to stop")
        while True:
            time.sleep(1)
            sup.check_alive()
    except KeyboardInterrupt:
        print(flush=True)
        say("stopping")
        code = 0
    except ProcessDied as e:
        print(f"[run] error: {e}", file=sys.stderr, flush=True)
        code = 1
    except Exception as e:
        print(f"[run] error: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
        code = 1
    finally:
        # A second Ctrl-C (or SIGTERM) must not abort the cleanup half way
        # and orphan child process groups.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        stop_pinning.set()
        started_ollama = any(c.name == "ollama" for c in sup.children)
        if warmed.is_set():
            try:
                release_llm(OLLAMA_URL, model, started_ollama)
            except Exception:
                pass
        sup.stop_all()
    say("stopped everything run started")
    sys.exit(code)


if __name__ == "__main__":
    main()
