"""Scripted fantasy_shop sword purchase through the running Local Mode stack.

Run under the demos' interpreter while the Fake Gradium Server and Ollama
are up (macOS: user speech is synthesized with `say`):

    demos/.venv/bin/python local/localmode/src/localmode/shop_probe.py

Uses fantasy_shop's own session config, tools and tool handler
(`game.make_config`, `game.on_tool_call`, demo code unchanged) with the
Local Mode env (GRADIUM_BASE_URL, LLM_*). The customer (`shop_script`)
asks for the manager, tells a heroic story, gives the ruby and buys the
sword; each line is spoken in real time once the shop has gone quiet.
Prints one JSON line `SHOP {...}` (verdict, tool calls, per-turn latency,
replies); exit 0 only on a successful purchase.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path

HERE = Path(__file__).resolve().parent
SHOP_DIR = HERE.parents[3] / "demos" / "fantasy_shop"
sys.path[:0] = [str(SHOP_DIR), str(HERE)]
os.chdir(SHOP_DIR)

import game  # noqa: E402
import gradbot  # noqa: E402
from gradbot.websocket import ToolHandle  # noqa: E402
from shop_script import Customer  # noqa: E402
from shop_script import judge  # noqa: E402

RATE = 24_000
CHUNK = 1920
CHUNK_S = CHUNK / RATE
QUIET_S = 1.5  # shop silent this long (and no tool running) = customer's turn
TURN_TIMEOUT_S = 60
SESSION_TIMEOUT_S = 420
SAY_VOICE = os.environ.get("SHOP_PROBE_VOICE", "Samantha")
NOISE = re.compile(r"noise|say that again|could you repeat|what did you say", re.I)


def synthesize(text: str, tmp: str) -> bytes:
    """24 kHz mono s16le speech for `text` (macOS `say`), 0.3 s lead-in."""
    path = os.path.join(tmp, "line.wav")
    subprocess.run(
        ["say", "-v", SAY_VOICE, "-o", path, "--file-format=WAVE"]
        + ["--data-format=LEI16@24000", text],
        check=True,
    )
    with wave.open(path, "rb") as w:
        assert w.getframerate() == RATE and w.getnchannels() == 1
        return bytes(int(0.3 * RATE) * 2) + w.readframes(w.getnframes())


class FakeWebSocket:
    """Stands in for the browser: records what the game pushes to the UI."""

    def __init__(self, log: list):
        self.log = log

    async def send_json(self, obj: dict) -> None:
        self.log.append(obj)


def state_dict(state: game.GameState) -> dict:
    return {
        k: getattr(state, k)
        for k in (
            "role",
            "gold",
            "sword_price",
            "discount_applied",
            "ruby_given",
            "game_over",
            "game_won",
        )
    }


async def main() -> dict:
    cfg = gradbot.config.from_env()
    state = game.GameState()
    inp, out = await gradbot.run(
        **cfg.client_kwargs,
        session_config=game.make_config(state, speaks_first=True),
        input_format=gradbot.AudioFormat.Pcm,
        output_format=gradbot.AudioFormat.Pcm,
    )
    ui: list = []
    ws = FakeWebSocket(ui)
    r: dict = {"model": cfg.llm_model, "calls": [], "turns": [], "voices": []}
    t0 = time.monotonic()
    speech = {"pcm": b"", "off": None, "end_at": None}
    last_audio = {"t": time.monotonic()}
    last_event = {"name": None, "t": time.monotonic()}
    tools_running: set[asyncio.Task] = set()
    turn: dict = {}
    replies: list[str] = []
    done = asyncio.Event()

    def now() -> float:
        return round(time.monotonic() - t0, 2)

    async def send() -> None:
        idx = 0
        start = time.monotonic()
        size = CHUNK * 2
        while not done.is_set():
            chunk = bytes(size)
            if speech["off"] is not None:
                off = speech["off"]
                chunk = speech["pcm"][off : off + size].ljust(size, b"\0")
                speech["off"] = off + size
                if speech["off"] >= len(speech["pcm"]):
                    speech["off"] = None
                    speech["end_at"] = time.monotonic()
            await inp.send_audio(chunk)
            idx += 1
            delay = start + idx * CHUNK_S - time.monotonic()
            if delay > 0:
                await asyncio.sleep(delay)

    async def run_tool(handle: ToolHandle, called_at: float) -> None:
        audio_before = r["audio_s"]
        await game.on_tool_call(state, handle, inp, ws)
        call = r["calls"][-1] if r["calls"] else None
        for c in r["calls"]:
            if c["at"] == called_at and c["name"] == handle.name:
                call = c
        if call is not None:
            call["done"] = now()
            call["audio_while_running_s"] = round(r["audio_s"] - audio_before, 2)
        if state.voice_id not in r["voices"]:
            r["voices"].append(state.voice_id)

    async def receive() -> None:
        r["audio_s"] = 0.0
        while (msg := await out.receive()) is not None:
            kind = msg.msg_type
            if kind == "audio":
                last_audio["t"] = time.monotonic()
                r["audio_s"] += len(msg.data) / 2 / 48_000
                if turn and "latency_s" not in turn and speech["end_at"]:
                    turn["latency_s"] = round(time.monotonic() - speech["end_at"], 3)
            elif kind == "stt_text" and turn:
                turn["stt"] = (turn.get("stt", "") + " " + msg.text).strip()
            elif kind == "tts_text":
                if replies and not replies[-1].endswith("\n"):
                    replies[-1] += " " + msg.text
                else:
                    replies.append(msg.text)
            elif kind == "event":
                ev = msg.event.event_type
                last_event.update(name=ev, t=time.monotonic())
                if ev == "end_tts_audio" and replies:
                    replies[-1] += "\n"
            elif kind == "tool_call":
                handle = ToolHandle(msg.tool_call_handle, msg.tool_call)
                at = now()
                r["calls"].append({"name": handle.name, "args": handle.args, "at": at})
                task = asyncio.create_task(run_tool(handle, at))
                tools_running.add(task)
                task.add_done_callback(tools_running.discard)

    async def settled(timeout: float) -> bool:
        """The customer's turn: our line has been spoken, the shop answered
        (a reply finished generating after our speech, nothing new started
        since), its audio has played out and no tool is running."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            t = time.monotonic()
            spoken = speech["off"] is None and speech["end_at"] is not None
            answered = (
                spoken
                and last_event["name"] == "end_tts_audio"
                and last_event["t"] > speech["end_at"]
                and last_audio["t"] > speech["end_at"]
            )
            calm = t - last_event["t"] > QUIET_S and t - last_audio["t"] > QUIET_S
            if answered and calm and not tools_running:
                return True
            await asyncio.sleep(0.1)
        return False

    async def converse() -> None:
        r["voices"].append(state.voice_id)
        customer = Customer()
        with tempfile.TemporaryDirectory() as tmp:
            # Greeting: wait for it to be spoken, then for the shop to go quiet.
            speech["end_at"] = time.monotonic()
            if not await settled(TURN_TIMEOUT_S):
                r["stuck"] = "greeting"
                return
            line = customer.next_line(state_dict(state))
            unheard = 0
            while line is not None:
                pcm = synthesize(line, tmp)
                turn.clear()
                turn.update(said=line, at=now())
                n_replies = len(replies)
                speech.update(pcm=pcm, end_at=None, off=0)
                ok = await settled(TURN_TIMEOUT_S)
                turn["reply"] = " ".join(x.strip() for x in replies[n_replies:])
                r["turns"].append(dict(turn))
                if not ok:
                    r["stuck"] = True
                    break
                if not turn.get("stt") and unheard < 2:
                    unheard += 1  # not transcribed at all: say it again
                    continue
                unheard = 0
                line = customer.next_line(state_dict(state))

    sender = asyncio.create_task(send())
    receiver = asyncio.create_task(receive())
    try:
        await asyncio.wait_for(converse(), SESSION_TIMEOUT_S)
    except asyncio.TimeoutError:
        r["timeout"] = True
    finally:
        done.set()
        sender.cancel()
        try:
            await inp.close()
        except Exception:
            pass
        receiver.cancel()
    r["state"] = state_dict(state)
    r["ui_events"] = [e.get("type") for e in ui]
    r["replies"] = [x.strip() for x in replies]
    r["noise_replies"] = [x.strip() for x in replies if NOISE.search(x)]
    lat = [t["latency_s"] for t in r["turns"] if "latency_s" in t]
    r["latency_s"] = {"min": min(lat), "max": max(lat)} if lat else None
    r["verdict"] = judge([(c["name"], c["args"]) for c in r["calls"]], r["state"])
    return r


if __name__ == "__main__":
    result = asyncio.run(main())
    print("SHOP " + json.dumps(result), flush=True)
    sys.exit(0 if result["verdict"]["success"] else 1)
