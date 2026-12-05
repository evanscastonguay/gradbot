"""LLM shim: proxy to Ollama that adapts gradbot's chat requests and streams.

1. Word-sized chunks (`Rechunker`). gradbot forwards LLM text to TTS only
   when its buffer ends with a space or punctuation (gradbot_lib
   multiplex.rs, llm_to_tts). Ollama streams tokens with the space in front
   (" often"), so that buffer ends only at punctuation: the first words reach
   TTS at the first comma or full stop, ~1 s of tokens into the reply. The
   shim holds each chunk's trailing partial word until the next chunk, so
   every chunk ends at a word boundary and gradbot streams word by word (one
   token of delay).
2. Requests (`rewrite_request`): `think: false` becomes /v1's
   `reasoning_effort: "none"`, and requests without a temperature get a low
   default (tool calls are made more reliably).
3. Tool calls written as text (`ToolCallRecovery`) become real tool calls.

Everything else passes through unchanged. Set LOCAL_LLM_SHIM_TRACE=<file> to
append every request and raw upstream response to <file> (diagnostics).

    python -m localmode.llm_shim --port 11435 --upstream http://127.0.0.1:11434

stdlib only; one thread per request.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler
from http.server import ThreadingHTTPServer

DEFAULT_TEMPERATURE = 0.2
_HOP_HEADERS = {"host", "content-length", "transfer-encoding", "connection"}


class Rechunker:
    """Rewrites one SSE stream line by line (`feed` each line in order, then
    `finish` at end of stream)."""

    def __init__(self) -> None:
        self._held = ""
        self._last: dict | None = None  # template for a synthesized event

    def feed(self, line: bytes) -> bytes:
        if line.startswith(b"data: [DONE]"):
            # Stream ended without a finish_reason chunk: speak what is held.
            return self.finish() + line
        if not line.startswith(b"data: {"):
            return line
        try:
            event = json.loads(line[6:])
            choice = event["choices"][0]
            delta = choice["delta"]
        except (ValueError, KeyError, IndexError, TypeError):
            return line
        self._last = event
        content = delta.get("content")
        plain_text = (
            content is not None
            and not delta.get("tool_calls")
            and not choice.get("finish_reason")
        )
        if plain_text:
            text = self._held + content
            cut = max(text.rfind(" "), text.rfind("\n")) + 1
            delta["content"], self._held = text[:cut], text[cut:]
        elif self._held:
            delta["content"] = self._held + (content or "")
            self._held = ""
        else:
            return line
        return b"data: " + json.dumps(event).encode() + b"\n"

    def finish(self) -> bytes:
        """The held text as one last SSE event (empty if nothing is held)."""
        if not self._held or self._last is None:
            return b""
        event = dict(self._last)
        delta = {"content": self._held}
        event["choices"] = [{"index": 0, "delta": delta, "finish_reason": None}]
        self._held = ""
        return b"data: " + json.dumps(event).encode() + b"\n\n"


class ToolCallRecovery:
    """Turns tool calls a model wrote as text into real `tool_calls` deltas.

    Small local models sometimes write the call into the reply instead of
    emitting it ('Call manager:{"reason": "..."}', 'Call_manager{...}', or
    Qwen's own '<tool_call>{"name": ..., "arguments": ...}</tool_call>' that
    Ollama failed to parse). gradbot would speak that text and never run
    the tool. Text that could start such a call (a request tool's name at a
    word start, `<tool_call>`, `{"name"`) is held back; once the call is
    complete at end of stream it is sent as a tool call, anything else is
    released unchanged. Feed SSE lines in order; each returns lines to send.
    """

    _TAG = "<tool_call>"
    _GAP = re.compile(r"\s*:?\s*\(?\s*")

    def __init__(self, tool_names: list[str]) -> None:
        self._tools = {self._key(n): n for n in tool_names}
        # Spellings of each name: call_manager, call manager, callmanager.
        self._starts = [self._TAG, '{"name"'] + [
            v
            for n in tool_names
            for v in {n.lower(), n.lower().replace("_", " "), self._key(n)}
        ]
        self._held = ""  # text that may start a written tool call
        self._capturing = False
        self._last: dict | None = None
        self._n = 0

    @staticmethod
    def _key(name: str) -> str:
        return re.sub(r"[^a-z0-9]", "", name.lower())

    def feed(self, line: bytes) -> list[bytes]:
        if line.startswith(b"data: [DONE]"):
            return self._flush() + [line]
        if not self._tools or not line.startswith(b"data: {"):
            return [line]
        try:
            event = json.loads(line[6:])
            choice = event["choices"][0]
            delta = choice["delta"]
        except (ValueError, KeyError, IndexError, TypeError):
            return [line]
        self._last = event
        content = delta.get("content")
        if delta.get("tool_calls") or not content:
            if choice.get("finish_reason"):
                return self._flush() + [line]
            return [line]
        if self._capturing:
            self._held += content
            delta["content"] = ""
        else:
            delta["content"] = self._take(content)
        if choice.get("finish_reason"):
            return [self._event(event)] + self._flush()
        return [self._event(event)]

    def _take(self, content: str) -> str:
        """Text that can be spoken now; holds the rest."""
        text = self._held + content
        start = self._call_start(text)
        if start is not None:
            self._capturing = True
            self._held = text[start:]
            return text[:start]
        keep = self._maybe_start(text)
        self._held = text[keep:]
        return text[:keep]

    def _boundaries(self, text: str):
        for i in range(len(text)):
            if i == 0 or not text[i - 1].isalnum():
                yield i

    def _call_start(self, text: str) -> int | None:
        low = text.lower()
        for i in self._boundaries(text):
            for s in self._starts:
                if not low.startswith(s, i):
                    continue
                if s in (self._TAG, '{"name"'):
                    return i
                gap = self._GAP.match(low, i + len(s))
                if gap.end() < len(low) and low[gap.end()] == "{":
                    return i
        return None

    def _maybe_start(self, text: str) -> int:
        """Index of the earliest tail of `text` that could grow into a call."""
        low = text.lower()
        for i in self._boundaries(text):
            tail = low[i:]
            for s in self._starts:
                if s.startswith(tail):
                    return i
                if tail.startswith(s) and self._GAP.fullmatch(tail, len(s)):
                    return i
        return len(text)

    def _parse(self, text: str) -> list[tuple[str, dict]] | None:
        calls = []
        decoder = json.JSONDecoder()
        pos = 0
        while (brace := text.find("{", pos)) != -1:
            try:
                obj, end = decoder.raw_decode(text, brace)
            except ValueError:
                return None
            head = text[pos:brace]
            name = self._tools.get(self._key(head.replace(self._TAG, "")))
            if name is None and isinstance(obj, dict) and "name" in obj:
                name = self._tools.get(self._key(str(obj["name"])))
                obj = obj.get("arguments", obj.get("parameters", {}))
            if name is None or not isinstance(obj, dict):
                return None
            calls.append((name, obj))
            pos = end
            rest = text[pos:].replace("</tool_call>", "")
            if "{" not in rest:
                break
        return calls or None

    def _flush(self) -> list[bytes]:
        held, self._held = self._held, ""
        capturing, self._capturing = self._capturing, False
        if not held or self._last is None:
            return []
        calls = self._parse(held) if capturing else None
        event = dict(self._last)
        if calls is None:
            delta = {"content": held}
        else:
            delta = {"tool_calls": []}
            for i, (name, args) in enumerate(calls):
                self._n += 1
                delta["tool_calls"].append(
                    {
                        "index": i,
                        "id": f"call_text_{self._n}",
                        "type": "function",
                        "function": {"name": name, "arguments": json.dumps(args)},
                    }
                )
        event["choices"] = [{"index": 0, "delta": delta, "finish_reason": None}]
        return [self._event(event)]

    @staticmethod
    def _event(event: dict) -> bytes:
        return b"data: " + json.dumps(event).encode() + b"\n"


def rewrite_request(body: dict, temperature: float | None = None) -> dict:
    """Adapt a gradbot chat request for Ollama's OpenAI-compatible endpoint.

    - `think` is Ollama's native-API flag; /v1 ignores it (qwen3 then thinks
      into `delta.reasoning`, gradbot sees empty content for seconds or the
      whole turn). /v1's equivalent is `reasoning_effort: "none"`.
    - gradbot sends no temperature, so Ollama uses the model's own (0.7 for
      qwen2.5), at which small models often act out a tool call ("Fine,
      I'll get the boss") without making it. `temperature` is the default
      for requests that do not set one.
    """
    if body.get("think") is False:
        body = {
            ("reasoning_effort" if k == "think" else k): ("none" if k == "think" else v)
            for k, v in body.items()
        }
    if temperature is not None and "temperature" not in body:
        body = {**body, "temperature": temperature}
    return body


_TRACE = os.environ.get("LOCAL_LLM_SHIM_TRACE")
_TRACE_LOCK = threading.Lock()


def _trace(path: str, body: bytes | None, raw: list[bytes]) -> None:
    """Diagnostics: append request + upstream response to $LOCAL_LLM_SHIM_TRACE."""
    if not _TRACE:
        return
    rec = {"t": time.time(), "path": path}
    try:
        rec["request"] = json.loads(body) if body else None
    except ValueError:
        rec["request"] = body.decode(errors="replace")
    rec["response"] = b"".join(raw).decode(errors="replace")
    with _TRACE_LOCK, open(_TRACE, "a") as f:
        f.write(json.dumps(rec) + "\n")


def make_handler(upstream: str, temperature: float | None = None):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args) -> None:
            pass

        def _forward(self) -> None:
            n = int(self.headers.get("content-length") or 0)
            body = self.rfile.read(n) if n else None
            tool_names: list[str] = []
            if body and self.path.endswith("/chat/completions"):
                try:
                    request = rewrite_request(json.loads(body), temperature)
                    body = json.dumps(request).encode()
                    tool_names = [
                        t["function"]["name"] for t in request.get("tools") or []
                    ]
                except (ValueError, KeyError, TypeError, AttributeError):
                    pass
            req = urllib.request.Request(
                upstream + self.path,
                data=body,
                method=self.command,
                headers={
                    k: v
                    for k, v in self.headers.items()
                    if k.lower() not in _HOP_HEADERS
                },
            )
            try:
                resp = urllib.request.urlopen(req, timeout=600)
            except urllib.error.HTTPError as e:
                resp = e
            except OSError as e:
                self.send_error(502, f"upstream unreachable: {e}")
                return
            with resp:
                self.send_response(resp.status)
                for k, v in resp.headers.items():
                    if k.lower() not in _HOP_HEADERS:
                        self.send_header(k, v)
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                recover = ToolCallRecovery(tool_names)
                rechunk = Rechunker()
                raw = []
                while line := resp.readline():
                    raw.append(line)
                    for x in recover.feed(line):
                        out = rechunk.feed(x)
                        self.wfile.write(b"%x\r\n%s\r\n" % (len(out), out))
                    self.wfile.flush()
                if out := rechunk.finish():
                    self.wfile.write(b"%x\r\n%s\r\n" % (len(out), out))
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
            _trace(self.path, body, raw)

        do_GET = do_POST = do_DELETE = _forward

    return Handler


def serve(
    host: str, port: int, upstream: str, temperature: float | None = None
) -> ThreadingHTTPServer:
    handler = make_handler(upstream.rstrip("/"), temperature)
    server = ThreadingHTTPServer((host, port), handler)
    server.daemon_threads = True
    return server


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--upstream", required=True)
    p.add_argument(
        "--temperature",
        type=float,
        default=DEFAULT_TEMPERATURE,
        help="for requests that set none (default %(default)s)",
    )
    args = p.parse_args(argv)
    try:
        serve(args.host, args.port, args.upstream, args.temperature).serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
