"""LLM shim: pass-through to Ollama that re-chunks streamed text at word ends.

gradbot forwards LLM text to TTS only when its buffer ends with a space or
punctuation (gradbot_lib multiplex.rs, llm_to_tts). Ollama streams tokens
with the space in front (" often"), so that buffer ends only at punctuation:
the first words reach TTS at the first comma or full stop, ~1 s of tokens
into the reply. The shim holds each chunk's trailing partial word until the
next chunk, so every chunk ends at a word boundary and gradbot streams word
by word (one token of delay). Everything else passes through unchanged.

    python -m localmode.llm_shim --port 11435 --upstream http://127.0.0.1:11434

stdlib only; one thread per request.
"""

from __future__ import annotations

import argparse
import json
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler
from http.server import ThreadingHTTPServer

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


def make_handler(upstream: str):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args) -> None:
            pass

        def _forward(self) -> None:
            n = int(self.headers.get("content-length") or 0)
            body = self.rfile.read(n) if n else None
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
                rechunk = Rechunker()
                while line := resp.readline():
                    out = rechunk.feed(line)
                    self.wfile.write(b"%x\r\n%s\r\n" % (len(out), out))
                    self.wfile.flush()
                if out := rechunk.finish():
                    self.wfile.write(b"%x\r\n%s\r\n" % (len(out), out))
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()

        do_GET = do_POST = do_DELETE = _forward

    return Handler


def serve(host: str, port: int, upstream: str) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((host, port), make_handler(upstream.rstrip("/")))
    server.daemon_threads = True
    return server


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--upstream", required=True)
    args = p.parse_args(argv)
    try:
        serve(args.host, args.port, args.upstream).serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
