"""LLM shim: re-chunks the OpenAI-compatible SSE stream at word ends.

gradbot forwards LLM text to TTS only when its buffer ends with a space or
punctuation. Ollama's tokens carry their space in front (" often"), so the
buffer only ends at punctuation and the first words reach TTS at the first
comma or full stop (~1 s of tokens). The shim moves each token's trailing
partial word to the next chunk so every chunk ends at a word boundary.
"""

import json

from localmode.llm_shim import Rechunker


def sse(content=None, finish=None, tool_calls=None, role=None) -> bytes:
    delta = {}
    if role:
        delta["role"] = role
    if content is not None:
        delta["content"] = content
    if tool_calls:
        delta["tool_calls"] = tool_calls
    choice = {"index": 0, "delta": delta, "finish_reason": finish}
    return b"data: " + json.dumps({"choices": [choice]}).encode() + b"\n"


def contents(lines: list[bytes]) -> list[str]:
    out = []
    for line in lines:
        if line.startswith(b"data: {"):
            delta = json.loads(line[6:])["choices"][0]["delta"]
            out.append(delta.get("content"))
    return out


def run(lines: list[bytes]) -> list[bytes]:
    r = Rechunker()
    return [r.feed(line) for line in lines]


def test_each_chunk_ends_at_a_word_boundary():
    out = run(
        [
            sse("Paris", role="assistant"),
            sse(" is"),
            sse(" a"),
            sse(" city"),
            sse(","),
            sse(" known"),
            sse(None, finish="stop"),
            b"data: [DONE]\n",
        ]
    )
    assert contents(out) == ["", "Paris ", "is ", "a ", "", "city, ", "known"]
    assert "".join(c or "" for c in contents(out)) == "Paris is a city, known"
    assert out[-1] == b"data: [DONE]\n"


def test_held_text_is_flushed_before_a_tool_call():
    call = [{"index": 0, "id": "c1", "function": {"name": "sell_sword"}}]
    out = run([sse("Done"), sse(None, tool_calls=call)])
    assert contents(out) == ["", "Done"]
    assert json.loads(out[1][6:])["choices"][0]["delta"]["tool_calls"] == call


def test_held_text_is_flushed_at_done_without_a_finish_chunk():
    out = run([sse("Paris", role="assistant"), sse(" is"), b"data: [DONE]\n"])
    flushed = b"".join(out[2:]).split(b"\n")
    assert "".join(c or "" for c in contents(out[:2])) == "Paris "
    assert contents([flushed[0]]) == ["is"]
    assert flushed[-2:] == [b"data: [DONE]", b""]


def test_held_text_is_flushed_at_end_of_stream():
    r = Rechunker()
    out = [r.feed(line) for line in [sse("Paris"), sse(" is")]]
    tail = r.finish()
    assert "".join(c or "" for c in contents(out + tail.splitlines(True))) == (
        "Paris is"
    )
    assert Rechunker().finish() == b""


def test_non_stream_lines_pass_through_unchanged():
    lines = [b": keep-alive\n", b"\n", b'{"object": "list"}\n']
    assert run(lines) == lines


def test_shim_proxies_streams_and_plain_requests_over_http():
    import threading
    import urllib.request
    from http.server import BaseHTTPRequestHandler
    from http.server import ThreadingHTTPServer

    from localmode.llm_shim import serve

    seen = {}

    class Upstream(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            body = b'{"version": "0.12.0"}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            n = int(self.headers["content-length"])
            seen["body"] = json.loads(self.rfile.read(n))
            seen["auth"] = self.headers.get("authorization")
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for line in [sse("Hi"), sse(" there"), sse(None, finish="stop")]:
                self.wfile.write(line + b"\n")
            self.wfile.write(b"data: [DONE]\n\n")

    up = ThreadingHTTPServer(("127.0.0.1", 0), Upstream)
    shim = serve("127.0.0.1", 0, f"http://127.0.0.1:{up.server_port}")
    for srv in (up, shim):
        threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        base = f"http://127.0.0.1:{shim.server_port}"
        with urllib.request.urlopen(f"{base}/api/version") as r:
            assert json.load(r) == {"version": "0.12.0"}
        req = urllib.request.Request(
            f"{base}/v1/chat/completions",
            data=json.dumps({"model": "m", "stream": True}).encode(),
            headers={"Content-Type": "application/json", "Authorization": "Bearer x"},
        )
        with urllib.request.urlopen(req) as r:
            lines = r.read().splitlines(keepends=True)
        assert seen == {"body": {"model": "m", "stream": True}, "auth": "Bearer x"}
        assert contents(lines) == ["", "Hi ", "there"]
        assert lines[-2:] == [b"data: [DONE]\n", b"\n"]
    finally:
        up.shutdown()
        shim.shutdown()
