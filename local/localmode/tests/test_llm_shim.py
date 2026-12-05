"""LLM shim: re-chunks the OpenAI-compatible SSE stream at word ends.

gradbot forwards LLM text to TTS only when its buffer ends with a space or
punctuation. Ollama's tokens carry their space in front (" often"), so the
buffer only ends at punctuation and the first words reach TTS at the first
comma or full stop (~1 s of tokens). The shim moves each token's trailing
partial word to the next chunk so every chunk ends at a word boundary.
"""

import json

from localmode.llm_shim import Rechunker
from localmode.llm_shim import ToolCallRecovery
from localmode.llm_shim import rewrite_request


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
            for line in reply + [sse(None, finish="stop")]:
                self.wfile.write(line + b"\n")
            self.wfile.write(b"data: [DONE]\n\n")

    reply = [sse("Hi"), sse(" there")]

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

        # With the request's tools, a tool call written as text arrives as
        # a tool call.
        reply[:] = [sse("Fine."), sse(" call_manager"), sse('{"reason": "asked"}')]
        tools = [{"type": "function", "function": {"name": "call_manager"}}]
        req = urllib.request.Request(
            f"{base}/v1/chat/completions",
            data=json.dumps({"model": "m", "stream": True, "tools": tools}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req) as r:
            lines = r.read().splitlines(keepends=True)
        assert "".join(c or "" for c in contents(lines)) == "Fine. "
        events = [json.loads(x[6:]) for x in lines if x.startswith(b"data: {")]
        deltas = [e["choices"][0]["delta"] for e in events]
        [tc] = [t for d in deltas if "tool_calls" in d for t in d["tool_calls"]]
        assert tc["function"]["name"] == "call_manager"
        assert json.loads(tc["function"]["arguments"]) == {"reason": "asked"}
    finally:
        up.shutdown()
        shim.shutdown()


SHOP_TOOLS = ["call_manager", "sell_sword", "apply_discount"]


def recover(tokens: list[str], tools=SHOP_TOOLS) -> tuple[str, list[dict]]:
    """Stream `tokens` through ToolCallRecovery: (text, tool calls) out."""
    r = ToolCallRecovery(tools)
    lines = [sse(t) for t in tokens] + [sse(None, finish="stop"), b"data: [DONE]\n"]
    out = [x for line in lines for x in r.feed(line)]
    text, calls = "", []
    for line in out:
        if line.startswith(b"data: {"):
            delta = json.loads(line[6:])["choices"][0]["delta"]
            text += delta.get("content") or ""
            calls += delta.get("tool_calls") or []
    assert out[-1] == b"data: [DONE]\n"
    return text, calls


def call(name: str, args: dict) -> tuple[str, dict]:
    return name, args


def calls_of(calls: list[dict]) -> list[tuple[str, dict]]:
    for c in calls:
        assert c["id"] and c["type"] == "function" and "index" in c
    return [
        (c["function"]["name"], json.loads(c["function"]["arguments"])) for c in calls
    ]


def test_tool_call_written_as_text_becomes_a_tool_call():
    # qwen2.5:3b, fantasy_shop attendant (trace 2026-12-05):
    # content 'Call manager:{"reason":"customer insists"}', no tool_calls.
    text, calls = recover(
        ["Call", " manager", ':{"', "reason", '":"', "customer insists", '"}']
    )
    assert text == ""
    assert calls_of(calls) == [call("call_manager", {"reason": "customer insists"})]


def test_text_before_a_written_tool_call_is_still_spoken():
    # qwen2.5:7b: 'Very well. Call_manager{"reason": "customer insists ..."}'
    text, calls = recover(["Very", " well.", " Call", "_manager", '{"reason": "x"}'])
    assert text == "Very well. "
    assert calls_of(calls) == [call("call_manager", {"reason": "x"})]


def test_qwen_tool_call_tags_left_in_the_text_become_a_tool_call():
    text, calls = recover(
        [
            "Deal.",
            " <tool_call>",
            '\n{"name": "sell_sword", "arguments": {"final_price": 100}}',
            "\n</tool_call>",
        ]
    )
    assert text == "Deal. "
    assert calls_of(calls) == [call("sell_sword", {"final_price": 100})]


def test_braces_after_an_unknown_name_stay_text():
    text, calls = recover(["Dragonbane", '{"x": 1}', " indeed"])
    assert (text, calls) == ('Dragonbane{"x": 1} indeed', [])


def test_words_that_start_like_a_tool_name_stay_text():
    tokens = ["Call", " me", " a", " seller", ", but", " apply", " yourself."]
    assert recover(tokens) == ("Call me a seller, but apply yourself.", [])


def test_unfinished_written_tool_call_is_released_as_text():
    text, calls = recover(["Fine.", " call_manager", '{"reason": '])
    assert (text, calls) == ('Fine. call_manager{"reason": ', [])


def test_real_tool_calls_pass_through():
    r = ToolCallRecovery(SHOP_TOOLS)
    tc = [{"index": 0, "id": "c1", "function": {"name": "sell_sword"}}]
    line = sse(None, tool_calls=tc)
    assert r.feed(line) == [line]


def test_think_false_becomes_reasoning_effort_none():
    # Ollama's /v1 endpoint ignores Ollama's native "think" flag: qwen3 then
    # thinks into delta.reasoning, gradbot sees empty content and stalls.
    body = {"model": "qwen3:8b", "think": False, "messages": [], "stream": True}
    assert rewrite_request(body) == {
        "model": "qwen3:8b",
        "reasoning_effort": "none",
        "messages": [],
        "stream": True,
    }


def test_requests_without_think_keep_their_fields():
    body = {"model": "qwen2.5:3b", "messages": [{"role": "user", "content": "hi"}]}
    out = rewrite_request(dict(body))
    assert {k: out[k] for k in body} == body
    assert "think" not in out and "reasoning_effort" not in out


def test_requests_without_temperature_get_the_local_default():
    # gradbot sends no temperature; Ollama then uses the model's own (0.7
    # for qwen2.5), at which the small models often act out a tool call
    # instead of making it.
    out = rewrite_request({"model": "qwen2.5:3b", "messages": []}, temperature=0.2)
    assert out["temperature"] == 0.2


def test_a_temperature_set_by_the_caller_is_kept():
    body = {"model": "m", "messages": [], "temperature": 0.9}
    assert rewrite_request(body, temperature=0.2)["temperature"] == 0.9
