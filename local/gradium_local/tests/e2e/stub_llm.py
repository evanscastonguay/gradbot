"""Tiny OpenAI-compatible LLM for the end-to-end test.

Streaming chat completions (SSE). Script:
- no tool result yet and a user message present -> one `get_time` tool call
- a tool result present -> canned spoken answer
- otherwise -> short greeting
Every request body is recorded in `requests`.
"""

from __future__ import annotations

import json

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.responses import StreamingResponse
from starlette.routing import Route

TOOL_NAME = "get_time"
TOOL_ARGS = '{"timezone": "UTC"}'
ANSWER = "It is twelve o'clock. Anything else I can do?"
GREETING = "Hi there."


def _chunk(delta: dict, finish: str | None = None) -> str:
    body = {
        "id": "chatcmpl-stub",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "stub",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }
    return f"data: {json.dumps(body)}\n\n"


def _text_events(text: str):
    yield _chunk({"role": "assistant", "content": ""})
    for i, word in enumerate(text.split()):
        yield _chunk({"content": word if i == 0 else " " + word})
    yield _chunk({}, "stop")
    yield "data: [DONE]\n\n"


def _tool_events():
    yield _chunk(
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "index": 0,
                    "id": "call_stub_1",
                    "type": "function",
                    "function": {"name": TOOL_NAME, "arguments": ""},
                }
            ],
        }
    )
    half = len(TOOL_ARGS) // 2
    for part in (TOOL_ARGS[:half], TOOL_ARGS[half:]):
        yield _chunk({"tool_calls": [{"index": 0, "function": {"arguments": part}}]})
    yield _chunk({}, "tool_calls")
    yield "data: [DONE]\n\n"


def create_stub_llm():
    requests: list[dict] = []

    async def completions(request: Request):
        body = await request.json()
        requests.append(body)
        messages = body.get("messages", [])
        roles = [m.get("role") for m in messages]
        if "tool" in roles:
            events = _text_events(ANSWER)
        elif "user" in roles:
            events = _tool_events()
        else:
            events = _text_events(GREETING)
        return StreamingResponse(events, media_type="text/event-stream")

    async def models(request: Request):
        data = [{"id": "stub", "object": "model"}]
        return JSONResponse({"object": "list", "data": data})

    app = Starlette(
        routes=[
            Route("/v1/chat/completions", completions, methods=["POST"]),
            Route("/v1/models", models),
        ]
    )
    app.state.requests = requests
    return app
