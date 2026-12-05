"""Talking to Ollama's native HTTP API (stdlib only)."""

import json
import socket
import threading
from http.server import BaseHTTPRequestHandler
from http.server import ThreadingHTTPServer

import pytest

from localmode import ollama


class FakeOllama(BaseHTTPRequestHandler):
    requests: list = []

    def log_message(self, *a):
        pass

    def _json(self, body):
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/api/version":
            self._json({"version": "0.13.3"})
        elif self.path == "/api/tags":
            self._json({"models": [{"name": "qwen2.5:7b", "size": 4_683_087_332}]})
        else:
            self.send_error(404)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeOllama.requests.append((self.path, body))
        self._json({"done": True})


@pytest.fixture
def fake():
    FakeOllama.requests = []
    srv = ThreadingHTTPServer(("127.0.0.1", 0), FakeOllama)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def closed_port_url():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return f"http://127.0.0.1:{s.getsockname()[1]}"


def test_running_detection(fake):
    assert ollama.is_running(fake)
    assert not ollama.is_running(closed_port_url())


def test_local_models(fake):
    assert ollama.local_models(fake) == {"qwen2.5:7b": 4_683_087_332}


def test_warm_keeps_the_model_resident(fake):
    ollama.warm(fake, "qwen2.5:7b")
    path, body = FakeOllama.requests[-1]
    assert body["model"] == "qwen2.5:7b"
    assert body["keep_alive"] == -1
    assert path in ("/api/chat", "/api/generate")


def test_pin_and_unload(fake):
    ollama.pin(fake, "qwen2.5:7b")
    ollama.unload(fake, "qwen2.5:7b")
    (_, pin), (_, unload) = FakeOllama.requests
    assert pin["keep_alive"] == -1 and unload["keep_alive"] == 0
