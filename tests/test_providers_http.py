"""Exercise the real Anthropic/OpenAI client code paths against a local fake server that
speaks each wire format. This proves request building + response parsing, NOT model quality."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from ablate.config import ModelSpec
from ablate.core import Tool, menu_names
from ablate.providers import make_provider

SEEN = []


class H(BaseHTTPRequestHandler):
    reject_temp = False

    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        SEEN.append((self.path, body))
        if H.reject_temp and "temperature" in body:
            self._send(400, {"type": "error", "error": {"type": "invalid_request_error", "message": "temperature is not supported"}})
            return
        first = body["tools"][0] if body.get("tools") else None
        if self.path.endswith("/messages"):
            if first:
                out = {"id": "m", "type": "message", "role": "assistant", "model": "x", "stop_reason": "tool_use",
                       "content": [{"type": "tool_use", "id": "t1", "name": first["name"], "input": {"a": "1"}}],
                       "usage": {"input_tokens": 321, "output_tokens": 5}}
            else:
                out = {"id": "m", "type": "message", "role": "assistant", "model": "x", "stop_reason": "end_turn",
                       "content": [{"type": "text", "text": "OK"}], "usage": {"input_tokens": 3, "output_tokens": 1}}
        else:
            msg = {"role": "assistant", "content": "OK"}
            if first:
                msg = {"role": "assistant", "content": None, "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": first["function"]["name"], "arguments": "{\"a\": \"1\"}"}}]}
            out = {"id": "c", "object": "chat.completion", "created": 1, "model": "x",
                   "choices": [{"index": 0, "finish_reason": "stop", "message": msg}],
                   "usage": {"prompt_tokens": 222, "completion_tokens": 3, "total_tokens": 225}}
        self._send(200, out)

    def _send(self, code, obj):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


@pytest.fixture
def server():
    SEEN.clear()
    H.reject_temp = False
    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()


TOOLS = [Tool("srv", "alpha", "Does alpha.", {"type": "object", "properties": {"a": {"type": "string"}}}),
         Tool("srv", "beta", "Does beta.", {"type": "object", "properties": {}})]


def test_anthropic_choose_and_complete(server, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", server)
    p = make_provider(ModelSpec(provider="anthropic", name="m"))
    c = p.choose("sys", "do alpha", TOOLS, 0)
    assert c.error is None and c.api_name == menu_names(TOOLS)["srv.alpha"] and c.input_tokens == 321
    path, body = SEEN[0]
    assert body["tool_choice"] == {"type": "any"} and len(body["tools"]) == 2
    assert p.complete("s", "u").strip() == "OK"


def test_anthropic_drops_rejected_temperature(server, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", server)
    H.reject_temp = True
    p = make_provider(ModelSpec(provider="anthropic", name="m", temperature=0.7))
    c = p.choose("sys", "do alpha", TOOLS, 0)
    assert c.error is None and p.temperature is None


def test_openai_compatible(server, monkeypatch):
    monkeypatch.setenv("FAKE_KEY", "test-key")
    p = make_provider(ModelSpec(provider="openai", name="m", base_url=server, api_key_env="FAKE_KEY"))
    c = p.choose("sys", "do alpha", TOOLS, 0)
    assert c.error is None and c.api_name == menu_names(TOOLS)["srv.alpha"] and c.input_tokens == 222
    assert SEEN[0][1]["tool_choice"] == "required"
    assert p.complete("s", "u").strip() == "OK"


def test_missing_key_message_never_leaks(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(RuntimeError) as e:
        make_provider(ModelSpec(provider="anthropic", name="m"))
    assert "ANTHROPIC_API_KEY" in str(e.value)


def test_ollama_refuses_menu_bigger_than_context():
    p = make_provider(ModelSpec(provider="ollama", name="m", num_ctx=100))
    c = p.choose("sys", "do alpha", TOOLS, 0)
    assert c.error and "num_ctx" in c.error


def test_config_reads_num_ctx(tmp_path):
    from ablate.config import load_config
    p = tmp_path / "a.yaml"
    p.write_text("servers: [{name: s, manifest: m.json}]\nmodel: {provider: ollama, name: m, num_ctx: 16384}\n", encoding="utf-8")
    assert load_config(p).model.num_ctx == 16384
