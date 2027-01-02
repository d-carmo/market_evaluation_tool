import json
import subprocess

import pytest
from pydantic import BaseModel

from ai import client
from config import load_config
from data.exceptions import AIError
from dataclasses import replace


class Shape(BaseModel):
    n: int


@pytest.fixture
def config():
    return replace(load_config(), ai_base_url="", ai_api_key="", ai_model="", ai_command="claude")


def _local(monkeypatch, replies):
    calls = []

    def run(command, **kwargs):
        calls.append((command, kwargs))
        return subprocess.CompletedProcess(command, 0, stdout=json.dumps(replies[len(calls) - 1]), stderr="")
    monkeypatch.setattr(client.shutil, "which", lambda name: f"/bin/{name}")
    monkeypatch.setattr(client.subprocess, "run", run)
    return calls


def test_local_is_the_default_and_gets_no_tools(config, monkeypatch):
    monkeypatch.setenv("CLAUDECODE", "1")
    calls = _local(monkeypatch, [{"is_error": False, "structured_output": {"n": 4}}])
    assert client.ask(config, "sys", "a prompt", Shape).n == 4
    command, kwargs = calls[0]
    assert command[command.index("--tools") + 1] == ""
    assert "a prompt" == kwargs["input"] and "a prompt" not in command
    assert "CLAUDECODE" not in kwargs["env"]


def test_bad_answers_are_sent_back_with_the_problem(config, monkeypatch):
    calls = _local(monkeypatch, [{"result": "sorry"}, {"result": 'Here: {"n": 1}'}, {"structured_output": {"n": 2}}])
    answer = client.ask(config, "s", "p", Shape, lambda a: ["must be even"] if a.n % 2 else [])
    assert answer.n == 2 and len(calls) == 3
    assert "must be even" in calls[2][1]["input"]


def test_gives_up_after_repeated_bad_answers(config, monkeypatch):
    _local(monkeypatch, [{"structured_output": {"n": 1}}] * 3)
    with pytest.raises(AIError, match="wrong"):
        client.ask(config, "s", "p", Shape, lambda a: ["wrong"])


def test_missing_program_and_failed_run_are_explained(config, monkeypatch):
    monkeypatch.setattr(client.shutil, "which", lambda name: None)
    with pytest.raises(AIError, match="AI_BASE_URL"):
        client.ask(config, "s", "p", Shape)
    _local(monkeypatch, [{"is_error": True, "result": "Not logged in"}])
    with pytest.raises(AIError, match="Not logged in"):
        client.ask(config, "s", "p", Shape)


def test_url_or_key_switches_to_the_api(config, monkeypatch):
    """Against a real local server, so the address, key and body are what the SDK truly sends."""
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer
    seen = {}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            seen.update(path=self.path, key=self.headers["x-api-key"], bearer=self.headers["Authorization"],
                        body=json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            events = [
                {"type": "message_start", "message": {
                    "id": "m", "type": "message", "role": "assistant", "model": "x", "content": [],
                    "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 1, "output_tokens": 1}}},
                {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
                {"type": "content_block_delta", "index": 0,
                 "delta": {"type": "text_delta", "text": '```json\n{"n": 7}\n```'}},
                {"type": "content_block_stop", "index": 0},
                {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                 "usage": {"output_tokens": 5}},
                {"type": "message_stop"}]
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for e in events:
                self.wfile.write(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n".encode())

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        there = replace(config, ai_base_url=f"http://127.0.0.1:{server.server_port}", ai_api_key="k", ai_model="other")
        assert client.ask(there, "sys", "p", Shape).n == 7
    finally:
        server.shutdown()
    assert seen["path"] == "/v1/messages" and seen["key"] == "k" and seen["bearer"] == "Bearer k" and seen["body"]["model"] == "other"
    assert client.uses_api(replace(config, ai_api_key="k")) and not client.uses_api(config)
