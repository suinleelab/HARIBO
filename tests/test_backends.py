"""The vLLM/OpenAI-compatible backend against a local mock server (no GPU needed)."""
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from haribo.llm import make_llm, resolve, tag_of  # noqa: E402

SEEN = []


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        SEEN.append((self.server.server_port, body))
        out = {"id": "x", "object": "chat.completion", "created": 0, "model": body["model"],
               "choices": [{"index": 0, "finish_reason": "stop", "message": {
                   "role": "assistant", "content": "<think>hmm</think>Solution: 1. IFNG"}}],
               "usage": {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10}}
        data = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


def _serve():
    s = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    return s


def test_openai_compat_roundrobin_and_qwen3_thinking_off():
    a, b = _serve(), _serve()
    url = f"http://127.0.0.1:{a.server_port}/v1,http://127.0.0.1:{b.server_port}/v1"
    llm = make_llm("qwen3-8b", base_url=url)
    SEEN.clear()
    for _ in range(4):
        assert llm.chat("hi", system="sys", temperature=0.0) == "Solution: 1. IFNG"
    ports = [p for p, _ in SEEN]
    assert sorted(set(ports)) == sorted([a.server_port, b.server_port]) and ports[0] != ports[1]
    body = SEEN[0][1]
    assert body["model"] == "Qwen/Qwen3-8B" and body["temperature"] == 0.0
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert body["messages"][0] == {"role": "system", "content": "sys"}
    assert llm.usage.as_dict()["requests"] == 4 and llm.usage.input_tokens == 28
    a.shutdown(); b.shutdown()


def test_presets_resolve():
    assert resolve("qwen2.5-7b")["model"] == "Qwen/Qwen2.5-7B-Instruct"
    assert resolve("sonnet-5") == {"backend": "anthropic", "model": "claude-sonnet-5"}
    assert resolve("claude-opus-5-5")["backend"] == "anthropic"
    assert resolve("meta-llama/Llama-3.1-8B-Instruct")["backend"] == "vllm"
    assert tag_of("meta-llama/Llama-3.1-8B-Instruct") == "llama-3.1-8b-instruct"
