"""The real client path (VLLMClient -> OpenAI SDK -> HTTP -> parse_response -> scorer) against a stdlib stub of a
vLLM server. The stub answers like vLLM with the muse_glimmer parsers: reasoning in `message.reasoning`, the answer
in `content`, tool calls in `tool_calls` with JSON-string arguments. It also records each request body, so the test
can check what we send."""

import asyncio
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from geneval.client import VLLMClient, build_request
from geneval.config import BENCHES
from geneval.data import bfcl_item, gsm8k_item
from geneval.scorers import score

SEEN = []


class Stub(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, obj, code=200):
        raw = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path.endswith("/models"):
            return self._send({"object": "list", "data": [{"id": "glimmer-base", "object": "model"},
                                                          {"id": "ecg-lora", "object": "model"}]})
        self._send({"error": "nope"}, 404)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        SEEN.append(body)
        msg = {"role": "assistant", "content": "So \\boxed{3}.", "reasoning": "2 + 1 = 3", "tool_calls": []}
        finish = "stop"
        if body.get("tools"):
            msg = {"role": "assistant", "content": None, "reasoning": "use the tool", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "math_factorial", "arguments": '{"number": 5}'}}]}
            finish = "tool_calls"
        self._send({"id": "x", "object": "chat.completion", "created": 0, "model": body["model"],
                    "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                    "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}})


@pytest.fixture(scope="module")
def server():
    httpd = HTTPServer(("127.0.0.1", 0), Stub)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}/v1"
    httpd.shutdown()


def test_client_roundtrip(server):
    SEEN.clear()
    client = VLLMClient(server, concurrency=4)
    gsm = gsm8k_item({"question": "1+2?", "answer": "#### 3"}, 0)
    fn = {"id": "simple_1", "question": [[{"role": "user", "content": "5!"}]], "function": [{
        "name": "math.factorial", "description": "d",
        "parameters": {"type": "dict", "properties": {"number": {"type": "integer"}}, "required": ["number"]}}]}
    tool = bfcl_item(fn, {"id": "simple_1", "ground_truth": [{"math.factorial": {"number": [5]}}]}, "simple")

    async def go():
        assert sorted(await client.models()) == ["ecg-lora", "glimmer-base"]
        r1 = await client.complete(build_request("glimmer-base", gsm, 0, 8192, "recommended", "high"))
        r2 = await client.complete(build_request("ecg-lora", tool, 1, 8192, "recommended", "high"))
        return r1, r2

    r1, r2 = asyncio.run(go())
    assert r1["content"] == "So \\boxed{3}." and r1["reasoning"] == "2 + 1 = 3" and r1["completion_tokens"] == 7
    assert score(BENCHES["gsm8k"], gsm, r1)["score"] == 1.0
    assert r2["tool_calls"] == [{"name": "math_factorial", "arguments": {"number": 5}}]  # gs.parse_reply decodes JSON
    assert score(BENCHES["bfcl"], tool, r2)["score"] == 1.0
    sent = SEEN[0]
    assert sent["model"] == "glimmer-base" and sent["temperature"] == 1.0 and sent["top_p"] == 0.95
    assert sent["top_k"] == 64 and sent["reasoning_effort"] == "high" and sent["min_p"] == 0.0
    assert isinstance(sent["seed"], int) and "tools" not in sent
    assert SEEN[1]["tools"][0]["function"]["name"] == "math_factorial" and SEEN[1]["tool_choice"] == "auto"


@pytest.mark.skipif(os.environ.get("GENEVAL_NET") != "1", reason="needs the datasets (GENEVAL_NET=1)")
def test_run_against_stub(server, tmp_path):
    from geneval import run

    run.main(["--model", "base,lora", "--seeds", "2", "--bench", "gsm8k", "--limit", "5", "--server", server,
              "--out", str(tmp_path)])
    for tag in ("base", "lora"):
        rows = [json.loads(x) for x in (tmp_path / tag / "gsm8k.jsonl").read_text().splitlines()]
        assert len(rows) == 10 and all(r["reasoning_chars"] > 0 and r["completion_tokens"] == 7 for r in rows)
        assert json.loads((tmp_path / tag / "meta.json").read_text())["served_name"] in ("glimmer-base", "ecg-lora")
