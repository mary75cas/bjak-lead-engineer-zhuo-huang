"""MOCK OpenAI-compatible server for offline demos and plumbing tests. It is NOT a language model.

It implements POST /v1/chat/completions the way backend/app/agent.py calls it, and "answers" by copying the
passage sentences that best overlap the question, citing the passage they came from. Use it to see the
LLM-mode UI (badge, token usage, citation validation) without an API key or credit:

    python tools/mock_openai_server.py                       # listens on 127.0.0.1:9999
    OPENAI_API_KEY=mock OPENAI_BASE_URL=http://127.0.0.1:9999/v1 uvicorn app.main:app --app-dir backend

Anything measured against it says nothing about a real model's quality, cost or latency.
Stdlib only. Tests can set `FORCE` to (status, json_payload) or to the string "badjson" to simulate provider failures.
"""
from __future__ import annotations

import json
import re
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer

BLOCK = re.compile(r"\[([^\]\n]+)\] \(([^\n]*)\)\n<<<\n(.*?)\n>>>", re.S)
WORD = re.compile(r"[a-z0-9][a-z0-9#+.]*")
STOP = set("a an the of in on at for to and or with is are was were what which who how did does do has have zhuo huang his he".split())


CALLS = 0     # number of requests served (tests assert the circuit breaker stops calling)
FORCE = None  # tests: (status, payload) to return an error, or "badjson" for a 200 with non-JSON content


def words(text: str) -> set[str]:
    return {w.strip(".") for w in WORD.findall(text.lower())} - STOP


def answer(user: str) -> dict:
    question = user.rsplit("Question:", 1)[-1].strip()
    q = words(question)
    scored = []
    for cid, _meta, text in BLOCK.findall(user):
        for sent in (s.strip() for line in text.splitlines() for s in re.split(r"(?<=[.!?])(?<!Sr\.)\s+", line) if s.strip()):
            overlap = len(q & words(sent))
            if overlap:
                scored.append((overlap, cid, sent))
    scored.sort(key=lambda t: -t[0])
    if not scored or scored[0][0] < 1:
        return {"refuse": True, "claims": []}
    return {"refuse": False, "claims": [{"text": s, "citations": [c]} for _, c, s in scored[:3]]}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):  # quiet
        pass

    def do_POST(self):
        global CALLS
        CALLS += 1
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        user = body["messages"][-1]["content"]
        status, payload = 200, None
        if isinstance(FORCE, tuple):
            status, payload = FORCE
        else:
            content = "this is not json" if FORCE == "badjson" else json.dumps(answer(user))
            n_in = sum(len(m["content"]) for m in body["messages"]) // 4
            payload = {"choices": [{"message": {"role": "assistant", "content": content}}],
                       "usage": {"prompt_tokens": n_in, "completion_tokens": max(1, len(content) // 4)}}
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 9999
    print(f"MOCK OpenAI server on http://127.0.0.1:{port}/v1 (not a real model)")
    HTTPServer(("127.0.0.1", port), Handler).serve_forever()
