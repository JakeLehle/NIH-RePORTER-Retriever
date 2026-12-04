"""Shared test fixtures: a fake Ollama server (no model needed).

Answers:
  GET  /api/tags   installed models
  POST /api/chat   grant digests (format=json), flashcard content (system prompt
                   mentions "flashcard"), portfolio syntheses
  POST /api/embed  deterministic vectors derived from a hash of each input text
"""

import glob
import hashlib
import json
import os
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

# In containers that ship a Chromium (e.g. /opt/pw-browsers), use it directly so tests
# never try to download one.
_pre = sorted(glob.glob("/opt/pw-browsers/chromium-*/chrome-linux*/chrome"))
if _pre and "PLAYWRIGHT_CHROMIUM" not in os.environ:
    os.environ["PLAYWRIGHT_CHROMIUM"] = _pre[-1]

GRANT_ID = re.compile(r"\b[A-Z][A-Z0-9]{2}[A-Z]{2}\d{6}\b")


def fake_vector(text: str, dim: int = 32) -> list[float]:
    """Deterministic pseudo-embedding; texts sharing a 'topic:' tag share a component."""
    out = []
    seed = hashlib.sha256(text.encode()).digest()
    while len(out) < dim:
        seed = hashlib.sha256(seed).digest()
        out.extend((b - 127.5) / 127.5 for b in seed)
    vec = out[:dim]
    m = re.search(r"topic:(\w+)", text)
    if m:  # planted cluster structure for network tests
        topic = hashlib.sha256(m.group(1).encode()).digest()
        for i in range(dim):
            vec[i] += 3.0 * ((topic[i % len(topic)] - 127.5) / 127.5)
    return vec


class FakeOllama(BaseHTTPRequestHandler):
    calls: list = []
    card_override: dict = {}   # merged into flashcard replies (tests set this)

    def log_message(self, *args):
        pass

    def _send(self, obj, status=200):
        body = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._send({"models": [{"name": "fake-model:latest"}, {"name": "nothink-model:latest"},
                               {"name": "nomic-embed-text:latest"}]})

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeOllama.calls.append(req)
        if self.path.startswith("/api/embed"):
            texts = req["input"] if isinstance(req["input"], list) else [req["input"]]
            self._send({"model": req["model"], "embeddings": [fake_vector(t) for t in texts]})
            return
        if req["model"].startswith("nothink") and "think" in req:
            self._send({"error": f'"{req["model"]}" does not support thinking'}, status=400)
            return
        system = req["messages"][0]["content"]
        user = req["messages"][-1]["content"]
        if "flashcard" in system.lower():
            ids = list(dict.fromkeys(GRANT_ID.findall(user)))
            content = {
                "focus": "Functional genomics of noncoding variants and gene regulation.",
                "core_questions": ["How do noncoding variants change enhancer activity?",
                                   "Which genes do disease enhancers regulate?",
                                   "How is 3D genome structure linked to function?"],
                "models_approaches": ["MPRA", "CRISPR screens", "single-cell multiome",
                                      "iPSC-derived cells", "deep learning models"],
                "themes": ["Variant effects", "Enhancer–gene links", "Genome structure"],
                "example_grants": [{"id": i, "title": "Example", "why": "Representative"}
                                   for i in ids[:2]],
                "quiz": [{"q": "Which assay measures thousands of enhancers at once?", "a": "MPRA"},
                         {"q": "Which perturbation links enhancers to genes?", "a": "CRISPRi screens"},
                         {"q": "Main cell model?", "a": "iPSC-derived cell types"}],
            }
            content.update(FakeOllama.card_override)
            self._send({"message": {"role": "assistant", "content": json.dumps(content)}})
            return
        if req.get("format") == "json":
            content = "<think>hmm</think>" + json.dumps({
                "research_question": "How do variants change regulation?",
                "specific_aims": ["Aim 1", "Aim 2"], "approach": "MPRA and CRISPR screens",
                "methods_and_technologies": ["MPRA"], "model_systems": ["iPSC"],
                "research_area": ["genomics"], "outputs": ["catalog"], "keywords": ["enhancer"]})
        elif "ANALYST NOTES" in user or "GRANT DIGESTS" in user:
            ids = [w.strip("[]") for w in user.split() if w.startswith("[") and w.endswith("]")]
            content = f"## Portfolio overview\nCites {ids[0] if ids else ''} and [R01ZZ999999].\n"
        else:
            content = "### partial notes"
        self._send({"message": {"role": "assistant", "content": content}})


@pytest.fixture
def ollama():
    FakeOllama.calls = []
    FakeOllama.card_override = {}
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeOllama)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server.server_address[1]
    server.shutdown()
