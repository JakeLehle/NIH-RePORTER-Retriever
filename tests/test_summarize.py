"""Summarisation tests against a fake Ollama server (no model needed)."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from nih_reporter.landscape import build_grant_file, check_grant_files
from nih_reporter.llm import LLMError, OllamaClient, parse_json_reply
from nih_reporter.summarize import chunk_blocks, summarize_portfolio

DATA = Path(__file__).parent / "data"


class FakeOllama(BaseHTTPRequestHandler):
    calls: list = []

    def log_message(self, *args):
        pass

    def _send(self, obj):
        body = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._send({"models": [{"name": "fake-model:latest"}, {"name": "nothink-model:latest"}]})

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeOllama.calls.append(req)
        if req["model"].startswith("nothink") and "think" in req:
            body = json.dumps({"error": f'"{req["model"]}" does not support thinking'}).encode()
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        user = req["messages"][-1]["content"]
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
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeOllama)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server.server_address[1]
    server.shutdown()


def _grant_file(tmp_path):
    gf = tmp_path / "grants" / "po_test.json"
    build_grant_file(DATA / "raw_po.json", gf)
    check_grant_files([gf], [DATA / "raw_po.json"], tmp_path / "grants" / "manifest.json")
    return gf


def test_summarize_portfolio(tmp_path, ollama):
    gf = _grant_file(tmp_path)
    cfg = {"ollama": {"model": "fake-model", "port": ollama}, "max_chars_per_call": 60000}
    out = tmp_path / "summaries"
    res = summarize_portfolio(gf, out / "po_test.json", out / "po_test.md", cfg,
                              cache_dir=out / "cache", manifest=tmp_path / "grants" / "manifest.json")
    n = len(res["grant_digests"])
    assert n == 3
    assert all(d["approach"] == "MPRA and CRISPR screens" for d in res["grant_digests"])
    assert res["cited_ids_not_in_portfolio"] == ["R01ZZ999999"]
    md = (out / "po_test.md").read_text()
    assert "## Portfolio overview" in md and "R01ZZ999999" in md and "Appendix" in md
    assert len(FakeOllama.calls) == n + 1  # n digests + 1 synthesis

    # second run: digests come from the cache, only the synthesis is re-run
    FakeOllama.calls = []
    summarize_portfolio(gf, out / "po_test.json", out / "po_test.md", cfg,
                        cache_dir=out / "cache", manifest=tmp_path / "grants" / "manifest.json")
    assert len(FakeOllama.calls) == 1


def test_summarize_in_parts(tmp_path, ollama):
    gf = _grant_file(tmp_path)
    cfg = {"ollama": {"model": "fake-model", "port": ollama}, "max_chars_per_call": 10}
    out = tmp_path / "summaries"
    res = summarize_portfolio(gf, out / "a.json", out / "a.md", cfg)
    assert res["summary"]["synthesis_parts"] == 3
    # 3 digests + 3 partial notes + 1 final
    assert len(FakeOllama.calls) == 7


def test_summarize_refuses_unchecked_file(tmp_path, ollama):
    gf = _grant_file(tmp_path)
    gf.write_text(gf.read_text().replace('"schema_version": 1', '"schema_version": 1 '))
    cfg = {"ollama": {"model": "fake-model", "port": ollama}}
    with pytest.raises(ValueError, match="changed after it was checked"):
        summarize_portfolio(gf, tmp_path / "x.json", tmp_path / "x.md", cfg,
                            manifest=tmp_path / "grants" / "manifest.json")


def test_missing_model_and_server(ollama):
    with pytest.raises(LLMError, match="ollama pull other"):
        OllamaClient("other", port=ollama).check()
    with pytest.raises(LLMError, match="Cannot reach Ollama"):
        OllamaClient("x", port=1).check()


def test_parse_json_reply_and_chunks():
    assert parse_json_reply('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json_reply('Sure! {"a": 2} hope that helps') == {"a": 2}
    assert chunk_blocks(["aaaa", "bbbb", "cc"], 9) == [["aaaa"], ["bbbb", "cc"]]


def _digest_calls():
    return [c for c in FakeOllama.calls if c.get("format") == "json"]


def _synthesis_calls():
    return [c for c in FakeOllama.calls if c.get("format") != "json"]


def test_speed_settings_in_requests(tmp_path, ollama):
    gf = _grant_file(tmp_path)
    cfg = {"ollama": {"model": "fake-model", "port": ollama}}  # defaults
    res = summarize_portfolio(gf, tmp_path / "a.json", tmp_path / "a.md", cfg)
    digest, synth = _digest_calls(), _synthesis_calls()
    assert len(digest) == 3 and len(synth) == 1
    # think switched off at the top level of the request (not inside options)
    assert all(c["think"] is False and "think" not in c["options"] for c in FakeOllama.calls)
    # per-grant digests: small context + output cap; synthesis: big context, no cap
    assert all(c["options"]["num_ctx"] == 8192 and c["options"]["num_predict"] == 1536 for c in digest)
    assert synth[0]["options"]["num_ctx"] == 32768 and "num_predict" not in synth[0]["options"]
    t = res["summary"]["timing"]
    assert t["digests_run"] == 3 and t["digests_from_cache"] == 0 and t["parallel_requests"] == 1
    assert t["digest_seconds_median"] is not None and t["synthesis_wall_seconds"] >= 0
    assert res["summary"]["ollama_settings"]["think"] is False
    assert "**Run:** 3 grants digested" in (tmp_path / "a.md").read_text()


def test_think_none_leaves_model_default(tmp_path, ollama):
    gf = _grant_file(tmp_path)
    cfg = {"ollama": {"model": "fake-model", "port": ollama, "think": None}}
    summarize_portfolio(gf, tmp_path / "a.json", tmp_path / "a.md", cfg)
    assert all("think" not in c for c in FakeOllama.calls)


def test_think_unsupported_falls_back(tmp_path, ollama, caplog):
    gf = _grant_file(tmp_path)
    cfg = {"ollama": {"model": "nothink-model", "port": ollama}}
    res = summarize_portfolio(gf, tmp_path / "a.json", tmp_path / "a.md", cfg)
    assert all(d["approach"] == "MPRA and CRISPR screens" for d in res["grant_digests"])
    rejected = [c for c in FakeOllama.calls if "think" in c]
    assert len(rejected) == 1  # first call rejected, the rest sent without think
    assert res["summary"]["ollama_settings"]["think"] is None
    assert "does not accept the 'think' setting" in caplog.text


def test_speed_settings_do_not_invalidate_cache(tmp_path, ollama):
    gf = _grant_file(tmp_path)
    cache = tmp_path / "cache"
    cfg = {"ollama": {"model": "fake-model", "port": ollama}}
    summarize_portfolio(gf, tmp_path / "a.json", tmp_path / "a.md", cfg, cache_dir=cache)
    FakeOllama.calls = []
    faster = {"ollama": {"model": "fake-model", "port": ollama, "think": True, "num_ctx_digest": 4096,
                         "num_predict_digest": 800, "num_ctx": 16384}, "parallel_requests": 3}
    res = summarize_portfolio(gf, tmp_path / "b.json", tmp_path / "b.md", faster, cache_dir=cache)
    assert _digest_calls() == [] and len(_synthesis_calls()) == 1
    assert res["summary"]["timing"]["digests_from_cache"] == 3
    # a content setting (temperature) does invalidate it
    FakeOllama.calls = []
    hotter = {"ollama": {"model": "fake-model", "port": ollama, "temperature": 0.7}}
    summarize_portfolio(gf, tmp_path / "c.json", tmp_path / "c.md", hotter, cache_dir=cache)
    assert len(_digest_calls()) == 3


def test_parallel_requests_same_result(tmp_path, ollama):
    gf = _grant_file(tmp_path)
    serial = summarize_portfolio(gf, tmp_path / "s.json", tmp_path / "s.md",
                                 {"ollama": {"model": "fake-model", "port": ollama}})
    par = summarize_portfolio(gf, tmp_path / "p.json", tmp_path / "p.md",
                              {"ollama": {"model": "fake-model", "port": ollama}, "parallel_requests": 3})
    assert par["grant_digests"] == serial["grant_digests"]  # same content, same grant order
    assert par["summary"]["timing"]["parallel_requests"] == 3
    assert par["summary"]["timing"]["digests_run"] == 3


def test_digest_context_raised_for_long_grants():
    c = OllamaClient("m", num_ctx=32768, num_ctx_digest=8192, num_predict_digest=1536)
    assert c.digest_ctx("sys", "x" * 4000) == 8192
    assert c.digest_ctx("sys", "x" * 30000) == 16384       # ~8.6k tokens + cap -> doubled
    assert c.digest_ctx("sys", "x" * 500000) == 32768      # never above num_ctx
    assert OllamaClient("m", num_ctx_digest=None).digest_ctx("s", "u") == 32768
