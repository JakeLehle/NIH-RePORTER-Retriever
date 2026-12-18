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
        if self.path.startswith("/api/ps"):
            self._send({"models": [{"name": "fake-model:latest"}]})
            return
        self._send({"models": [{"name": "fake-model:latest"}, {"name": "nothink-model:latest"},
                               {"name": "nomic-embed-text:latest"}, {"name": "mxbai-embed-large:latest"}]})

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeOllama.calls.append(req)
        if self.path.startswith("/api/generate"):          # unload request (keep_alive: 0)
            self._send({"model": req.get("model"), "done": True, "done_reason": "unload"})
            return
        if self.path.startswith("/api/embed"):
            texts = req["input"] if isinstance(req["input"], list) else [req["input"]]
            self._send({"model": req["model"], "embeddings": [fake_vector(t) for t in texts]})
            return
        if req["model"].startswith("nothink") and "think" in req:
            self._send({"error": f'"{req["model"]}" does not support thinking'}, status=400)
            return
        system = req["messages"][0]["content"]
        user = req["messages"][-1]["content"]
        if "prompts for an image model" in system.lower():
            m = re.search(r"THEMES: ([^\n]*)", user)
            themes = (m.group(1) if m else "") or "biomedical research"
            reply = {"prompt": f"A stylised scientific scene of {themes}, one central subject, soft light"}
            self._send({"message": {"role": "assistant", "content": json.dumps(reply)}})
            return
        if "scientific overlap" in system.lower():
            # planted verdicts: the funded grant's text says which one to give
            grant = user.split("FUNDED GRANT", 1)[-1]
            verdict = ("substantial" if "overlap:substantial" in grant else
                       "partial" if "overlap:partial" in grant else "none")
            reply = {"verdict": verdict, "overlapping_aims": ["Aim 1"] if verdict != "none" else [],
                     "shared": ["same enhancer question"] if verdict != "none" else [],
                     "different": ["different cell type"], "explanation": f"Judged {verdict}.",
                     "advice": "" if verdict == "none" else "Focus Aim 1 on a new cell type."}
            self._send({"message": {"role": "assistant", "content": json.dumps(reply)}})
            return
        if "(aims split)" in system.lower():
            reply = {"aims": [{"id": f"Aim {i}", "title": f"Objective {i}", "summary": "From the LLM."}
                              for i in (1, 2)]}
            self._send({"message": {"role": "assistant", "content": json.dumps(reply)}})
            return
        if "(member fit)" in system.lower():
            aim_ids = re.findall(r"^- (Aim \w+):", user, re.M)
            head = user.split("THE APPLICANT'S AIMS")[0]   # the member's side only
            m = re.search(r"topic:(\w+)|'(\w+) project \d", head)
            if m:
                cls = {"eqtl": "adjacent", "neuro": "peripheral"}.get(m.group(1) or m.group(2), "core")
            else:
                name = re.search(r"Study-section member: (.*)", user).group(1)
                cls = ["core", "adjacent", "peripheral", "outside"][hashlib.sha256(name.encode()).digest()[0] % 4]
            level = {"outside": "none"}.get(cls, cls)
            reply = {"class": cls, "confidence": "medium",
                     "per_aim": [{"aim": a, "level": level, "why": "fake"} for a in aim_ids],
                     "questions_addressed": ["Which variants matter?"], "likely_critiques": ["Is it powered?",
                                                                                            "Which cell types?"],
                     "would_excite": ["New cell types"], "novelty_to_them": "high" if cls == "adjacent" else "low",
                     "rationale": f"Judged {cls}."}
            self._send({"message": {"role": "assistant", "content": json.dumps(reply)}})
            return
        if "(section fit)" in system.lower():
            reply = {"verdict": "good fit", "reasons": ["Members cover the aims."], "risks": ["One aim thin."],
                     "expertise_needed": ["statistical genetics", "functional genomics", "single-cell"],
                     "assignment_request": "We request this study section because its expertise matches."}
            self._send({"message": {"role": "assistant", "content": json.dumps(reply)}})
            return
        if "(sweet spot)" in system.lower():
            reply = {"why_this_pair": "The portfolio lacks this and the section can judge it.",
                     "lead_aim": "Lead with Aim 1.", "terms_to_use": ["regulatory variation", "eQTL"],
                     "novelty_to_emphasize": ["new tissue"], "critiques_to_preempt": ["power: add a calculation"],
                     "po_angle": "Fills the single-cell gap.", "risks": ["Broad scope"]}
            self._send({"message": {"role": "assistant", "content": json.dumps(reply)}})
            return
        if "reviewer flashcard" in system.lower():
            content = {
                "focus": "Statistical genetics of gene regulation in human tissues.",
                "core_questions": ["Which variants change gene expression?", "How do eQTLs act across tissues?",
                                   "Which enhancers explain GWAS hits?"],
                "models_approaches": ["eQTL mapping", "single-cell RNA-seq", "MPRA", "fine-mapping"],
                "themes": ["Regulatory variation", "Tissue specificity", "Fine-mapping"],
                "recent_directions": ["Single-cell eQTLs", "Long-read isoforms"],
                "gaps": ["Few non-European cohorts", "Little in vivo validation"],
                "will_ask": ["Is the cohort powered?", "How are variants validated?", "Which cell types?"],
            }
            content.update(FakeOllama.card_override)
            self._send({"message": {"role": "assistant", "content": json.dumps(content)}})
            return
        if "name groups of nih study-section reviewers" in system.lower():
            areas = re.findall(r"Themes: ([^;\n]+)", user)
            top = max(set(areas), key=areas.count) if areas else "Mixed"
            reply = {"name": f"{top.strip().title()} reviewers",
                     "description": f"Reviewers working on {top.strip()}."}
            self._send({"message": {"role": "assistant", "content": json.dumps(reply)}})
            return
        if "member of the study section" in system.lower() and req.get("format") != "json":
            ids = list(dict.fromkeys(GRANT_ID.findall(user)))
            pmids = re.findall(r"\[PMID (\d+)\]", user)
            cites = " ".join([f"[{i}]" for i in ids[:1]] + [f"[PMID {p}]" for p in pmids[:2]])
            content = ("## Expertise\nRegulatory genomics " + cites + ".\n\n## Methods and model systems\n"
                       "eQTL mapping.\n\n## Recent directions\nSingle-cell work [PMID 99999999].\n\n"
                       "## What they are likely to ask\nIs it powered?\n")
            self._send({"message": {"role": "assistant", "content": content}})
            return
        if "name groups of nih program officers" in system.lower():
            themes = re.findall(r"Themes: ([^;\n]+)", user)
            top = max(set(themes), key=themes.count) if themes else "Mixed"
            reply = {"name": f"{top.strip().title()} portfolio group",
                     "description": f"Officers funding {top.strip()} research."}
            self._send({"message": {"role": "assistant", "content": json.dumps(reply)}})
            return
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


def make_po_summary(root, key: str, name: str, topic: str, n_grants: int = 4, with_card: bool = False):
    """Write a synthetic officer summary (and optionally its card) under root/summaries,
    with grant digests tagged 'topic:<topic>' so fake embeddings cluster by topic."""
    import copy
    from pathlib import Path

    root = Path(root)
    base = json.loads((Path(__file__).parent / "data" / "summary_po.json").read_text())
    s = copy.deepcopy(base)
    pid = f"po_{key}"
    s["portfolio"].update(portfolio_id=pid, label=name, searched_for=name)
    s["overview"]["n_grants"] = n_grants
    s["synthesis_markdown"] = f"## Portfolio overview\n{name} funds work on topic:{topic}."
    s["grant_digests"] = [{
        "core_project_num": f"R01{key[:2].upper()}{i:06d}", "title": f"{topic} project {i} of {name}",
        "research_question": f"topic:{topic} question {i} ({key})", "specific_aims": ["Aim 1"],
        "approach": f"approach {i}", "methods_and_technologies": ["m"], "model_systems": ["mouse"],
        "research_area": [topic], "outputs": [], "keywords": []} for i in range(n_grants)]
    out = root / "summaries" / f"{pid}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(s, indent=1))
    if with_card:
        card = {"schema_version": 1, "portfolio_id": pid, "kind": "program_officer",
                "officer": {"name": name, "institute": "NCI", "email": f"{key}@nih.gov"},
                "facts": {"n_grants": n_grants, "total_award_latest_fy": 1e6, "activity_codes": {"R01": n_grants},
                          "project_end_years": {"2027": n_grants}, "ending_by_year": 2027,
                          "ending_within_2y": n_grants, "top_organizations": ["UNIV A"], "retrieved_at": "2026-12-01"},
                "content": {"focus": f"Focus on {topic}", "core_questions": [f"What about {topic}?"] * 3,
                            "models_approaches": ["a", "b", "c", "d", "e"], "themes": [topic, "x", "y"],
                            "example_grants": [], "quiz": [{"q": "q?", "a": "a"}] * 3},
                "cited_ids_not_in_portfolio": [], "source": {"model": "fake-model", "generated_at": "2026-12-01"}}
        (root / "cards").mkdir(exist_ok=True)
        (root / "cards" / f"{pid}.json").write_text(json.dumps(card))
    return out
