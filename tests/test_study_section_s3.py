"""Study-section mode, phase S3: reviewer summaries, reviewer cards, reviewer network.

Offline: members are written in the S2 layout by hand (invented names, grants and papers),
the local LLM is the FakeOllama server from conftest."""

import json
import re
import zlib

import pytest
from click.testing import CliRunner

from nih_reporter import atlas as nratlas
from nih_reporter import cards
from nih_reporter import reviewers as rv
from nih_reporter import studysection
from nih_reporter.atlas import AtlasError
from nih_reporter.cli import main
from nih_reporter.llm import OllamaClient

from conftest import FakeOllama, make_po_summary
from test_cards import needs_browser

CFG = {"embed_model": "nomic-embed-text", "top_k": 2, "anchor_top_k": 2}


def _client(port):
    return OllamaClient("fake-model", port=port)


def grant(core, title, topic, fy=2026):
    return {"core_project_num": core, "latest_project_num": f"5{core}-02", "title": title, "activity_code": core[:3],
            "institute": {"abbreviation": "NHGRI"}, "principal_investigators": [{"name": "X", "is_contact_pi": True}],
            "organization": {"name": "UNIVERSITY OF WESTLAND"},
            "dates": {"project_start": "2024-07-01", "project_end": "2029-06-30"},
            "funding": {"latest_fiscal_year": fy, "award_amount_latest_fy": 500000},
            "abstract": f"We study topic:{topic} with assays.", "public_health_relevance": "Relevant."}


def paper(pmid, year, role, topic, source="name_affiliation", abstract_len=400):
    return {"pmid": str(pmid), "title": f"Paper {pmid} on topic:{topic}", "journal": "J Things", "year": str(year),
            "date": f"{year}-03-05", "doi": f"10.1/{pmid}", "abstract": ("word " * (abstract_len // 5)).strip(),
            "source": source, "n_authors": 5, "author_position": {"first": 1, "last": 5}.get(role, 3), "role": role}


def make_member(root, key, name, topic, section="GVX", role="standing", n_grants=1, n_papers=3):
    """S2 output for one member: members/<key>/member.json + pubs.json, grants/<key>.json."""
    uid = zlib.crc32(key.encode()) % 9000 * 10
    grants = [grant(f"R01HG{900000 + uid + i}", f"{topic} project {i}", topic) for i in range(n_grants)]
    roles = ["last", "first", "middle"]
    papers = [paper(40000000 + uid * 10 + i, 2026 - i, roles[i % 3], topic) for i in range(n_papers)]
    rec = {"key": key, "name": name, "last": name.split()[-1].upper(), "first": name.split()[0].upper(),
           "title": "PROFESSOR", "departments": ["DEPARTMENT OF GENETICS"], "institution": "UNIVERSITY OF WESTLAND",
           "city": "LOS ANGELES", "state": "CA", "country": "USA",
           "sections": [{"section": section, "role": role, "term_end": 2028 if role == "standing" else None,
                         "n_meetings": 1 if role == "temporary" else 0}],
           "resolution": {"status": "matched", "confidence": "high", "reason": "name + org"},
           "profile_id": 7 if n_grants else None,
           "grants": {"n": n_grants, "fiscal_years": [2022, 2026]}}
    m = root / "members" / key
    m.mkdir(parents=True, exist_ok=True)
    (m / "member.json").write_text(json.dumps(rec))
    (m / "pubs.json").write_text(json.dumps({"query": {}, "counts": {}, "papers": papers}))
    (root / "grants").mkdir(exist_ok=True)
    doc = {"schema_version": 1,
           "search": {"portfolio_id": key, "query_id": key, "query_type": "reviewer", "label": name,
                      "retrieved_at": "2026-12-18T00:00:00+00:00"},
           "overview": {"n_grants": n_grants, "total_award_latest_fy": 500000.0 * n_grants,
                        "activity_codes": {"R01": n_grants} if n_grants else {}},
           "grants": grants}
    (root / "grants" / f"{key}.json").write_text(json.dumps(doc))
    return rec


def _summ(root, key, port, **kw):
    return rv.summarize_reviewer(root / "members" / key / "member.json", root / "grants" / f"{key}.json",
                                 root / "members" / key / "pubs.json", root / "summaries" / f"{key}.json",
                                 root / "summaries" / f"{key}.md",
                                 {"ollama": {"model": "fake-model", "port": port}},
                                 cache_dir=root / "summaries" / "cache", **kw)


# ------------------------------------------------------------------ helpers

def test_role_line_and_paper_facts():
    secs = [{"section": "GHD", "role": "standing", "term_end": 2028},
            {"section": "GCAT", "role": "temporary", "n_meetings": 2}, {"section": "MGB", "role": "chair"}]
    assert rv.role_line(secs) == ("GHD standing member (term ends 2028) · GCAT temporary (2 meetings) · "
                                  "MGB chair")
    pf = rv.paper_facts([paper(1, 2025, "first", "a"), paper(2, 2025, "middle", "a", source="grant_linked"),
                         paper(3, 2023, "last", "a")])
    assert pf == {"n_papers": 3, "papers_by_year": {"2023": 1, "2025": 2}, "n_first_or_senior": 2,
                  "n_grant_linked": 1}


def test_paper_blocks_budget():
    ps = [paper(i, 2026 - i, ["last", "middle", "first"][i % 3], "x", abstract_len=2000) for i in range(10)]
    big = rv.paper_blocks(ps, 100000)
    assert len(big) == 10 and all(len(b) < 1100 for b in big)             # abstracts capped at 900
    assert big[0].startswith("[PMID 0] Paper 0") and "senior author" in big[0]
    small = rv.paper_blocks(ps, 3000)
    assert sum(map(len, small)) <= 3000 + 10 * 4 and len(small) < 10
    kept = {int(re.match(r"\[PMID (\d+)\]", b).group(1)) for b in small}
    # middle-author papers (i % 3 == 1) are dropped before any first/senior-author paper
    if any(i % 3 != 1 for i in set(range(10)) - kept):
        assert not any(i % 3 == 1 for i in kept)
    assert [int(re.match(r"\[PMID (\d+)\]", b).group(1)) for b in small] == sorted(kept)   # newest first
    assert rv.paper_blocks([], 1000) == []


# ------------------------------------------------------------------ summaries

def test_summarize_reviewer(tmp_path, ollama):
    make_member(tmp_path, "rv_vance_otto", "Otto Vance", "eqtl", n_grants=2, n_papers=4)
    s = _summ(tmp_path, "rv_vance_otto", ollama)
    assert s["kind"] == "reviewer" and s["portfolio"]["portfolio_id"] == "rv_vance_otto"
    assert s["overview"]["n_papers"] == 4 and s["overview"]["n_first_or_senior"] == 3
    assert s["reviewer"]["role_line"] == "GVX standing member (term ends 2028)"
    assert s["reviewer"]["match"]["status"] == "matched" and "abstract" not in s["papers"][0]
    assert len(s["grant_digests"]) == 2 and "## Expertise" in s["synthesis_markdown"]
    # the fake reply cites one real grant, two real PMIDs and one invented PMID
    assert s["cited_ids_not_in_portfolio"] == ["PMID 99999999"]
    md = (tmp_path / "summaries" / "rv_vance_otto.md").read_text()
    assert "do not contact study-section members" in md and "pubmed.ncbi.nlm.nih.gov/" in md
    syn = [c for c in FakeOllama.calls if "member of the study section" in json.dumps(c.get("messages", ""))
           and c.get("format") != "json"]
    pmid0 = s["papers"][0]["pmid"]
    assert len(syn) == 1 and f"[PMID {pmid0}]" in syn[0]["messages"][1]["content"]
    # second run: synthesis and digests from cache, no chat calls
    FakeOllama.calls = []
    s2 = _summ(tmp_path, "rv_vance_otto", ollama)
    assert s2["summary"]["synthesis_from_cache"] and not [c for c in FakeOllama.calls if "messages" in c]


def test_summarize_reviewer_without_grants_or_papers(tmp_path, ollama):
    make_member(tmp_path, "rv_finch_abe", "Abe Finch", "none", role="temporary", n_grants=0, n_papers=0)
    FakeOllama.calls = []
    s = _summ(tmp_path, "rv_finch_abe", ollama)
    assert "nothing to summarise" in s["synthesis_markdown"] and s["grant_digests"] == []
    assert not [c for c in FakeOllama.calls if "messages" in c]
    card = cards.build_card(tmp_path / "summaries" / "rv_finch_abe.json", {"ollama": {"model": "fake-model",
                                                                                     "port": ollama}})
    assert card["content"]["focus"].startswith("No NIH grants") and card["content"]["will_ask"] == []


def test_paper_budget_reaches_prompt(tmp_path, ollama):
    make_member(tmp_path, "rv_lark_pia", "Pia Lark", "x", n_papers=12)
    _summ(tmp_path, "rv_lark_pia", ollama, max_paper_chars=1500)
    user = next(c for c in FakeOllama.calls if "messages" in c and c.get("format") != "json")["messages"][1]["content"]
    papers = user.split("RECENT PAPERS")[1]
    assert 0 < papers.count("[PMID ") < 12


# ------------------------------------------------------------------ cards

def _card(tmp_path, port, key="rv_vance_otto"):
    make_member(tmp_path, key, "Otto Vance", "eqtl", n_grants=2, n_papers=5)
    _summ(tmp_path, key, port)
    return cards.build_card(tmp_path / "summaries" / f"{key}.json",
                            {"ollama": {"model": "fake-model", "port": port}}, cache_dir=tmp_path / "cards" / "cache")


def test_reviewer_card(tmp_path, ollama):
    card = _card(tmp_path, ollama)
    assert card["kind"] == "reviewer" and card["officer"]["email"] is None
    assert card["officer"]["sections"] == ["GVX"]
    f = card["facts"]
    assert f["n_papers"] == 5 and f["n_grants"] == 2 and len(f["recent_papers"]) == 4
    assert f["recent_papers"][0]["year"] >= f["recent_papers"][-1]["year"]
    assert {p["role"] for p in f["recent_papers"]} <= {"first", "last", "middle"}
    c = card["content"]
    assert c["focus"].startswith("Statistical genetics") and len(c["will_ask"]) == 3 and c["gaps"]
    sent = next(x for x in FakeOllama.calls if "reviewer flashcard" in json.dumps(x.get("messages", "")))
    assert "Study sections: GVX standing member" in sent["messages"][1]["content"]
    # cached
    FakeOllama.calls = []
    cards.build_card(tmp_path / "summaries" / "rv_vance_otto.json", {"ollama": {"model": "fake-model", "port": ollama}},
                     cache_dir=tmp_path / "cards" / "cache")
    assert not [x for x in FakeOllama.calls if "messages" in x]
    # limits enforced
    FakeOllama.card_override = {"will_ask": [f"q{i}" for i in range(12)], "focus": "word " * 100}
    c2 = cards.validate_reviewer_content(FakeOllama.card_override)
    assert len(c2["will_ask"]) == cards.REVIEWER_LIMITS["will_ask"][1] and len(c2["focus"].split()) <= 46


def test_reviewer_card_html(tmp_path, ollama):
    card = _card(tmp_path, ollama)
    front, back = cards.card_fragment(card, "front"), cards.card_fragment(card, "back")
    assert 'class="nrcard front reviewer"' in front and "Otto Vance" in front and "GVX standing member" in front
    assert "Papers by year" in front and "#0d9488" in front and f"Paper {card['facts']['recent_papers'][0]['pmid']}" in front
    assert "@" not in re.sub(r"@(media|font-face|page|import)", "", front)    # no contact details
    for label in ("Likely to ask", "Gaps", "Methods"):
        assert label in back, label
    assert "Is the cohort powered?" in back
    assert cards._sort_key(card)[:2] == (False, "GVX")


@needs_browser
def test_reviewer_cards_render_and_deck(tmp_path, ollama):
    for key, name in (("rv_vance_otto", "Otto Vance"), ("rv_lark_pia", "Pia Lark")):
        make_member(tmp_path, key, name, "eqtl", n_papers=4)
        _summ(tmp_path, key, ollama)
    res = cards.make_cards([tmp_path / "summaries" / f"{k}.json" for k in ("rv_vance_otto", "rv_lark_pia")],
                           tmp_path / "cards", {"ollama": {"model": "fake-model", "port": ollama}}, images=False)
    assert res["cards"] == 2 and res["slides"] == 4
    assert not any(f["clamped"] for f in res["files"])
    for k in ("rv_vance_otto_front.png", "rv_lark_pia_back.png", "deck.pptx", "deck.pdf"):
        assert (tmp_path / "cards" / k).exists(), k


# ------------------------------------------------------------------ network

TEAM = [("rv_ada_one", "Ada One", "eqtl", "GVX"), ("rv_bo_two", "Bo Two", "eqtl", "GVX"),
        ("rv_cy_three", "Cy Three", "eqtl", "GHD"), ("rv_di_four", "Di Four", "neuro", "GHD"),
        ("rv_ed_five", "Ed Five", "neuro", "GHD"), ("rv_fay_six", "Fay Six", "neuro", "GVX")]


def _team(tmp_path, port, with_cards=True):
    client = _client(port)
    for key, name, topic, sec in TEAM:
        make_member(tmp_path, key, name, topic, section=sec)
        _summ(tmp_path, key, port)
        if with_cards:
            studysection.run_reviewer_card(key, tmp_path, {"summarize": {"ollama": {"model": "fake-model",
                                                                                       "port": port}}}, client)
    return client


def test_reviewer_atlas_with_anchor(tmp_path, ollama):
    client = _team(tmp_path, ollama)
    store = tmp_path / "atlas"
    with nratlas.Atlas(store) as a:
        added = [a.add_summary(tmp_path / "summaries" / f"{key}.json", CFG, client,
                               card_path=tmp_path / "cards" / f"{key}.json") for key, *_ in TEAM]
        # 1 grant + 3 papers (found via summary.pubs_file) + synthesis; later members reuse the
        # grant digest of the same topic (same title, same fake digest)
        assert [r["embedded"] for r in added] == [5, 4, 4, 5, 4, 4]
        assert a.kind() == "reviewer"
        ids = {x[0] for x in a.con.execute("SELECT g.core_project_num FROM grants g JOIN versions v USING(version_id) "
                                     "WHERE v.po_key='ada_one'")}
        assert sum(i.startswith("PMID") for i in ids) == 3
        info = json.loads(a.con.execute("SELECT info_json FROM entity_info WHERE po_key='cy_three'").fetchone()[0])
        assert info["sections"] == ["GHD"] and info["n_papers"] == 3
        # an officer never joins a reviewer store
        with pytest.raises(AtlasError, match="reviewer"):
            a.add_summary(make_po_summary(tmp_path / "po", "zed_po", "Zed Po", "eqtl"), CFG, client)
    aims = "Aims about topic:eqtl in many tissues."
    b = nratlas.build(store, CFG, client, anchor={"label": "Your aims", "text": aims})
    assert b["n_officers"] == 6 and b["anchor"]["label"] == "Your aims"
    eqtl = {k[3:] for k, _, t, _ in TEAM if t == "eqtl"}          # atlas keys drop the rv_ prefix
    assert set(b["anchor"]["top"]) <= eqtl and len(b["anchor"]["top"]) == 2
    tsv = (store / "build" / "anchor_similarity.tsv").read_text().splitlines()
    assert tsv[0].split("\t") == ["key", "name", "rho", "cosine", "module"] and len(tsv) == 7
    assert tsv[1].split("\t")[0] in eqtl
    html = (store / "network.html").read_text()
    data = json.loads(re.search(r"var DATA = (\{.*?\});\n", html, re.S).group(1).replace("<\\/", "</"))
    assert data["kind"] == "reviewer" and data["anchor"]["label"] == "Your aims"
    assert set(data["groups"]) == {"GVX", "GHD"} and data["labels"]["nouns"] == "reviewers"
    node = next(n for n in data["nodes"] if n["id"] == "cy_three")
    assert node["group"] == "GHD" and "GHD standing member" in node["role_line"]
    assert "Study-section reviewer network" in html and "do not contact" in html.lower()
    assert "__TITLE__" not in html
    # module names come from the reviewer prompt
    named = [c for c in FakeOllama.calls if "study-section reviewers" in json.dumps(c.get("messages", ""))]
    assert named


def test_run_reviewers(tmp_path, ollama):
    cfg = {"output_dir": str(tmp_path / "res"), "summarize": {"ollama": {"model": "fake-model", "port": ollama}},
           "study_section": {"atlas": {"anchor_top_k": 2}}, "atlas": {"top_k": 2}}
    roster = {"members": [make_member(tmp_path, k, n, t, section=s) for k, n, t, s in TEAM[:4]]}
    # rendering cards needs a browser (covered above); check summaries + network only
    cfg["study_section"]["reviewers"] = {"cards": False}
    res = studysection.run_reviewers(roster, studysection.settings(cfg), tmp_path, cfg, _client(ollama),
                                     aims_text="topic:eqtl aims")
    assert res["summaries"] == 4 and "cards" not in res
    assert res["atlas"]["n_officers"] == 4 and res["atlas"]["viewer"].endswith("atlas/network.html")
    assert (tmp_path / "atlas" / "build" / "anchor_similarity.tsv").exists()


def test_settings_s3():
    s = studysection.settings({})
    assert s["reviewers"]["max_paper_chars"] == 18000 and s["atlas"]["anchor_top_k"] == 5
    assert studysection.reviewers_enabled({}) is True
    assert studysection.reviewers_enabled({"summarize": {"enabled": False}}) is False
    assert studysection.reviewers_enabled({"summarize": {"enabled": False},
                                           "study_section": {"reviewers": {"enabled": True}}}) is True
    a = studysection.atlas_settings({"output_dir": "res", "atlas": {"embed_model": "mxbai", "top_k": 4,
                                                                   "path": "shared_atlas"}})
    assert a["path"] == "res/study_section/atlas" and a["embed_model"] == "mxbai" and a["top_k"] == 4
    a = studysection.atlas_settings({"study_section": {"atlas": {"path": "rv_atlas", "top_k": 2}}})
    assert a["path"] == "rv_atlas" and a["top_k"] == 2


# ------------------------------------------------------------------ CLI

def cli_env(tmp_path, monkeypatch):
    """Offline S1+S2 sources for a CLI run (fake Matchmaker, RePORTER, CSR/eRA pages, PubMed).
    Returns the aims file."""
    from test_study_section_s2 import (FakeEUtils, FakeFetcher, FakeMemberAPI, SECTION_PAGE, _patch_clients,
                                       pubmed, ros, section_pages)
    _patch_clients(monkeypatch)
    fake = FakeMemberAPI()
    monkeypatch.setattr("nih_reporter.api.ReporterClient.search",
                        lambda self, criteria, include_fields=None: fake.search(criteria, include_fields))
    ghd = "https://grants.nih.gov/StudySections/DBIB/MGG/GHD"
    gcat = "https://grants.nih.gov/StudySections/DBIB/BCTB/GCAT"
    fetcher = FakeFetcher({**section_pages(ghd), gcat: SECTION_PAGE})
    monkeypatch.setattr(ros.PageFetcher, "get", lambda self, url: fetcher.get(url))
    monkeypatch.setattr(pubmed, "grant_pmids", lambda cores, api_client=None, cap=2000: [])
    eu = FakeEUtils(count=3)
    monkeypatch.setattr(pubmed.EUtils, "esearch", lambda self, term, retmax=300: eu.esearch(term, retmax))
    monkeypatch.setattr(pubmed.EUtils, "efetch", lambda self, pmids, batch=100: eu.efetch(pmids))
    from test_study_section import AIMS
    aims = tmp_path / "aims.txt"
    aims.write_text(AIMS)
    return aims


def test_cli_studysection_s3(tmp_path, ollama, monkeypatch):
    aims = cli_env(tmp_path, monkeypatch)
    cfg = tmp_path / "config.yaml"
    cfg.write_text(json.dumps({"output_dir": str(tmp_path / "res"),
                               "summarize": {"ollama": {"model": "fake-model", "port": ollama}},
                               "study_section": {"reviewers": {"cards": False}}}))
    r = CliRunner().invoke(main, ["ss", str(aims), "-c", str(cfg), "--no-overlap", "--meetings", "1", "--no-fit"])
    assert r.exit_code == 0, r.output
    out = tmp_path / "res" / "study_section"
    assert not (out / "fit").exists()
    assert "Reviewer summaries: 5" in r.output and "Reviewer network: 5 reviewers" in r.output
    assert "do not contact" in r.output
    for f in ("summaries/rv_vance_otto.json", "summaries/rv_vance_otto.md", "atlas/network.html",
              "atlas/build/anchor_similarity.tsv"):
        assert (out / f).exists(), f
    # no model -> clear error, unless --members-only
    cfg.write_text(json.dumps({"output_dir": str(tmp_path / "res2")}))
    r = CliRunner().invoke(main, ["ss", str(aims), "-c", str(cfg), "--no-overlap", "--meetings", "1"])
    assert r.exit_code == 2 and "--members-only" in r.output
