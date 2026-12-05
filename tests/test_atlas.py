"""Officer atlas: embeddings store, similarity network, modules, viewer, CLI."""

import json
from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner
from conftest import FakeOllama, make_po_summary

from nih_reporter import atlas as nratlas
from nih_reporter.cli import main
from nih_reporter.llm import LLMError, OllamaClient

CFG = {"embed_model": "nomic-embed-text"}
PEOPLE = [("ada_lovelace", "Ada Lovelace", "genomics"), ("bob_brown", "Bob Brown", "genomics"),
          ("cy_chen", "Cy Chen", "genomics"), ("dee_diaz", "Dee Diaz", "immunology"),
          ("eve_evans", "Eve Evans", "immunology"), ("fay_fox", "Fay Fox", "immunology"),
          ("gus_gray", "Gus Gray", "neuroscience"), ("hal_hill", "Hal Hill", "neuroscience"),
          ("ivy_ito", "Ivy Ito", "neuroscience")]


def _client(port):
    return OllamaClient("fake-model", port=port)


def _embed_calls():
    return [c for c in FakeOllama.calls if "input" in c]


def _fill(tmp_path, port, people=PEOPLE, cards=True):
    client = _client(port)
    with nratlas.Atlas(tmp_path / "atlas") as a:
        for k, n, t in people:
            a.add_summary(make_po_summary(tmp_path / "results", k, n, t, with_card=cards), CFG, client)
    return client


def test_embed_client(ollama):
    c = _client(ollama)
    vecs = c.embed(["a", "b", "c"], "nomic-embed-text", batch=2)
    assert len(vecs) == 3 and len(vecs[0]) == 32
    calls = _embed_calls()
    assert len(calls) == 2 and calls[0]["input"][0] == "search_document: a"   # nomic task prefix
    c.embed(["a"], "mxbai-embed-large")
    assert _embed_calls()[-1]["input"] == ["a"]
    with pytest.raises(LLMError, match="ollama pull missing-model"):
        c.check_model("missing-model")


def test_store_versions_and_incremental_embedding(tmp_path, ollama):
    client = _client(ollama)
    sp = make_po_summary(tmp_path / "results", "ada_lovelace", "Ada Lovelace", "genomics", n_grants=4)
    with nratlas.Atlas(tmp_path / "atlas") as a:
        r1 = a.add_summary(sp, CFG, client)
        assert r1 == {"po_key": "ada_lovelace", "version_id": 1, "new_version": True, "embedded": 5}  # 4 grants + synthesis
        FakeOllama.calls = []
        r2 = a.add_summary(sp, CFG, client)                       # same summary: nothing to do
        assert r2["new_version"] is False and r2["embedded"] == 0 and _embed_calls() == []
        # the summary changes: one more grant -> new version, only the new grant + synthesis embedded
        s = json.loads(sp.read_text())
        s["grant_digests"].append(dict(s["grant_digests"][0], core_project_num="R01AD999999",
                                       title="new grant", research_question="topic:genomics new"))
        sp.write_text(json.dumps(s))
        r3 = a.add_summary(sp, CFG, client)
        assert r3["new_version"] is True and r3["version_id"] == 2 and r3["embedded"] == 2
        df = a.list_officers()
        assert df.loc[0, "n_versions"] == 2 and df.loc[0, "name"] == "Ada Lovelace"
        assert a.remove("ada_lovelace") and a.list_officers().empty
        assert not a.remove("nobody")


def test_only_officer_portfolios(tmp_path, ollama):
    sp = make_po_summary(tmp_path / "r", "x_y", "X Y", "t")
    opp = sp.with_name("opp_rfa_x.json")
    s = json.loads(sp.read_text())
    s["portfolio"]["portfolio_id"] = "opp_rfa_x"
    opp.write_text(json.dumps(s))
    with nratlas.Atlas(tmp_path / "atlas") as a, pytest.raises(nratlas.AtlasError, match="only program-officer"):
        a.add_summary(opp, CFG, _client(ollama))


def test_similarity_centering_and_methods():
    rng = np.random.default_rng(0)
    shared = rng.normal(size=64) * 10              # a component every vector shares
    a, b = rng.normal(size=64), rng.normal(size=64)
    vecs = np.array([shared + a, shared + a + 0.1 * rng.normal(size=64), shared + b, shared + b + 0.1 * rng.normal(size=64)])
    raw = nratlas.similarity(vecs, "spearman", center=False)
    cen = nratlas.similarity(vecs, "spearman", center=True)
    assert raw[0, 2] > 0.8                          # without centring everyone looks alike
    assert cen[0, 1] > 0.8 and cen[0, 2] < 0        # centring reveals the two pairs
    cos = nratlas.similarity(vecs, "cosine")
    assert cos[0, 1] > 0.8 and np.allclose(np.diag(cos), 1)
    with pytest.raises(ValueError):
        nratlas.similarity(vecs, "pearson")


def test_edges_top_k_and_min_rho():
    sim = np.array([[1, .9, .2, -.5], [.9, 1, .3, -.2], [.2, .3, 1, .8], [-.5, -.2, .8, 1]], dtype=float)
    assert nratlas.edges(sim, top_k=1) == [(0, 1, .9), (2, 3, .8)]
    e2 = nratlas.edges(sim, top_k=2)
    assert (1, 2, .3) in e2 and all(w > 0 for _, _, w in e2)          # negatives never become edges
    assert nratlas.edges(sim, top_k=0, min_rho=.5) == [(0, 1, .9), (2, 3, .8)]


def test_stabilize_keeps_module_numbers():
    prev = {"a": 1, "b": 1, "c": 2, "d": 2}
    # same groups found in a different order, plus a new officer in a new group
    new = nratlas.stabilize([{"c", "d"}, {"a", "b"}, {"z"}], prev)
    assert new == {"a": 1, "b": 1, "c": 2, "d": 2, "z": 3}
    assert nratlas.stabilize([{"x"}, {"y"}], None) == {"x": 1, "y": 2}


def test_build_recovers_planted_modules(tmp_path, ollama):
    client = _fill(tmp_path, ollama)
    res = nratlas.build(tmp_path / "atlas", CFG, client)
    assert res["n_officers"] == 9 and res["n_modules"] == 3 and res["modularity"] > 0.5
    mods = {}
    for line in (tmp_path / "atlas" / "build" / "modules.tsv").read_text().splitlines()[1:]:
        key, _name, module = line.split("\t")[:3]
        mods.setdefault(module, set()).add(key)
    assert sorted(map(sorted, mods.values())) == [["ada_lovelace", "bob_brown", "cy_chen"],
                                                  ["dee_diaz", "eve_evans", "fay_fox"],
                                                  ["gus_gray", "hal_hill", "ivy_ito"]]
    for f in ("correlation_spearman.tsv", "correlation_cosine.tsv", "edges.tsv", "build.json"):
        assert (tmp_path / "atlas" / "build" / f).exists()
    # adding an unrelated officer keeps existing module numbers
    before = dict(json.loads(nratlas.Atlas(tmp_path / "atlas").last_build()["modules_json"]))
    with nratlas.Atlas(tmp_path / "atlas") as a:
        a.add_summary(make_po_summary(tmp_path / "results", "zed_zhu", "Zed Zhu", "ecology"), CFG, client)
    nratlas.build(tmp_path / "atlas", CFG, client)
    after = json.loads(nratlas.Atlas(tmp_path / "atlas").last_build()["modules_json"])
    assert all(after[k] == v for k, v in before.items())


def test_small_atlas(tmp_path, ollama):
    client = _fill(tmp_path, ollama, people=PEOPLE[:2])
    res = nratlas.build(tmp_path / "atlas", CFG, client)
    assert res["n_officers"] == 2 and res["centered"] is False
    assert (tmp_path / "atlas" / "network.html").exists()


def test_switching_embedding_model_reembeds_from_the_store(tmp_path, ollama):
    client = _fill(tmp_path, ollama, people=PEOPLE[:3])
    FakeOllama.calls = []
    res = nratlas.build(tmp_path / "atlas", {"embed_model": "mxbai-embed-large"}, client)
    assert res["n_officers"] == 3 and _embed_calls()                # re-embedded with the new model
    FakeOllama.calls = []
    nratlas.build(tmp_path / "atlas", {"embed_model": "mxbai-embed-large"}, client)
    assert _embed_calls() == []                                    # cached now


def _browser_ok():
    from nih_reporter import browser
    try:
        browser.check(install=False)
        return True
    except Exception:
        return False


@pytest.mark.skipif(not _browser_ok(), reason="Playwright/Chromium not available")
def test_viewer_loads_and_shows_cards(tmp_path, ollama):
    from playwright.sync_api import sync_playwright

    from nih_reporter import browser

    client = _fill(tmp_path, ollama)
    with nratlas.Atlas(tmp_path / "atlas") as a:          # one officer without a card
        a.add_summary(make_po_summary(tmp_path / "other", "nod_card", "No Card", "genomics"), CFG, client)
    nratlas.build(tmp_path / "atlas", CFG, client)
    page_html = (tmp_path / "atlas" / "network.html").read_text()
    assert "vis-network" in page_html and "sourceMappingURL" not in page_html and "Ada Lovelace" in page_html
    errors = []
    with sync_playwright() as p:
        b = browser.launch(p, install=False)
        pg = b.new_page(viewport={"width": 1400, "height": 900})
        pg.on("pageerror", lambda e: errors.append(str(e)))
        pg.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
        pg.goto((tmp_path / "atlas" / "network.html").as_uri())
        pg.wait_for_timeout(800)
        assert pg.evaluate("nrSelect('eve_evans')") is True
        assert pg.evaluate("document.querySelector('#panel h2').textContent") == "Eve Evans"
        assert pg.evaluate("!!document.querySelector('#cardwrap .nrcard.front')")
        assert "Fay Fox" in pg.evaluate("document.querySelector('#panel').textContent")   # a neighbour
        pg.click(".seg button[data-side=back]")
        assert pg.evaluate("!!document.querySelector('#cardwrap .nrcard.back')")
        assert pg.evaluate("nrSelect('nod_card')") is True
        assert "No flashcard yet" in pg.evaluate("document.querySelector('#cardwrap').textContent")
        assert pg.evaluate("document.querySelectorAll('#heat td').length") == 100
        assert pg.evaluate("nrSelect('nobody')") is False
        b.close()
    assert errors == []


def test_atlas_cli(tmp_path, ollama):
    for k, n, t in PEOPLE[:4]:
        make_po_summary(tmp_path / "results", k, n, t, with_card=True)
    cfg = tmp_path / "config.yaml"
    cfg.write_text(f"summarize:\n  ollama:\n    model: fake-model\n    port: {ollama}\n"
                   f"atlas:\n  path: {tmp_path / 'atl'}\n  embed_model: nomic-embed-text\n")
    r = CliRunner().invoke(main, ["atlas", "add", str(tmp_path / "results" / "summaries"), "--config", str(cfg)])
    assert r.exit_code == 0, r.output
    assert "ada_lovelace: new version, 5 text(s) embedded" in r.output and "Network: 4 officers" in r.output
    r = CliRunner().invoke(main, ["atlas", "list", "--config", str(cfg)])
    assert "Ada Lovelace" in r.output and "module" in r.output
    r = CliRunner().invoke(main, ["atlas", "remove", "ada_lovelace", "--config", str(cfg)])
    assert r.exit_code == 0
    r = CliRunner().invoke(main, ["atlas", "build", "--config", str(cfg)])
    assert r.exit_code == 0 and "3 officers" in r.output
    r = CliRunner().invoke(main, ["atlas", "view", "--config", str(cfg)])
    assert r.exit_code == 0 and r.output.strip().endswith("network.html")


def test_versions_follow_content_not_timestamps(tmp_path, ollama):
    client = _client(ollama)
    sp = make_po_summary(tmp_path / "results", "ada_lovelace", "Ada Lovelace", "genomics")
    with nratlas.Atlas(tmp_path / "atlas") as a:
        a.add_summary(sp, CFG, client)
        s = json.loads(sp.read_text())
        s["summary"]["generated_at"] = "2027-01-01T00:00:00+00:00"      # a refresh rewrote the file
        s["portfolio"]["retrieved_at"] = "2027-01-01T00:00:00+00:00"
        sp.write_text(json.dumps(s))
        r = a.add_summary(sp, CFG, client)
        assert r["new_version"] is False and r["embedded"] == 0
        assert a.list_officers().loc[0, "retrieved_at"].startswith("2027")


def test_module_names(tmp_path, ollama):
    client = _fill(tmp_path, ollama)
    res = nratlas.build(tmp_path / "atlas", CFG, client)
    names = sorted(v["name"] for v in res["modules"].values())
    assert names == ["Genomics portfolio group", "Immunology portfolio group", "Neuroscience portfolio group"]
    tsv = (tmp_path / "atlas" / "build" / "modules.tsv").read_text()
    assert "Genomics portfolio group" in tsv and "Officers funding genomics research." in tsv
    assert "Genomics portfolio group" in (tmp_path / "atlas" / "network.html").read_text()
    naming = lambda: [c for c in FakeOllama.calls if "name groups" in c.get("messages", [{}])[0].get("content", "").lower()]
    assert len(naming()) == 3
    nratlas.build(tmp_path / "atlas", CFG, client)              # same members: names from the cache
    assert len(naming()) == 3
    nratlas.build(tmp_path / "atlas", {**CFG, "name_modules": False}, client)
    mods = json.loads((tmp_path / "atlas" / "build" / "build.json").read_text())["modules"]
    assert sorted(v["name"] for v in mods.values()) == ["Module 1", "Module 2", "Module 3"]


def test_singleton_module_uses_top_theme(tmp_path, ollama):
    client = _fill(tmp_path, ollama, people=PEOPLE[:3] + [("zed_zhu", "Zed Zhu", "ecology")])
    res = nratlas.build(tmp_path / "atlas", CFG, client)
    single = [v for v in res["modules"].values() if v["members"] == ["zed_zhu"]]
    assert single and single[0]["name"] == "ecology"
