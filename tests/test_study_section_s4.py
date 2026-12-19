"""Study-section mode, phase S4: aims split, reviewer fit, section fit, sweet spot, refresh.

Offline: reviewers and officers are invented (test_study_section_s3.make_member and
conftest.make_po_summary); the local LLM is the FakeOllama server."""

import json

import pandas as pd
from click.testing import CliRunner

from nih_reporter import atlas as nratlas
from nih_reporter import fit as nrfit
from nih_reporter import refresh, studysection, sweetspot
from nih_reporter.cli import main
from nih_reporter.llm import OllamaClient

from conftest import FakeOllama, make_po_summary
from test_study_section_s3 import TEAM, cli_env, make_member

AIMS = """Specific Aims

Gene regulation differs across tissues; we will map why.

Aim 1: Map eQTLs in twelve human tissues with single-nucleus RNA-seq.
We profile 400 donors.

Aim 2. Fine-map GWAS loci to enhancers with MPRA.
Then test them with CRISPRi.
"""


def _client(port):
    return OllamaClient("fake-model", port=port)


def _cfg(port, **ss):
    return {"summarize": {"ollama": {"model": "fake-model", "port": port}},
            "atlas": {"top_k": 2}, "study_section": {"reviewers": {"cards": False}, **ss}}


def _study(tmp_path, port, team=TEAM):
    """S2 layout for the team + a roster with two sections; then S3 (no cards) and S4."""
    roster = {"sections": [{"key": "GVX", "name": "Genomic Variation"}, {"key": "GHD", "name": "Genetics of Health"}],
              "members": [make_member(tmp_path, k, n, t, section=s) for k, n, t, s in team]}
    (tmp_path / "rosters").mkdir(parents=True, exist_ok=True)
    (tmp_path / "rosters" / "members.json").write_text(json.dumps(roster))
    (tmp_path / "rosters" / "GVX.json").write_text(json.dumps({"name": "Genomic Variation Study Section",
                                                               "scope": {"summary": "Variation in genomes.",
                                                                         "topics": ["eQTL", "GWAS"]}}))
    cfg = _cfg(port)
    ss = studysection.settings(cfg)
    client = _client(port)
    studysection.run_reviewers(roster, ss, tmp_path, cfg, client, aims_text="topic:eqtl " + AIMS)
    res = studysection.run_fit(roster, tmp_path, cfg, client, AIMS)
    return roster, res


# ------------------------------------------------------------------ aims

def test_aims_from_headings():
    aims = nrfit.aims_from_headings(AIMS)
    assert [a["id"] for a in aims] == ["Aim 1", "Aim 2"]
    assert aims[0]["title"].startswith("Map eQTLs") and "400 donors" in aims[0]["summary"]
    assert aims[1]["title"].startswith("Fine-map") and "CRISPRi" in aims[1]["summary"]
    md = "**Specific Aim I** – Do X\nbody\n**Specific Aim II** – Do Y\nmore\n## Aim III: Z"
    assert [a["id"] for a in nrfit.aims_from_headings(md)] == ["Aim I", "Aim II", "Aim III"]
    assert nrfit.aims_from_headings("Our aim is to study things.\nNo numbers here.") == []
    assert nrfit.aims_from_headings("Aim 1: only one") == []


def test_split_aims(tmp_path, ollama):
    c = _client(ollama)
    r = nrfit.split_aims(AIMS, c, out_json=tmp_path / "a.json", embed_model="nomic-embed-text")
    assert r["method"] == "headings" and len(r["embedding"]["vector"]) == 32
    assert json.loads((tmp_path / "a.json").read_text())["aims"][1]["id"] == "Aim 2"
    r = nrfit.split_aims("We study tissue-specific regulation in depth.", c)
    assert r["method"] == "llm" and [a["id"] for a in r["aims"]] == ["Aim 1", "Aim 2"]
    r = nrfit.split_aims("We study tissue-specific regulation in depth.", None)
    assert r["method"] == "whole" and len(r["aims"]) == 1


# ------------------------------------------------------------------ scores

def _f(name, cls, rho=None, close=None, sections=("GVX",), levels=("core", "none"), nov="medium"):
    return {"key": f"rv_{name}", "name": name, "sections": list(sections), "roles": {s: "standing" for s in sections},
            "class": cls, "novelty_to_them": nov, "likely_critiques": [], "questions_addressed": [],
            "per_aim": [{"aim": f"Aim {i}", "level": lv} for i, lv in enumerate(levels, 1)],
            "embedding": {"rho": rho, "closest": None if close is None else {"cosine": close, "id": "x"}}}


def test_score_members_and_section_metrics():
    fits = [_f("a", "core", 0.4, 0.9, levels=("core", "adjacent")),
            _f("b", "adjacent", 0.3, 0.6, levels=("adjacent", "adjacent"), nov="high"),
            _f("c", "peripheral", 0.1, 0.5, levels=("peripheral", "none")),
            _f("d", "outside", 0.0, 0.4, sections=("GHD",), levels=("none", "none")),
            _f("e", "unknown", sections=("GVX", "GHD"), levels=("none", "none"))]
    nrfit.score_members(fits, 0.4)
    a, b, c, d, e = fits
    assert a["embed_percentile"] == 1.0 and d["embed_percentile"] == 0.0
    assert a["fit_score"] == round(0.4 * 1 + 0.6 * 1.0, 3) and d["fit_score"] == 0.0
    assert b["in_sweet_band"] and not a["in_sweet_band"] and e["fit_score"] is None
    assert b["novelty_score"] > a["novelty_score"]          # high novelty + farthest closest item
    m = nrfit.section_metrics("GVX", fits, ["Aim 1", "Aim 2"])
    assert m["n_members"] == 4 and m["n_assessed"] == 3
    assert m["aims_covered"] == ["Aim 1", "Aim 2"] and m["coverage_share"] == 1.0
    assert m["sweet_share"] == round(1 / 3, 3) and m["classes"]["unknown"] == 1
    assert m["score"] == round(0.4 * 1.0 + 0.35 * m["top3_fit"] + 0.25 * m["sweet_share"], 3)
    g = nrfit.section_metrics("GHD", fits, ["Aim 1", "Aim 2"])
    assert g["coverage_share"] == 0.0 and g["score"] < m["score"]


# ------------------------------------------------------------------ end to end (S3 + S4)

def test_fit_end_to_end(tmp_path, ollama):
    roster, res = _study(tmp_path, ollama)
    assert res["aims"] == 2 and res["aims_method"] == "headings"
    assert res["classes"]["adjacent"] == 3 and res["classes"]["peripheral"] == 3   # eqtl vs neuro members
    assert res["recommended"] == "GVX"                     # 2 eqtl (adjacent) members + 1 neuro
    fit_dir = tmp_path / "fit"
    one = json.loads((fit_dir / "members" / "rv_ada_one.json").read_text())
    assert one["class"] == "adjacent" and one["embedding"]["rho"] is not None
    assert one["embedding"]["closest"]["n_items"] == 4 and one["per_aim"][0]["level"] == "adjacent"
    full = json.loads((fit_dir / "section_fit.json").read_text())
    gvx = next(s for s in full["sections"] if s["section"] == "GVX")
    assert gvx["coverage"]["Aim 1"] == ["Ada One", "Bo Two"] and gvx["verdict"]["verdict"] == "good fit"
    sent = [c for c in FakeOllama.calls if "(section fit)" in json.dumps(c.get("messages", ""))]
    assert any("Variation in genomes." in c["messages"][1]["content"] for c in sent)   # scope from rosters/GVX.json
    df = pd.read_csv(fit_dir / "member_fit.csv")
    assert list(df.columns[:6]) == ["key", "name", "sections", "role_line", "class", "confidence"]
    assert {"Aim 1", "Aim 2"} <= set(df.columns) and len(df) == 6
    md = (fit_dir / "section_fit.md").read_text()
    assert "Recommended section: GVX" in md and "PHS Assignment Request Form" in md and "do not contact" in md
    # second run: member fits and verdicts from cache
    FakeOllama.calls = []
    studysection.run_fit(roster, tmp_path, _cfg(ollama), _client(ollama), AIMS)
    assert not [c for c in FakeOllama.calls if "messages" in c]


def test_overlap_status_only_when_fresh(tmp_path, ollama):
    import os
    roster, _ = _study(tmp_path, ollama)
    cfg, client = _cfg(ollama), _client(ollama)
    (tmp_path / "overlap").mkdir()
    ov, sim = tmp_path / "overlap" / "overlap.json", tmp_path / "similar" / "similar_grants.json"
    ov.write_text(json.dumps({"status": "WARN"}))
    sim.parent.mkdir(exist_ok=True)
    sim.write_text("[]")
    os.utime(ov, (1_000_000, 1_000_000))               # overlap older than this run's search
    assert studysection.run_section_fit(tmp_path, cfg, client)["overlap_status"] is None
    os.utime(ov, None)                                  # screened after the search: reported
    os.utime(sim, (1_000_000, 1_000_000))
    assert studysection.run_section_fit(tmp_path, cfg, client)["overlap_status"] == "WARN"


def test_member_without_material(tmp_path, ollama):
    make_member(tmp_path, "rv_finch_abe", "Abe Finch", "none", n_grants=0, n_papers=0)
    cfg = _cfg(ollama)
    studysection.run_reviewer_summary("rv_finch_abe", studysection.settings(cfg), tmp_path, cfg, _client(ollama))
    aims = nrfit.split_aims(AIMS)
    r = nrfit.member_fit(aims, tmp_path / "summaries" / "rv_finch_abe.json", None)
    assert r["class"] == "unknown" and [p["level"] for p in r["per_aim"]] == ["none", "none"]


def test_fit_settings():
    assert studysection.fit_enabled({}) is True
    assert studysection.fit_enabled({"summarize": {"enabled": False}}) is False
    assert studysection.fit_enabled({"study_section": {"fit": {"enabled": False}}}) is False
    s = studysection.settings({})
    assert s["fit"]["embed_weight"] == 0.4 and s["sweet_spot"]["top_pairs"] == 3


# ------------------------------------------------------------------ sweet spot

OFFICERS = [("ann_eqtl", "Ann Eqtl", "eqtl", 9), ("ben_neuro", "Ben Neuro", "neuro", 6),
            ("cat_other", "Cat Other", "immunology", 2)]


def _po_run(root, port):
    client = _client(port)
    rows = []
    for key, name, topic, n in OFFICERS:
        sp = make_po_summary(root, key, name, topic)
        s = json.loads(sp.read_text())
        s["portfolio"]["label"] = name
        s["synthesis_markdown"] += "\n## Gaps and opportunities\nLittle single-cell work."
        sp.write_text(json.dumps(s))
        rows.append({"rank": len(rows) + 1, "name": name.upper(), "current_count": n, "matchmaker_count": n,
                     "institute": "NHGRI", "selected": True})
    (root / "matchmaker").mkdir(parents=True)
    pd.DataFrame(rows).to_csv(root / "matchmaker" / "program_officers_all.tsv", sep="\t", index=False)
    with nratlas.Atlas(root / "atlas") as a:
        for key, *_ in OFFICERS:
            a.add_summary(root / "summaries" / f"po_{key}.json", {"embed_model": "nomic-embed-text"}, client)
    return root / "atlas"


def test_sweet_spot(tmp_path, ollama):
    ssd = tmp_path / "ss"
    _study(ssd, ollama)
    po = tmp_path / "po"
    atlas_path = _po_run(po, ollama)
    # the aims embedding (model nomic-embed-text, like the officer atlas) is reused
    offs = sweetspot.officer_fit(po, json.loads((ssd / "fit" / "aims.json").read_text()), atlas_path,
                                 {"embed_model": "nomic-embed-text"})
    ann = next(o for o in offs if o["name"] == "Ann Eqtl")
    assert ann["matchmaker_count"] == 9 and ann["matchmaker_share"] == 1.0 and ann["embed_percentile"] is not None
    cat = next(o for o in offs if o["name"] == "Cat Other")
    assert cat["matchmaker_share"] == round(2 / 9, 3)
    res = sweetspot.build(po, ssd, _client(ollama), {"top_pairs": 2}, atlas_path=atlas_path,
                          atlas_cfg={"embed_model": "nomic-embed-text"})
    assert len(res["pairs"]) == 3 * 2 and res["pairs"][0]["score"] >= res["pairs"][-1]["score"]
    top = res["pairs"][0]
    assert top["score"] == round(top["po_fit"] * top["section_score"] * (0.5 + 0.5 * top["section_novelty"]), 4)
    assert len(res["top"]) == 2 and res["top"][0]["advice"]["lead_aim"] == "Lead with Aim 1."
    sent = next(c for c in FakeOllama.calls if "(sweet spot)" in json.dumps(c.get("messages", "")))
    assert "Little single-cell work." in sent["messages"][1]["content"]   # the officer's gaps reach the LLM
    html = (ssd / "sweet_spot.html").read_text()
    assert "<svg" in html and "relevant and new to them" in html and "Ann Eqtl" in html and "do not contact" in html
    md = (ssd / "sweet_spot.md").read_text()
    assert "## Matrix" in md and "**Critiques to pre-empt:**" in md
    # CLI, no LLM
    cfg = tmp_path / "c.yaml"
    cfg.write_text(json.dumps({"atlas": {"path": str(atlas_path), "embed_model": "nomic-embed-text"},
                               "summarize": {"ollama": {"model": "fake-model", "port": ollama}}}))
    r = CliRunner().invoke(main, ["sweetspot", "-c", str(cfg), "--po-run", str(po), "--ss-run", str(ssd),
                                  "--out", str(tmp_path / "sw"), "--no-llm"])
    assert r.exit_code == 0, r.output
    assert "3 officers x 2 sections" in r.output and (tmp_path / "sw" / "sweet_spot.html").exists()
    r = CliRunner().invoke(main, ["sweetspot", "-c", str(cfg), "--po-run", str(tmp_path / "nothing"),
                                  "--ss-run", str(ssd), "--no-llm"])
    assert r.exit_code == 1 and "No officer summaries" in r.output


# ------------------------------------------------------------------ refresh

def test_refresh_roster_changes(tmp_path):
    ss = tmp_path / "study_section"
    (ss / "rosters").mkdir(parents=True)
    (ss / "fit").mkdir()

    def write(members, rec, scores):
        (ss / "rosters" / "members.json").write_text(json.dumps({
            "sections": [{"key": "GVX"}], "members": [
                {"key": k, "name": n, "sections": [{"section": "GVX", "role": r}]} for k, n, r in members]}))
        (ss / "fit" / "section_fit.json").write_text(json.dumps({
            "recommended": rec, "sections": [{"section": s, "score": v} for s, v in scores.items()]}))

    write([("rv_a", "Ann A", "standing"), ("rv_b", "Bo B", "temporary")], "GVX", {"GVX": 0.6})
    before = refresh.snapshot(tmp_path, None, ss)
    write([("rv_a", "Ann A", "standing"), ("rv_b", "Bo B", "standing"), ("rv_c", "Cy C", "temporary")],
          "GVX", {"GVX": 0.7})
    after = refresh.snapshot(tmp_path, None, ss)
    rep = refresh.diff(before, after)
    x = rep["study_section"]["sections"][0]
    assert x["joined"] == [["Cy C", "temporary"]] or x["joined"] == [("Cy C", "temporary")]
    assert x["role"] == [("Bo B", "temporary", "standing")] and x["left"] == []
    md = refresh.render_markdown(rep, {"config": "c.yaml"})
    assert "## Study-section rosters" in md and "joined: Cy C (temporary)" in md
    assert "Bo B: temporary → standing" in md and "GVX score 0.60 → 0.70" in md
    # no study-section folder: no section in the report
    assert refresh.diff({}, refresh.snapshot(tmp_path / "none"))["study_section"] is None


# ------------------------------------------------------------------ CLI

def test_cli_studysection_s4(tmp_path, ollama, monkeypatch):
    aims = cli_env(tmp_path, monkeypatch)
    cfg = tmp_path / "config.yaml"
    cfg.write_text(json.dumps({"output_dir": str(tmp_path / "res"), **_cfg(ollama)}))
    r = CliRunner().invoke(main, ["ss", str(aims), "-c", str(cfg), "--no-overlap", "--meetings", "1"])
    assert r.exit_code == 0, r.output
    assert "Fit (2 aims, split by headings)" in r.output and "Recommended section: " in r.output
    out = tmp_path / "res" / "study_section" / "fit"
    for f in ("aims.json", "section_fit.json", "section_fit.md", "member_fit.csv", "members/rv_vance_otto.json"):
        assert (out / f).exists(), f
    # the CLI records the settings each stage ran with (--meetings 1 overrides the config)
    st = tmp_path / "res" / "study_section" / ".settings"
    assert {p.name for p in st.iterdir()} == {"similar.json", "sections.json", "roster.json", "members.json"}
    assert json.loads((st / "roster.json").read_text())["roster"]["meetings"] == 1
    assert json.loads((st / "similar.json").read_text())["aims_sha256"]


def test_settings_stamp(tmp_path):
    """New stamps are backdated (existing outputs are adopted); changed stamps are fresh,
    so Snakemake reruns a stage whose outputs the CLI made with other settings."""
    import os
    ss = studysection.settings({})
    p = studysection.settings_stamp(ss, tmp_path, "sections")
    assert p == tmp_path / ".settings" / "sections.json" and p.stat().st_mtime == 0
    studysection.settings_stamp(ss, tmp_path, "sections")
    assert p.stat().st_mtime == 0                                   # unchanged: not rewritten
    ss["sections"]["n_sections"] = 1
    studysection.settings_stamp(ss, tmp_path, "sections")
    assert p.stat().st_mtime > 1e9 and json.loads(p.read_text())["sections"]["n_sections"] == 1
    a = studysection.settings_stamp(ss, tmp_path, "similar", "Aim 1. X")
    os.utime(a, (5, 5))
    studysection.settings_stamp(ss, tmp_path, "similar", "Aim 1. Y")   # other aims text
    assert a.stat().st_mtime > 1e9


def test_norm_reply_matches_aim_labels():
    ids = ["Aim 1", "Aim 2"]
    r = nrfit._norm_reply({"class": "Adjacent", "per_aim": [
        {"aim": "Aim 2: Define the neoantigens", "level": "core"},
        {"aim": "1", "level": "adjacent"}]}, ids)
    assert r["class"] == "adjacent" and [x["level"] for x in r["per_aim"]] == ["adjacent", "core"]
    r = nrfit._norm_reply({"class": "great", "per_aim": [{"aim": "First aim", "level": "peripheral"},
                                                          {"aim": "Second aim", "level": "bogus"}]}, ids)
    assert r["class"] == "peripheral" and [x["level"] for x in r["per_aim"]] == ["peripheral", "none"]
    r = nrfit._norm_reply({"class": "outside", "per_aim": [{"aim": "Specific Aim II", "level": "core"}]},
                          ["Aim I", "Aim II"])
    assert [x["level"] for x in r["per_aim"]] == ["none", "core"]
