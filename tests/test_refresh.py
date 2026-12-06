"""Refresh: snapshots, 'what changed' diff, report, and the refresh command."""

import json
import shutil
from pathlib import Path

from click.testing import CliRunner

from nih_reporter import refresh
from nih_reporter.cli import main
from nih_reporter.landscape import build_grant_file, check_grant_files

DATA = Path(__file__).parent / "data"


def _results(tmp_path, officers=("Michael Pazin", "Daniel Gilchrist")):
    out = tmp_path / "results"
    gf = out / "grants" / "po_pazin_michael.json"
    build_grant_file(DATA / "raw_po.json", gf)
    of = out / "grants" / "opp_rfa_x.json"
    build_grant_file(DATA / "raw_opportunity.json", of)
    check_grant_files([gf, of], [DATA / "raw_po.json", DATA / "raw_opportunity.json"], out / "grants" / "manifest.json")
    (out / "matchmaker").mkdir(parents=True, exist_ok=True)
    rows = "\n".join(f"{n.split()[0]}\t{n.split()[-1]}" for n in officers)
    (out / "matchmaker" / "program_officers.tsv").write_text(f"first_name\tlast_name\n{rows}\n")
    return out


def _atlas(tmp_path, modules):
    a = tmp_path / "atlas" / "build"
    a.mkdir(parents=True, exist_ok=True)
    (a / "build.json").write_text(json.dumps({"built_at": "x", "modules": {
        str(mid): {"name": name, "members": members} for mid, (name, members) in modules.items()}}))
    return tmp_path / "atlas"


def _edit_portfolio(out, drop=1, add=("R01NEW000001", "A new grant")):
    gf = out / "grants" / "po_pazin_michael.json"
    doc = json.loads(gf.read_text())
    removed = [g["core_project_num"] for g in doc["grants"][:drop]]
    doc["grants"] = doc["grants"][drop:]
    if add:
        doc["grants"].append(dict(doc["grants"][0], core_project_num=add[0], title=add[1]))
    doc["overview"]["n_grants"] = len(doc["grants"])
    doc["overview"]["total_award_latest_fy"] += 250000
    gf.write_text(json.dumps(doc))
    return removed


def test_snapshot(tmp_path):
    out = _results(tmp_path)
    snap = refresh.snapshot(out, _atlas(tmp_path, {1: ("Genomics", ["pazin_michael"])}))
    assert set(snap["portfolios"]) == {"po_pazin_michael", "opp_rfa_x"}
    p = snap["portfolios"]["po_pazin_michael"]
    assert p["n_grants"] == 3 and len(p["grants"]) == 3 and p["label"] == "Michael Pazin"
    assert snap["selected_officers"] == ["Daniel Gilchrist", "Michael Pazin"]
    assert snap["modules"] == {"pazin_michael": {"module": 1, "name": "Genomics"}}
    assert refresh.snapshot(tmp_path / "nothing")["portfolios"] == {}


def test_diff_and_report(tmp_path):
    out = _results(tmp_path)
    atlas = _atlas(tmp_path, {1: ("Genomics", ["pazin_michael", "gilchrist_daniel"])})
    before = refresh.snapshot(out, atlas)
    removed = _edit_portfolio(out)
    (out / "matchmaker" / "program_officers.tsv").write_text("first_name\tlast_name\nMichael\tPazin\nLisa\tChadwick\n")
    _atlas(tmp_path, {1: ("Genomics", ["pazin_michael"]), 2: ("Variant effects", ["gilchrist_daniel", "chadwick_lisa"])})
    after = refresh.snapshot(out, atlas)
    rep = refresh.diff(before, after)
    p = {x["id"]: x for x in rep["portfolios"]}
    assert p["po_pazin_michael"]["status"] == "changed" and p["opp_rfa_x"]["status"] == "unchanged"
    assert p["po_pazin_michael"]["new_grants"] == [("R01NEW000001", "A new grant")]
    assert [k for k, _ in p["po_pazin_michael"]["gone_grants"]] == removed
    assert rep["officers_added"] == ["Lisa Chadwick"] and rep["officers_removed"] == ["Daniel Gilchrist"]
    assert rep["module_moves"] == [{"po_key": "gilchrist_daniel", "from": "Genomics", "to": "Variant effects"}]
    assert rep["atlas_new_officers"] == ["chadwick_lisa"]
    md = refresh.render_markdown(rep, {"config": "c.yaml", "started_at": "s", "finished_at": "f", "status": "ok"})
    assert "**New:** R01NEW000001 — A new grant" in md and "No longer listed" in md
    assert "**Now selected:** Lisa Chadwick" in md and "gilchrist_daniel: Genomics → Variant effects" in md
    assert "$5.5M → $5.7M" in md          # 5.47M + 0.25M


def test_first_run_and_dropped_portfolio(tmp_path):
    out = _results(tmp_path)
    after = refresh.snapshot(out)
    rep = refresh.diff({"portfolios": {}}, after)
    assert rep["first_run"] and {p["status"] for p in rep["portfolios"]} == {"new"}
    before = after
    manifest = json.loads((out / "grants" / "manifest.json").read_text())
    manifest["files"] = [f for f in manifest["files"] if "opp_rfa_x" not in f["file"]]
    (out / "grants" / "manifest.json").write_text(json.dumps(manifest))
    rep = refresh.diff(before, refresh.snapshot(out))
    assert {p["id"]: p["status"] for p in rep["portfolios"]}["opp_rfa_x"] == "dropped"


def test_llm_work_counts_only_this_refresh(tmp_path):
    after = {"portfolios": {}, "summaries": {
        "po_a": {"generated_at": "2026-12-05T10:00:00+00:00",
                 "timing": {"digests_run": 3, "digests_from_cache": 40, "synthesis_from_cache": False}},
        "po_b": {"generated_at": "2026-12-05T10:01:00+00:00",
                 "timing": {"digests_run": 0, "digests_from_cache": 20, "synthesis_from_cache": True}},
        "po_old": {"generated_at": "2026-11-01T00:00:00+00:00", "timing": {"digests_run": 99}}}}
    w = refresh.diff({"portfolios": {}}, after, started_at="2026-12-05T09:00:00+00:00")["llm_work"]
    assert w == {"summaries_redone": 2, "digests_run": 3, "digests_cached": 60, "syntheses_run": 1, "syntheses_cached": 1}


def test_refresh_command(tmp_path, monkeypatch):
    out = _results(tmp_path)
    cfg = tmp_path / "config.yaml"
    cfg.write_text(f"output_dir: {out}\nsummarize:\n  enabled: false\n")
    calls = []

    def fake_snakemake(cmd):
        calls.append(cmd)
        _edit_portfolio(out, drop=0)       # the "pipeline" finds one new grant
        return 0

    monkeypatch.setattr("nih_reporter.cli.subprocess.call", fake_snakemake)
    r = CliRunner().invoke(main, ["refresh", str(cfg)])
    assert r.exit_code == 0, r.output
    cmd = calls[0]
    assert cmd[1] == "-s" and "--forcerun" in cmd and cmd[cmd.index("--forcerun") + 1:cmd.index("--forcerun") + 3] == ["fetch_query", "matchmaker"]
    assert "2 portfolios, 1 changed" in r.output
    report = (out / "refresh_report.md").read_text()
    assert "R01NEW000001" in report and "status:** ok" in report
    assert len(list((out / "refresh_reports").glob("*.md"))) == 1
    assert len(list((out / "refresh_reports").glob("*.json"))) == 1


def test_stale_lock_hint(tmp_path, monkeypatch):
    cfg = tmp_path / "config.yaml"
    cfg.write_text(f"output_dir: {tmp_path / 'out'}\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("nih_reporter.cli.subprocess.call", lambda cmd: 1)
    r = CliRunner().invoke(main, ["run", str(cfg)])
    assert r.exit_code == 1 and "--unlock" not in r.output          # failure without a lock: no hint
    (tmp_path / ".snakemake" / "locks").mkdir(parents=True)
    (tmp_path / ".snakemake" / "locks" / "0.input.lock").write_text("x")
    r = CliRunner().invoke(main, ["run", str(cfg)])
    assert r.exit_code == 1 and f"nih-reporter run {cfg} --unlock" in r.output
    calls = []
    monkeypatch.setattr("nih_reporter.cli.subprocess.call", lambda cmd: calls.append(cmd) or 0)
    r = CliRunner().invoke(main, ["run", str(cfg), "--unlock"])
    assert r.exit_code == 0 and calls[0][-1] == "--unlock"
