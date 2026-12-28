"""Reviewer roster history (added / last seen / former / retired) and the two-tab networks page."""

import json
import re

from click.testing import CliRunner

from nih_reporter import atlas as nratlas
from nih_reporter import viewer
from nih_reporter.cli import main

from test_study_section_s3 import CFG, TEAM, _team


def person(key, section, role, meetings=()):
    return {"key": key, "sections": [{"section": section, "role": role, "standing": role in ("standing", "chair"),
                                      "term_end": 2028 if role == "standing" else None,
                                      "meetings": list(meetings), "n_meetings": len(meetings)}]}


def roster(generated_at, people):
    return {"generated_at": generated_at + "T12:00:00+00:00", "members": people}


ROSTER_1 = roster("2025-06-01", [
    person("rv_ada_one", "GVX", "standing"), person("rv_bo_two", "GVX", "temporary", ["2025-03-10"]),
    person("rv_cy_three", "GHD", "temporary", ["2025-05-20", "2025-01-15"]), person("rv_di_four", "GHD", "standing"),
    person("rv_ed_five", "GHD", "standing"), person("rv_fay_six", "GVX", "standing")])
# a year later: Bo (temporary) and Di (standing) are gone, Cy reviewed again
ROSTER_2 = roster("2026-06-01", [
    person("rv_ada_one", "GVX", "standing"), person("rv_cy_three", "GHD", "temporary", ["2026-02-01"]),
    person("rv_ed_five", "GHD", "standing"), person("rv_fay_six", "GVX", "standing")])


def _store(tmp_path, ollama):
    client = _team(tmp_path, ollama, with_cards=False)
    store = tmp_path / "atlas"
    with nratlas.Atlas(store) as a:
        for key, *_ in TEAM:
            a.add_summary(tmp_path / "summaries" / f"{key}.json", CFG, client)
    return store, client


def test_roster_history_and_retire(tmp_path, ollama):
    store, client = _store(tmp_path, ollama)
    with nratlas.Atlas(store) as a:
        assert a.record_roster(ROSTER_1) == 6
        s = a.roster_summary()
        assert s["bo_two"]["last_seen"] == "2025-03-10"          # temporary: their meeting
        assert s["ada_one"]["last_seen"] == "2025-06-01"         # standing: the day the roster was read
        assert s["cy_three"]["first_seen"] == "2025-01-15" and s["cy_three"]["last_meeting"] == "2025-05-20"
        assert all(v["on_latest_roster"] for v in s.values())
        a.record_roster(ROSTER_2)
        s = a.roster_summary()
        assert not s["bo_two"]["on_latest_roster"] and s["cy_three"]["last_seen"] == "2026-02-01"
        assert s["cy_three"]["first_seen"] == "2025-01-15"     # first date kept across runs
        # Bo: temporary, 448 days unseen -> retired; Di: standing -> kept by default
        gone = a.retire(365, None, today="2026-06-01")
        assert [g["po_key"] for g in gone] == ["bo_two"] and gone[0]["role"] == "temporary"
        assert a.retire(365, None, today="2026-06-01") == []    # once only
        meta, vecs = a.officer_table(CFG)
        keys = {m["po_key"] for m in meta}
        assert "bo_two" not in keys and "di_four" in keys and len(vecs) == 5
        di = next(m for m in meta if m["po_key"] == "di_four")
        assert di["roster"]["on_latest_roster"] is False and di["roster"]["standing"]
        assert len(a.officer_table(CFG, include_retired=True)[0]) == 6
        h = a.history().set_index("po_key")
        assert h.loc["bo_two", "status"] == "retired" and h.loc["di_four", "status"] == "former"
        assert h.loc["ada_one", "status"] == "on latest roster" and h.loc["ada_one", "added"]
        # standing members retire only when standing_days is set
        assert [g["po_key"] for g in a.retire(365, 300, today="2026-06-01")] == ["di_four"]
        # back on a roster -> back in the network
        a.record_roster(roster("2026-10-01", ROSTER_2["members"] + [person("rv_bo_two", "GVX", "temporary",
                                                                           ["2026-09-20"])]))
        assert "bo_two" in {m["po_key"] for m in a.officer_table(CFG)[0]}


def test_retire_people_added_before_roster_dates(tmp_path, ollama):
    store, _ = _store(tmp_path, ollama)
    with nratlas.Atlas(store) as a:
        # no roster rows at all: counted as temporary, last seen when last added
        assert a.retire(365, None, today="2000-01-01") == []
        assert {g["po_key"] for g in a.retire(365, None, today="2099-01-01")} == {k[3:] for k, *_ in TEAM}
        a.record_roster(ROSTER_2)                                  # on a roster again -> un-retired
        assert len(a.officer_table(CFG)[0]) == 4


def test_build_reviewer_history_and_viewer(tmp_path, ollama):
    store, client = _store(tmp_path, ollama)
    nratlas.update_reviewer_history(store, ROSTER_1, {"temporary_days": 365}, today="2025-06-01")
    res = nratlas.update_reviewer_history(store, ROSTER_2, {"temporary_days": 365}, today="2026-06-01")
    assert res["on_roster"] == 4 and [g["po_key"] for g in res["retired_now"]] == ["bo_two"]
    b = nratlas.build(store, CFG, client)
    assert b["n_officers"] == 5 and b["history"] == {"on latest roster": 4, "former": 1, "retired": 1}
    tsv = (store / "build" / "reviewer_history.tsv").read_text().splitlines()
    assert tsv[0].startswith("po_key\tname\tinstitution\tstatus") and len(tsv) == 7
    html = (store / "network.html").read_text()
    data = json.loads(re.search(r"var DATA = (\{.*?\});\n", html, re.S).group(1).replace("<\\/", "</"))
    di = next(n for n in data["nodes"] if n["id"] == "di_four")
    ada = next(n for n in data["nodes"] if n["id"] == "ada_one")
    assert di["former"] and di["last_seen"] == "2025-06-01" and not ada["former"]
    labels = [f["label"] for f in ada["facts"]]
    assert "added to this network" in labels and "last on a roster (latest)" in labels
    assert 'id="formerchk"' in html


def _page(folder, kind, n):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "network.html").write_text(
        f'<!doctype html><html><head><title>{kind}</title></head><body><a href="summaries/x.md">md</a>'
        f'<script>var DATA = {{"kind": "{kind}"}};</script></body></html>')
    (folder / "build").mkdir(exist_ok=True)
    (folder / "build" / "build.json").write_text(json.dumps({"n_officers": n, "n_modules": 2,
                                                             "built_at": "2026-12-20T00:00:00",
                                                             "history": {"former": 3, "retired": 1}}))


def _blocks(html):
    tabs = json.loads(re.search(r"var TABS = (\[.*?\]);\n", html, re.S).group(1))
    pages = [json.loads(m) for m in re.findall(r'<script type="application/json" id="page-\d+">(.*?)</script>',
                                               html, re.S)]
    return tabs, pages


def test_render_combined(tmp_path):
    _page(tmp_path / "atlas", "program_officer", 9)
    _page(tmp_path / "res" / "study_section" / "atlas", "reviewer", 220)
    out = viewer.render_combined(tmp_path / "res" / "networks.html",
                                 viewer.network_tabs(tmp_path / "atlas", tmp_path / "res" / "study_section" / "atlas"))
    html = out.read_text()
    tabs, pages = _blocks(html)
    assert [t["id"] for t in tabs] == ["officers", "reviewers"]
    assert tabs[0]["label"] == "Program officers (9)" and tabs[1]["label"] == "Study-section reviewers (220)"
    assert "3 former, 1 retired" in tabs[1]["meta"] and "built 2026-12-20" in tabs[0]["meta"]
    # pages are embedded whole, with links resolved from where each was built
    assert '<base href="../atlas/">' in pages[0] and '<base href="study_section/atlas/">' in pages[1]
    assert 'var DATA = {"kind": "reviewer"}' in pages[1]
    # the embedded pages can't close the outer <script> blocks
    assert html.count("</script>") == 3 and "__TITLE__" not in html and "__PAGES__" not in html
    # a missing page is skipped
    tabs, _ = _blocks(viewer.render_combined(tmp_path / "one.html",
                                             viewer.network_tabs(tmp_path / "atlas", tmp_path / "nope")).read_text())
    assert [t["id"] for t in tabs] == ["officers"]


def test_cli_networks_and_history(tmp_path, ollama, monkeypatch):
    monkeypatch.chdir(tmp_path)
    store, _ = _store(tmp_path, ollama)
    nratlas.update_reviewer_history(store, ROSTER_2, today="2026-06-01")
    _page(tmp_path / "officers", "program_officer", 3)
    _page(store, "reviewer", 6)
    cfg = tmp_path / "c.yaml"
    cfg.write_text(f"output_dir: {tmp_path / 'res'}\natlas: {{enabled: true, path: {tmp_path / 'officers'}}}\n"
                   f"study_section: {{enabled: true, atlas: {{path: {store}}}}}\n")
    r = CliRunner().invoke(main, ["atlas", "networks", "--config", str(cfg)])
    assert r.exit_code == 0, r.output
    assert (tmp_path / "res" / "networks.html").exists() and "program officer, reviewer" in r.output
    r = CliRunner().invoke(main, ["atlas", "history", "--config", str(cfg), "--tsv", str(tmp_path / "h.tsv")])
    assert r.exit_code == 0, r.output
    assert "4 on latest roster" in r.output and "2 former" in r.output and (tmp_path / "h.tsv").exists()
    r = CliRunner().invoke(main, ["atlas", "networks", "--config", str(cfg), "--officers", "x", "--reviewers", "y"])
    assert r.exit_code != 0 and "No network.html" in r.output
