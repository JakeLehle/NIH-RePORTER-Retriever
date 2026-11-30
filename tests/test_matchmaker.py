"""Matchmaker selection + run tests. Offline: the PO fixture is a real Matchmaker
response (names and counts only) for a functional-genomics aims paragraph."""

import json
from pathlib import Path

import pandas as pd
import pytest

from nih_reporter import matchmaker
from nih_reporter.matchmaker import (MatchmakerClient, MatchmakerError, knee_count, select_officers,
                                     upper_percentile_threshold, upper_quartile_threshold)
from nih_reporter.queries import build_queries

DATA = Path(__file__).parent / "data"
PO = json.loads((DATA / "matchmaker_po.json").read_text())
COUNTS = [r["projects_counts"] for r in PO["results"]]


def test_real_distribution_shape():
    assert len(COUNTS) == 150 and sorted(COUNTS)[75] == 2 and COUNTS.count(1) == 73


# Current (actively funded) counts per officer from the live test in the README:
# 111 officers, 73 with one similar grant.
LIVE = [21, 13, 8, 7, 6, 6, 6, 5, 5, 4] + [3] * 8 + [2] * 20 + [1] * 73


def test_upper_quartile_live_distribution():
    # singletons dropped -> 38 officers, median 2, Q3 3.75 -> rounded down to 3
    t, info = upper_quartile_threshold(LIVE)
    assert info["n_considered"] == 38 and info["median"] == 2 and info["q3"] == 3.75
    assert t == 3 and sum(c >= t for c in LIVE) == 18
    t2, why = select_officers(LIVE, "upper_quartile")
    assert t2 == 3 and "rounded down to 3" in why


# Current counts per officer from the server run (HPV/HNSCC aims): 109 officers,
# 43 with 2+ similar active grants. The officers chosen by hand there were the 7 with >= 4.
SERVER = [18, 7, 5, 5, 4, 4, 4] + [3] * 15 + [2] * 21 + [1] * 66


def test_upper_percentile_default_top_10_percent():
    t, why = select_officers(SERVER)  # upper_percentile at 0.90 is the default
    assert t == 4 and sum(c >= t for c in SERVER) == 7
    assert "top 10%" in why and "rounded down to 4" in why
    # 0.75 reproduces the old upper_quartile result (22 officers: too broad)
    assert select_officers(SERVER, "upper_percentile", 0.75)[0] == 3
    assert select_officers(SERVER, "upper_quartile")[0] == 3
    assert sum(c >= 3 for c in SERVER) == 22


def test_upper_percentile_interpolates_and_rounds_down():
    # inclusive percentiles of [2..9]: P90 = 8.3 -> 8, P87.5 = 8.125 -> 8, P50 = 5.5 -> 5
    for pct, value, t in [(0.90, 8.3, 8), (0.875, 8.125, 8), (0.50, 5.5, 5)]:
        got_t, info = upper_percentile_threshold([1, 2, 3, 4, 5, 6, 7, 8, 9], 2, pct)
        assert info["cutoff_value"] == pytest.approx(value) and got_t == t
    with pytest.raises(ValueError):
        upper_percentile_threshold([2, 3], 2, 90)


def test_upper_quartile_rounds_down_and_guards():
    # Q3 of [2,3,4,5,6,7,8,9] = 7.25 -> 7 (rounded down, never up)
    t, info = upper_quartile_threshold([1, 1, 2, 3, 4, 5, 6, 7, 8, 9])
    assert info["q3"] == 7.25 and t == 7
    # with min_projects=1 the median can be 1 -> threshold raised to 2
    t, info = upper_quartile_threshold([1, 1, 1, 1, 1, 1, 2], min_projects=1)
    assert info["median"] == 1 and t == 2 and info["median_guard"]
    # nobody with 2+ grants -> nobody selected
    t, info = upper_quartile_threshold([1, 1, 1])
    assert t == 2 and info["q3"] is None
    assert upper_quartile_threshold([5])[0] == 5


@pytest.mark.parametrize("method,value,expected_t,expected_n", [
    ("upper_quartile", None, 4, 26),  # website counts: 77 officers with 2+, Q3 = 4
    ("upper_percentile", None, 7, 9),   # P90 of those 77 officers = 7 -> keep >= 7
    ("knee", None, 4, 26),
    ("above_median", None, 3, 38),
    ("min_projects", 5, 5, 18),
    ("top_n", 10, 6, 13),      # 10th-ranked has 6; all officers tied at 6 are kept
    ("coverage", 0.5, 4, 26),  # top officers managing >= 50% of matched projects
])
def test_selection_methods(method, value, expected_t, expected_n):
    t, why = select_officers(COUNTS, method, value)
    assert t == expected_t, why
    assert sum(c >= t for c in COUNTS) == expected_n


def test_floor_and_cap():
    t, _ = select_officers(COUNTS, "top_n", 140, min_projects=2)
    assert t == 2  # floor removes singletons even if top_n would reach them
    t, why = select_officers(COUNTS, "knee", max_officers=5)
    assert sum(c >= t for c in COUNTS) <= 5 and "capped" in why
    with pytest.raises(ValueError):
        select_officers(COUNTS, "bogus")


def test_knee_edge_cases():
    assert knee_count([3, 3, 3]) == 3
    assert knee_count([]) == 0
    assert knee_count([50, 40, 2, 1, 1, 1, 1, 1, 1, 1]) in (2, 40)


class FakeResponse:
    def __init__(self, status, payload=None, text=""):
        self.status_code, self._payload = status, payload
        self.text = text or json.dumps(payload)

    def json(self):
        if self._payload is None:
            raise ValueError("not json")
        return self._payload


class FakeSession:
    def __init__(self, captcha=False):
        self.headers, self.calls, self.captcha = {}, [], captcha

    def post(self, url, json=None, timeout=None):
        self.calls.append((url, json))
        if self.captcha:
            return FakeResponse(200, None, "<html>captcha</html>")
        if url.endswith("ProjectPO"):
            return FakeResponse(200, PO)
        assert json["limit"] == 500 and json["offset"] == 0
        page = [{"core_project_num": f"R01XX{i:06d}", "project_title": "t", "is_active": "Y"}
                for i in range(500)]
        return FakeResponse(200, {"meta": {"total": 500}, "results": page})


class FakeAPI:
    """Stands in for the RePORTER API: grant i is managed by officer i % 7, except
    that Matchmaker's top officer (Gilchrist) has handed every grant to 'New Officer'."""

    def __init__(self):
        self.calls = []

    def search(self, criteria):
        self.calls.append(criteria)
        assert criteria["include_active_projects"] is True
        res = []
        for core in criteria["project_nums"]:
            i = int(core[-6:])
            if i % 10 == 9:  # some similar grants are no longer active -> not returned
                continue
            name = ["NEW OFFICER", "MICHAEL J PAZIN", "AMANDA JOY PRICE", "ALISON Q YAO",
                    "ERIN EMILY GRAY", "LISA CHADWICK", "DOUGLAS S KIM"][i % 7]
            res.append({"appl_id": i, "core_project_num": core, "subproject_id": None, "award_type": "5",
                        "fiscal_year": 2026, "program_officers": [{"full_name": name}],
                        "agency_ic_admin": {"abbreviation": "NHGRI"}, "project_title": "t"})
        return {"results": res}


def test_run_matchmaker_current_counts(tmp_path, monkeypatch):
    monkeypatch.setattr(matchmaker.time, "sleep", lambda s: None)
    session, api = FakeSession(), FakeAPI()
    client = MatchmakerClient(min_interval=0, session=session)
    stats = matchmaker.run_matchmaker("enhancer variants MPRA " * 20, tmp_path, client=client,
                                      api_client=api, group="Aims v1", method="top_n", value=3)
    payload = session.calls[0][1]
    assert payload["criteria"]["include_active_projects"] is True
    assert payload["criteria"]["text"].startswith("enhancer variants")
    assert len(session.calls) == 2               # PO table + all 500 similar projects
    assert len(api.calls) == 5                   # 500 grants looked up in batches of 100
    assert stats["similar_grants_resolved"] == 450

    ranked = pd.read_csv(tmp_path / "program_officers_all.tsv", sep="\t")
    top = ranked.set_index("name")
    # Gilchrist tops Matchmaker's list but manages none of the grants now
    assert "Daniel A Gilchrist" in stats["stale_matchmaker_officers"]
    assert "Daniel A Gilchrist" not in set(ranked.loc[ranked["selected"], "name"])
    assert top.loc["New Officer", "current_count"] > 0 and top.loc["New Officer", "matchmaker_count"] == 0
    assert top.loc["Michael J Pazin", "matchmaker_count"] == 26

    selected = pd.read_csv(tmp_path / "program_officers.tsv", sep="\t")
    assert len(selected) == 7  # all 7 current officers tie on ~64 grants; ties kept
    sim = pd.read_csv(tmp_path / "similar_projects.tsv", sep="\t")
    assert len(sim) == 500 and sim["currently_active"].sum() == 450
    assert "Daniel A Gilchrist" in (tmp_path / "selection.md").read_text()

    # the selected table is directly usable as a pipeline input
    specs = build_queries({"program_officers": str(tmp_path / "program_officers.tsv")})
    assert len(specs) == 7 and all(s.group == "Aims v1" for s in specs)
    assert {"first_name": "Michael", "last_name": "Pazin"} in [s.criteria["po_names"][0] for s in specs]


def test_run_matchmaker_website_counts(tmp_path, monkeypatch):
    monkeypatch.setattr(matchmaker.time, "sleep", lambda s: None)
    client = MatchmakerClient(min_interval=0, session=FakeSession())
    stats = matchmaker.run_matchmaker("text", tmp_path, client=client, api_client=FakeAPI(),
                                      count_source="matchmaker")
    # duplicate Matchmaker rows (e.g. 'CHADWICK, LISA' / 'CHADWICK, LISA ') are merged
    assert stats["threshold"] == upper_percentile_threshold(
        pd.read_csv(tmp_path / "program_officers_all.tsv", sep="\t")["matchmaker_count"].tolist())[0]
    assert (tmp_path / "aims_extracted.txt").read_text() == "text\n"
    ranked = pd.read_csv(tmp_path / "program_officers_all.tsv", sep="\t")
    assert len(ranked) == 136 and ranked["name"].is_unique
    assert ranked.loc[ranked["name"] == "Courtney Rose Pinard", "matchmaker_count"].item() == sum(
        r["projects_counts"] for r in PO["results"] if r["full_name"].startswith("PINARD, COURTNEY"))
    assert stats["stale_matchmaker_officers"] == []
    specs = build_queries({"program_officers": str(tmp_path / "program_officers.tsv")})
    assert specs[0].criteria["po_names"] == [{"first_name": "Daniel", "last_name": "Gilchrist"}]


def test_matchmaker_errors(tmp_path, monkeypatch):
    monkeypatch.setattr(matchmaker.time, "sleep", lambda s: None)
    client = MatchmakerClient(min_interval=0, session=FakeSession(captcha=True))
    with pytest.raises(MatchmakerError, match="captcha"):
        matchmaker.run_matchmaker("some text", tmp_path, client=client, api_client=FakeAPI())
    with pytest.raises(MatchmakerError, match="15,000"):
        matchmaker.run_matchmaker("x" * 15001, tmp_path, client=client)
    with pytest.raises(MatchmakerError, match="empty"):
        matchmaker.run_matchmaker("   ", tmp_path, client=client)
