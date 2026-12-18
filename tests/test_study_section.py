"""Study-section mode, phase S1: similar grants, overlap screen, section ranking.

Offline: Matchmaker, the RePORTER API and CSR's index are faked. Grant numbers,
titles and names are invented; the study-section name formats are the real ones."""

import json
from datetime import date
from pathlib import Path

import pytest
import requests
from click.testing import CliRunner

from nih_reporter import overlap as ov
from nih_reporter import sections as sec
from nih_reporter import studysection
from nih_reporter.cli import main
from nih_reporter.similar import competing_review, current_fy, find_similar

AIMS = """Specific Aims

Noncoding variants change enhancer activity in disease. We will map them.

Aim 1. Measure variant effects on enhancers with MPRA in iPSC-derived neurons, which no funded
project has done at this scale.

Aim 2. Link enhancers to target genes with CRISPRi screens and single-cell multiome data.
"""

GHD = "Genetics of Health and Disease Study Section[GHD]"
GCAT = "Genomics, Computational Biology and Technology Study Section[GCAT]"
GNOM = "Genome Research Study Section[GNOM-G]"


def fs(srg, name):
    return {"srg_code": srg, "name": name, "srg_flex": None, "sra_designator_code": None,
            "sra_flex_code": None, "group_code": None}


def rec(core, fy, award_type, section, appl, active=False, abstract="", activity="R01", sub=None):
    return {"appl_id": appl, "core_project_num": core, "project_num": f"{award_type}{core}-{fy - 2020:02d}",
            "fiscal_year": fy, "award_type": award_type, "full_study_section": section,
            "activity_code": activity, "is_active": active, "project_title": f"Project {core}",
            "abstract_text": abstract or f"Abstract of {core}.", "subproject_id": sub,
            "principal_investigators": [{"full_name": "Doe, Jane A"}],
            "organization": {"org_name": "UNIV A"}, "agency_ic_admin": {"abbreviation": "NHGRI"},
            "project_start_date": "2021-07-01T00:00:00", "project_end_date": "2026-06-30T00:00:00"}


# 6 similar grants: three reviewed by GHD (one via a renewal), one GCAT, one SEP, one
# with no study section; one is an R21 and one old (outside the 5-year window).
RECORDS = {
    "R01HG000001": [rec("R01HG000001", 2022, "1", fs("GCAT", GCAT), 11),
                    rec("R01HG000001", 2023, "5", fs("GCAT", GCAT), 12),
                    rec("R01HG000001", 2026, "2", fs("GHD", GHD), 13, active=True,
                        abstract="overlap:substantial enhancer MPRA in iPSC neurons"),
                    rec("R01HG000001", 2026, "3", fs("GNOM", GNOM), 14)],          # supplement: ignored
    "R01HL000002": [rec("R01HL000002", 2024, "1", fs("GHD", GHD), 21, active=True,
                        abstract="overlap:partial enhancer target genes")],
    "R01GM000003": [rec("R01GM000003", 2023, "1", fs("GCAT", GCAT), 31)],
    "U01HG000004": [rec("U01HG000004", 2023, "1", fs("ZHG1", "Special Emphasis Panel[ZHG1 HGR-P (M2)]"), 41,
                        activity="U01"),
                    rec("U01HG000004", 2024, "5", fs("ZHG1", "ZHG1-HGR-P(M2)"), 42, activity="U01")],
    "R21HG000005": [rec("R21HG000005", 2024, "1", fs("GHD", GHD), 51, activity="R21")],
    "R01HG000006": [rec("R01HG000006", 2024, "5", fs(None, None), 61)],
    "R01HG000007": [rec("R01HG000007", 2016, "1", fs("GHD", GHD), 71)],              # old
}
ORDER = ["R01HG000001", "R01HL000002", "R01GM000003", "U01HG000004", "R21HG000005", "R01HG000006",
         "R01HG000007", "R01HG000001"]  # a duplicate core number at the end


class FakeMatchmaker:
    def __init__(self):
        self.calls = []

    def similar_projects(self, text, active_only=True):
        self.calls.append((text, active_only))
        return [{"core_project_num": c, "match_score": 700 - 10 * i, "project_title": f"Project {c}",
                 "is_active": "Y"} for i, c in enumerate(ORDER)]


class FakeAPI:
    def __init__(self):
        self.calls = []

    def search(self, criteria, include_fields=None):
        self.calls.append((criteria, include_fields))
        return {"results": [r for c in criteria["project_nums"] for r in RECORDS.get(c, [])]}


INDEX_HTML = "".join(f'<li><a href="/StudySections/{d}/{b}/{c}">{c}</a></li>'
                     for d, b, c in [("DBIB", "MGG", "GHD"), ("DBIB", "BCTB", "GCAT"), ("DBIB", "MGG", "GVE")]
                     + [("DX", "YY", f"S{i:02d}") for i in range(30)])


class FakeResp:
    def __init__(self, text, status=200):
        self.text, self.status_code = text, status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")


class FakeSession:
    def __init__(self, text=INDEX_HTML, fail=False):
        self.text, self.fail, self.calls = text, fail, 0

    def get(self, url, **kw):
        self.calls += 1
        if self.fail:
            raise requests.ConnectionError("blocked")
        return FakeResp(self.text)


TODAY = date(2026, 12, 18)  # FY2027; 5-year window FY2023-FY2027


@pytest.fixture
def similar(tmp_path):
    return find_similar(AIMS, tmp_path / "similar", client=FakeMatchmaker(), api_client=FakeAPI(), today=TODAY)


# ------------------------------------------------------------------ parsing

def test_parse_section_formats():
    s = sec.parse_section(fs("GHD", GHD))
    assert (s["key"], s["kind"], s["name"]) == ("GHD", "standing", "Genetics of Health and Disease Study Section")
    assert sec.parse_section(fs("GNOM", GNOM))["key"] == "GNOM-G"
    for name in ("Special Emphasis Panel[ZRG1 CB-E (50)]", "Special Emphasis Panel[ZRG1-CB-E(50)R]"):
        p = sec.parse_section(fs("ZRG1", name))
        assert (p["key"], p["kind"], p["family"], p["irg"]) == ("ZRG1-CB-E", "csr_sep", "ZRG1-CB", "CB")
    p = sec.parse_section(fs("ZHG1", "ZHG1-HGR-P(M2)"))
    assert (p["key"], p["kind"], p["family"]) == ("ZHG1-HGR-P", "ic_sep", "ZHG1-HGR")
    assert sec.parse_section(fs(None, None)) is None and sec.parse_section(None) is None
    assert sec.parse_section(fs("NSS", "NSS")) is None
    assert sec.parse_section(fs("MRAA", None))["key"] == "MRAA"


def test_competing_review_uses_latest_new_or_renewal():
    r = competing_review(RECORDS["R01HG000001"])
    assert (r["key"], r["fiscal_year"], r["award_type"], r["source"]) == ("GHD", 2026, "2", "competing")
    # only non-competing records: fall back to the latest one with a section
    r = competing_review([rec("K00DK000009", 2022, "4N", fs("ZDK1", "ZDK1-GRB-G(M1)S"), 1),
                          rec("K00DK000009", 2023, "5", fs("ZDK1", "ZDK1-GRB-G(M1)S"), 2)])
    assert (r["key"], r["source"], r["fiscal_year"]) == ("ZDK1-GRB-G", "inferred", 2023)
    assert competing_review(RECORDS["R01HG000006"]) is None


def test_current_fy():
    assert current_fy(date(2026, 9, 30)) == 2026 and current_fy(date(2026, 10, 1)) == 2027


# ------------------------------------------------------------------ similar grants

def test_find_similar_pool_and_outputs(tmp_path):
    mm, api = FakeMatchmaker(), FakeAPI()
    res = find_similar(AIMS, tmp_path, client=mm, api_client=api, today=TODAY)
    assert mm.calls[0][1] is True and "  " not in mm.calls[0][0]
    assert "AbstractText" in api.calls[0][1] and "include_active_projects" not in api.calls[0][0]
    g = {x["core_project_num"]: x for x in res["grants"]}
    assert len(res["grants"]) == 7                                  # duplicate core dropped
    assert [x["rank"] for x in res["grants"]] == list(range(1, 8))
    assert not g["R01HG000007"]["in_pool"] and g["R01HG000007"]["in_window"] is False
    assert res["window"] == {"current_fy": 2027, "first_fy": 2023, "activity_codes": []}
    assert res["stats"]["in_pool"] == 6 and res["stats"]["pool_with_section"] == 5
    assert g["R01HG000001"]["is_active"] and g["R01HG000001"]["abstract"].startswith("overlap:substantial")
    assert g["R01HG000001"]["pis"] == ["Jane A Doe"]
    for f in ("similar_grants.json", "matchmaker_projects.json", "aims_extracted.txt"):
        assert (tmp_path / f).exists()
    r01 = find_similar(AIMS, tmp_path / "r01", client=FakeMatchmaker(), api_client=FakeAPI(), today=TODAY,
                       activity_codes=["r01"])
    assert {x["core_project_num"] for x in r01["grants"] if x["in_pool"]} == {
        "R01HG000001", "R01HL000002", "R01GM000003", "R01HG000006"}


# ------------------------------------------------------------------ ranking

def test_rank_sections(similar):
    index = {"sections": sec.parse_csr_index(INDEX_HTML), "fetched_at": "2026-12-18"}
    r = sec.rank_sections(similar, n_sections=1, csr_index=index)
    by = {s["key"]: s for s in r["sections"]}
    w = sec.rank_weight
    # GHD: renewal of grant 1 (rank 1), grant 2 (rank 2), the R21 (rank 5); grant 1's old GCAT review is not counted
    assert by["GHD"]["n_grants"] == 3 and by["GHD"]["score"] == pytest.approx(w(1) + w(2) + w(5), abs=1e-3)
    assert by["GCAT"]["n_grants"] == 1 and by["GCAT"]["score"] == pytest.approx(w(3), abs=1e-3)
    assert "GNOM-G" not in by and "R01HG000007" not in json.dumps(r["sections"])
    assert by["GHD"]["kind"] == "csr_standing" and by["GHD"]["csr_branch"] == "MGG"
    assert by["ZHG1-HGR-P"]["kind"] == "ic_sep"
    assert r["n_without_section"] == 1 and r["selected"] == ["GHD"]
    assert sum(s["share"] for s in r["sections"]) == pytest.approx(1, abs=1e-3)
    # pin + exclude + SEPs
    r = sec.rank_sections(similar, n_sections=1, pin=["gcat", "XYZ"], exclude=["GHD"], include_sep=True,
                          csr_index=index)
    assert r["selected"] == ["GCAT", "ZHG1-HGR-P"] and r["missing_pins"] == ["XYZ"]
    assert r["sep_families"][0]["family"] == "ZHG1-HGR"
    # without the CSR index, bracketed sections are plain "standing"
    r = sec.rank_sections(similar, n_sections=2)
    assert {s["kind"] for s in r["sections"] if s["key"] in ("GHD", "GCAT")} == {"standing"}
    assert r["selected"] == ["GHD", "GCAT"]


def test_old_reviews_count_less(similar):
    for g in similar["grants"]:
        if g["core_project_num"] == "R01GM000003":
            g["review"]["fiscal_year"] = 2019
    r = sec.rank_sections(similar, old_review_weight=0.5)
    gcat = next(s for s in r["sections"] if s["key"] == "GCAT")
    assert gcat["score"] == pytest.approx(0.5 * sec.rank_weight(3), abs=1e-3)


def test_csr_index_fetch_cache_and_fallback(tmp_path):
    cache = tmp_path / "csr_index.json"
    s = FakeSession()
    a = sec.fetch_csr_index(cache, session=s)
    assert a["sections"]["GHD"]["url"] == "https://grants.nih.gov/StudySections/DBIB/MGG/GHD"
    assert sec.fetch_csr_index(cache, session=s) and s.calls == 1          # cached
    assert sec.fetch_csr_index(cache, cache_days=0, session=FakeSession(fail=True))["sections"]  # stale cache
    assert sec.fetch_csr_index(tmp_path / "none.json", session=FakeSession(fail=True)) is None
    assert sec.fetch_csr_index(tmp_path / "x.json", session=FakeSession(text="<html/>")) is None


def test_section_outputs(similar, tmp_path):
    r = sec.rank_sections(similar, csr_index={"sections": sec.parse_csr_index(INDEX_HTML), "fetched_at": "x"})
    sec.write_outputs(r, tmp_path, overlap={"status": "WARN"})
    md = (tmp_path / "section_ranking.md").read_text()
    assert "**WARN**" in md and "## GHD: Genetics of Health and Disease Study Section" in md
    assert "https://reporter.nih.gov/project-details/13" in md
    assert "Special emphasis panels, grouped" in md
    csv = (tmp_path / "section_ranking.csv").read_text()
    assert csv.splitlines()[1].split(",")[1] == "GHD"
    assert json.loads((tmp_path / "sections.json").read_text())["selected"] == r["selected"]


# ------------------------------------------------------------------ overlap

def test_chunks():
    c = ov.chunks(AIMS, min_chars=60)
    assert len(c) >= 2 and any(x.startswith("Aim 2") for x in c)
    assert len(ov.chunks("word " * 2000, max_chunks=3)) <= 3
    assert ov.chunks("short") == ["short"]


def llm(port):
    from nih_reporter.llm import OllamaClient
    return OllamaClient("fake-model", port=port, max_retries=0)


def test_overlap_screen(similar, ollama, tmp_path):
    from conftest import FakeOllama

    res = ov.screen(similar, AIMS, llm(ollama), check_top=3, cosine_flag=None, cache_dir=tmp_path / "cache")
    assert res["n_compared"] == 7 and len(res["hits"]) == 3
    verdicts = {h["core_project_num"]: h["verdict"] for h in res["hits"]}
    if "R01HG000001" in verdicts:
        assert verdicts["R01HG000001"] == "substantial"
    # all 7 checked: the planted verdicts come through
    res = ov.screen(similar, AIMS, llm(ollama), check_top=10, cache_dir=tmp_path / "cache")
    verdicts = {h["core_project_num"]: h["verdict"] for h in res["hits"]}
    assert verdicts["R01HG000001"] == "substantial" and verdicts["R01HL000002"] == "partial"
    assert res["status"] == "WARN" and res["counts"]["substantial"] == 1
    assert all(-1 <= h["cosine"] <= 1 for h in res["hits"])
    # cached: no new chat or embed calls
    n = len(FakeOllama.calls)
    again = ov.screen(similar, AIMS, llm(ollama), check_top=10, cache_dir=tmp_path / "cache")
    assert len(FakeOllama.calls) == n and again["counts"] == res["counts"]
    # stop rule
    stop = ov.screen(similar, AIMS, llm(ollama), check_top=10, stop_on="substantial", cache_dir=tmp_path / "cache")
    assert stop["status"] == "STOP"
    ov.write_report(stop, tmp_path / "out")
    md = (tmp_path / "out" / "overlap_report.md").read_text()
    assert "**Status: STOP**" in md and "## Substantial: R01HG000001" in md and "Focus Aim 1" in md
    with pytest.raises(ov.OverlapStop, match="R01HG000001"):
        ov.check_gate(tmp_path / "out" / "overlap.json")
    with pytest.raises(ValueError):
        ov.screen(similar, AIMS, llm(ollama), stop_on="bad")
    assert ov.check_gate(tmp_path / "missing.json") is None


def test_overlap_pass_when_nothing_overlaps(similar, ollama, tmp_path):
    for g in similar["grants"]:
        g["abstract"] = g["abstract"].replace("overlap:", "")
    res = ov.screen(similar, AIMS, llm(ollama), check_top=10)
    assert res["status"] == "PASS" and res["counts"]["none"] == 7


# ------------------------------------------------------------------ end to end

def _patch_clients(monkeypatch):
    monkeypatch.setattr("nih_reporter.matchmaker.MatchmakerClient.similar_projects",
                        lambda self, text, active_only=True: FakeMatchmaker().similar_projects(text, active_only))
    monkeypatch.setattr("nih_reporter.api.ReporterClient.search",
                        lambda self, criteria, include_fields=None: FakeAPI().search(criteria, include_fields))
    real = sec.fetch_csr_index
    monkeypatch.setattr(sec, "fetch_csr_index", lambda cache, days=30, url=None, session=None:
                        real(cache, days, session=FakeSession()))


def test_settings_defaults():
    s = studysection.settings({"matchmaker": {"aims_file": "a.pdf"}, "atlas": {"embed_model": "mxbai"},
                               "study_section": {"sections": {"n_sections": 5}}})
    assert s["aims"] == "a.pdf" and s["embed_model"] == "mxbai"
    assert s["sections"]["n_sections"] == 5 and s["sections"]["include_sep"] is False
    assert s["overlap"]["check_top"] == 10
    assert studysection.out_dir({"output_dir": "res"}) == Path("res/study_section")


def test_cli_studysection(tmp_path, ollama, monkeypatch):
    _patch_clients(monkeypatch)
    aims = tmp_path / "aims.txt"
    aims.write_text(AIMS)
    cfg = tmp_path / "config.yaml"
    cfg.write_text(json.dumps({"output_dir": str(tmp_path / "res"),
                               "summarize": {"ollama": {"model": "fake-model", "port": ollama}}}))
    r = CliRunner().invoke(main, ["studysection", str(aims), "-c", str(cfg), "--sections-only"])
    assert r.exit_code == 0, r.output
    assert "Overlap screen: WARN" in r.output and "GHD" in r.output and "<- selected" in r.output
    out = tmp_path / "res" / "study_section"
    for f in ("similar/similar_grants.json", "overlap/overlap_report.md", "sections/section_ranking.md",
              "sections/section_ranking.csv", "sections/csr_index.json"):
        assert (out / f).exists(), f
    assert "**WARN**" in (out / "sections" / "section_ranking.md").read_text()
    # stop on substantial overlap: report written, no ranking, non-zero exit
    r = CliRunner().invoke(main, ["ss", str(aims), "-c", str(cfg), "--out-dir", str(tmp_path / "stop"),
                                  "--stop-on", "substantial", "--sections-only"])
    assert r.exit_code != 0 and "R01HG000001" in r.output
    assert (tmp_path / "stop" / "overlap" / "overlap_report.md").exists()
    assert not (tmp_path / "stop" / "sections" / "section_ranking.md").exists()
    # no overlap screen, no Ollama needed; R01 only; pin
    r = CliRunner().invoke(main, ["ss", str(aims), "--config", str(tmp_path / "missing.yaml"), "--no-overlap",
                                  "--out-dir", str(tmp_path / "r01"), "--activity-code", "R01", "--pin", "ZHG1-HGR-P",
                                  "--sections-only"])
    assert r.exit_code == 0, r.output
    ranking = json.loads((tmp_path / "r01" / "sections" / "sections.json").read_text())
    assert ranking["window"]["activity_codes"] == ["R01"] and "ZHG1-HGR-P" not in ranking["selected"]
    assert ranking["missing_pins"] == ["ZHG1-HGR-P"] and not (tmp_path / "r01" / "overlap").exists()
    # an overlap screen without a model is a usage error
    r = CliRunner().invoke(main, ["ss", str(aims), "--config", str(tmp_path / "missing.yaml")])
    assert r.exit_code == 2 and "needs an Ollama model" in r.output


def test_doctor(monkeypatch):
    from nih_reporter import doctor

    class S(requests.Session):
        def request(self, method, url, **kw):
            if "eutils" in url:
                raise requests.ConnectionError("proxy refused")
            r = requests.Response()
            r.status_code, r.url = 200, url
            return r

    rows = doctor.check_hosts(session=S())
    assert {r["host"] for r in rows} >= {"api.reporter.nih.gov", "grants.nih.gov", "public.era.nih.gov"}
    assert [r["host"] for r in rows if not r["ok"]] == ["eutils.ncbi.nlm.nih.gov"]
    monkeypatch.setattr(doctor, "check_hosts", lambda timeout=20: rows)
    r = CliRunner().invoke(main, ["doctor"])
    assert r.exit_code == 1 and "FAIL" in r.output and "eutils" in r.output
