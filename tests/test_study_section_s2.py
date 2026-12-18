"""Study-section mode, phase S2: rosters, member resolution, member grants and papers.

Offline. The page structure copies the real CSR section page and eRA roster pages
(line breaks, bold headings, '(28)' term years, '*' for temporary members); every
name, institution and number is invented."""

import json
from datetime import date

import pytest
from click.testing import CliRunner

from nih_reporter import members as mem
from nih_reporter import pubmed
from nih_reporter import rosters as ros
from nih_reporter import studysection
from nih_reporter.cli import main

from test_study_section import AIMS, RECORDS, _patch_clients, fs, rec

TODAY = date(2026, 12, 18)
ROSTER_URL = "https://public.era.nih.gov/pubroster/roster.era?CID=900001"


def mtg_url(agenda):
    return f"https://public.era.nih.gov/pubroster/preRosIndex.era?AGENDA={agenda}&CID=900001"


# ------------------------------------------------------------------ fixtures (HTML)

def person(last, given, degrees, mark, lines, city, state, zip_):
    body = "".join(f"\n    {ln}<br/>\n" for ln in lines)
    addr = f"\n    {city},\n\n    {state},\n\n    {zip_}\n" if zip_ else f"\n    {city},\n\n    {state}\n"
    return f"""
<p>
{last},
{given}{degrees}

\t{mark}
\t<br/>
{body}
{addr}
</p>"""


QUILL = ("QUILL", "MARA", ", PHD", ["PROFESSOR", "CENTER FOR GENOMIC MEDICINE", "RIVERTON GENERAL HOSPITAL"],
         "BOSTON", "MA", "02114")
VANCE = ("VANCE", "OTTO\n\n\tJ", ", MD, PHD",
         ["ASSOCIATE PROFESSOR", "DEPARTMENTS OF PATHOLOGY, LABORATORY MEDICINE,",
          "HUMAN GENETICS, AND COMPUTATIONAL MEDICINE", "SCHOOL OF MEDICINE", "UNIVERSITY OF WESTLAND"],
         "LOS ANGELES", "CA", "90095")
LARK = ("LARK", "PIA", ", PHD", ["PROFESSOR", "DEPARTMENT OF MOLECULAR GENETICS", "UNIVERSITY OF EASTON"],
        "TORONTO, ONTARIO", "CANADA", None)
KESTREL = ("KESTREL", "DANA\n\n\tM", ", MD, PHD", ["ASSISTANT PROFESSOR", "DEPARTMENT OF NEUROLOGY",
                                                    "NORTHFIELD UNIVERSITY"], "CHICAGO", "IL", "60612")
FINCH = ("FINCH", "ABE", ", PHD", ["SENIOR SCIENTIST", "HARBOR BIOTECH INC"], "SAN DIEGO", "CA", "92121")
STAFF = ("STAFFORD", "ROE", ", PHD", ["SCIENTIFIC REVIEW OFFICER", "CENTER FOR SCIENTIFIC REVIEW",
                                      "NATIONAL INSTITUTES OF HEALTH"], "BETHESDA", "MD", "20892")


def standing_roster():
    def p(x, term):
        return person(*x[:3], f"({term})", *x[3:])
    return f"""<html><head><title>eRA: Roster Committee Members</title></head>
<main><center><h1>Genomic Variation Study Section</h1>
<p class="mb-2">(Terms end 6/30 of the designated year)</p>ROSTER</center><br/><br/>
<b> CHAIRPERSON</b><br/><br/>{p(QUILL, 28)}<br />
{p(VANCE, 29)}<br />{p(LARK, 27)}<br />
<!---- this is for SRA ---><br><b>SCIENTIFIC REVIEW OFFICER</b><br><br>{person(*STAFF[:3], "", *STAFF[3:])}
<hr/></main></html>"""


def meeting_roster(date_label, people):
    rows = "".join(person(*x[:3], "*" if temp else "", *x[3:]) for x, temp in people)
    return f"""<html><head><title>ICs Meeting Roster</title></head><main>
<center><h2>GENOMIC VARIATION STUDY SECTION</h2><b>GVX </b><br>
<b>{date_label} - {date_label}<br/>Meeting Roster</b></center><br/><br/>
<p><b>Notice of NIH Policy to All Applicants:</b> Meeting rosters are provided for information purposes only.</p>
<b>CHAIRPERSON<br> ----------------------</b><br>{person(*QUILL[:3], "", *QUILL[3:])}
<b>MEMBERS<br> --------------</b><br>{rows}
<b>SCIENTIFIC REVIEW OFFICER<br> -----------</b><br>{person(*STAFF[:3], "", *STAFF[3:])}
<b>EXTRAMURAL SUPPORT ASSISTANT<br> -----------</b><br><p>
HELPER,
JO

    <br/>
    EXTRAMURAL SUPPORT ASSISTANT<br/>
    BETHESDA,
    MD,
    20892
</p></main></html>"""


SECTION_PAGE = f"""<html><body><main>
<h1>Genomic Variation Study Section - GVX</h1>
<h2 class="card-title mt-0">Summary</h2>
<div class="card-text mb-3"><p>The GVX study section reviews applications on human genetic variation.</p></div>
<h2>Review Dates</h2><ul>
<li><a href="{mtg_url(3).replace('&', '&amp;')}">List of Reviewers on 02/23/2026</a></li>
<li><a href="{mtg_url(1).replace('&', '&amp;')}">List of Reviewers on 11/02/2026</a></li>
<li><a href="{mtg_url(2).replace('&', '&amp;')}">List of Reviewers on 06/23/2026</a></li>
</ul>
<a href="{ROSTER_URL}">View Membership Panel</a>
<h2>Topics</h2><ul><li>Genetic variation in disease.</li><li>Functional genomics of variants.</li></ul>
<hr><h2>Shared Interests and Overlaps</h2>
<p><span>There are shared interests with </span><a href="/StudySections/X/Y/ABC">ABC</a><span>.</span></p>
<h2>Contact</h2><p>Scientific Review Officer: someone@example.org, 301-000-0000</p>
</main></body></html>"""

PAGES = {
    ROSTER_URL: standing_roster(),
    mtg_url(1): meeting_roster("11/02/26", [(KESTREL, True), (VANCE, False), (FINCH, True)]),
    mtg_url(2): meeting_roster("06/23/26", [(KESTREL, True), (LARK, False)]),
    mtg_url(3): meeting_roster("02/23/26", [(VANCE, False)]),
}


class FakeFetcher:
    def __init__(self, pages):
        self.pages, self.fetched, self.calls = pages, {}, []

    def get(self, url):
        self.calls.append(url)
        if url not in self.pages:
            raise ros.RosterError(f"HTTP 404 for {url}")
        self.fetched[url] = "2026-12-18T00:00:00+00:00"
        return self.pages[url]


def section_pages(csr_url):
    return {csr_url: SECTION_PAGE, **PAGES}


# ------------------------------------------------------------------ section page + rosters

def test_parse_section_page():
    p = ros.parse_section_page(SECTION_PAGE, "u")
    assert p["title"].startswith("Genomic Variation")
    assert "human genetic variation" in p["summary"]
    assert p["topics"] == ["Genetic variation in disease.", "Functional genomics of variants."]
    assert p["shared_interests"] == ["There are shared interests with ABC ."]
    assert p["roster_url"] == ROSTER_URL and p["cid"] == "900001"
    assert [m["date"] for m in p["meetings"]] == ["2026-11-02", "2026-06-23", "2026-02-23"]  # newest first
    assert p["meetings"][0]["url"] == mtg_url(1)
    assert "example.org" not in json.dumps(p)  # contact details are not kept


def test_parse_name():
    n = ros.parse_name("VANCE, OTTO J, MD, PHD (29)")
    assert (n["last"], n["first"], n["middle"], n["degrees"], n["term_end"], n["temporary"]) == \
        ("VANCE", "OTTO", "J", ["MD", "PHD"], 2029, False)
    assert ros.parse_name("KESTREL, DANA M, MD, PHD *")["temporary"] is True
    assert ros.display_name({"first": "DANA", "middle": "M", "last": "SMITH-JONES"}) == "Dana M Smith-Jones"


def test_parse_standing_roster():
    r = ros.parse_roster(standing_roster())
    assert r["title"] == "Genomic Variation Study Section"
    by = {m["last"]: m for m in r["members"]}
    assert set(by) == {"QUILL", "VANCE", "LARK"}          # the SRO is staff: left out
    assert by["QUILL"]["role"] == "chair" and by["QUILL"]["term_end"] == 2028
    assert by["VANCE"]["role"] == "member" and by["VANCE"]["middle"] == "J"
    # wrapped department lines are joined; address split into city/state/zip
    assert by["VANCE"]["departments"] == ["DEPARTMENTS OF PATHOLOGY, LABORATORY MEDICINE, HUMAN GENETICS, AND "
                                          "COMPUTATIONAL MEDICINE", "SCHOOL OF MEDICINE"]
    assert by["VANCE"]["institution"] == "UNIVERSITY OF WESTLAND" and by["VANCE"]["title"] == "ASSOCIATE PROFESSOR"
    assert (by["VANCE"]["city"], by["VANCE"]["state"], by["VANCE"]["postal_code"]) == ("LOS ANGELES", "CA", "90095")
    assert by["LARK"]["country"] == "CANADA" and by["LARK"]["institution"] == "UNIVERSITY OF EASTON"


def test_parse_meeting_roster():
    r = ros.parse_roster(PAGES[mtg_url(1)])
    assert r["meeting"].startswith("11/02/26 - 11/02/26")
    roles = {m["last"]: m["role"] for m in r["members"]}
    assert roles == {"QUILL": "chair", "KESTREL": "temporary", "VANCE": "member", "FINCH": "temporary"}
    assert "STAFFORD" not in roles and "HELPER" not in roles


def test_merge_rosters():
    standing = ros.parse_roster(standing_roster())
    mts = [{"date": d, "members": ros.parse_roster(PAGES[mtg_url(a)])["members"]}
           for a, d in [(1, "2026-11-02"), (2, "2026-06-23")]]
    rows = ros.merge_rosters("GVX", standing, mts)
    by = {r["last"]: r for r in rows}
    assert [r["last"] for r in rows][:1] == ["QUILL"] and by["QUILL"]["role"] == "chair"
    assert by["VANCE"]["role"] == "standing" and by["VANCE"]["term_end"] == 2029 and by["VANCE"]["n_meetings"] == 1
    assert by["KESTREL"]["role"] == "temporary" and by["KESTREL"]["meetings"] == ["2026-11-02", "2026-06-23"]
    assert by["FINCH"]["role"] == "temporary" and by["FINCH"]["key"] == "rv_finch_abe"
    assert by["LARK"]["standing"] and by["LARK"]["n_meetings"] == 1
    assert len(rows) == 5


def test_fetch_rosters(tmp_path):
    csr = "https://grants.nih.gov/StudySections/DX/YY/GVX"
    ranking = {"selected": ["GVX", "OLD1"], "sections": [
        {"key": "GVX", "name": "Genomic Variation Study Section", "kind": "csr_standing", "csr_url": csr},
        {"key": "OLD1", "name": "Retired Study Section", "kind": "standing_other", "csr_url": None}]}
    f = FakeFetcher(section_pages(csr))
    res = ros.fetch_rosters(ranking, tmp_path, meetings=2, fetcher=f)
    assert mtg_url(3) not in f.calls                       # only the 2 newest meetings
    assert res["skipped"][0]["key"] == "OLD1" and "no CSR page" in res["skipped"][0]["reason"]
    assert res["sections"][0]["n_members"] == 5 and res["sections"][0]["meetings"] == ["2026-11-02", "2026-06-23"]
    assert {m["key"] for m in res["members"]} == {"rv_quill_mara", "rv_vance_otto", "rv_lark_pia",
                                                  "rv_kestrel_dana", "rv_finch_abe"}
    k = next(m for m in res["members"] if m["key"] == "rv_kestrel_dana")
    assert k["sections"] == [{"section": "GVX", "role": "temporary", "standing": False, "term_end": None,
                              "meetings": ["2026-11-02", "2026-06-23"], "n_meetings": 2}]
    sec = json.loads((tmp_path / "GVX.json").read_text())
    assert sec["scope"]["topics"] and set(sec["fetched_at"]) == {csr, ROSTER_URL, mtg_url(1), mtg_url(2)}
    md = (tmp_path / "rosters.md").read_text()
    assert "must not contact" in md and "Skipped OLD1" in md and "| Dana M Kestrel | temporary | 2 |" in md
    assert "example.org" not in (tmp_path / "GVX.json").read_text()


def test_page_fetcher_cache(tmp_path):
    class Resp:
        status_code, text = 200, "<html>ok</html>"

    class Sess:
        calls = 0

        def get(self, url, **kw):
            Sess.calls += 1
            return Resp()

    f = ros.PageFetcher(tmp_path, cache_days=30, min_interval=0, session=Sess())
    assert f.get("https://x/a") == "<html>ok</html>" and f.get("https://x/a") == "<html>ok</html>"
    assert Sess.calls == 1 and "https://x/a" in f.fetched
    f2 = ros.PageFetcher(tmp_path, cache_days=0, min_interval=0, session=Sess())
    f2.get("https://x/a")
    assert Sess.calls == 2


# ------------------------------------------------------------------ resolution

def test_org_matching():
    assert mem.org_similarity("MASSACHUSETTS GENERAL HOSPITAL", "MASSACHUSETTS GENERAL HOSP") >= 0.9
    assert mem.org_similarity("UNIVERSITY OF WESTLAND", "UNIV OF WESTLAND SCH OF MED") >= 0.6
    assert mem.org_similarity("UNIVERSITY OF WESTLAND", "NORTHFIELD UNIVERSITY") < 0.6
    assert mem.org_similarity(None, "X") == 0.0
    assert mem.first_compatible("Otto", "OTTO") and mem.first_compatible("O", "Otto")
    assert mem.first_compatible("Rob", "Robert") and not mem.first_compatible("Al", "Alan")
    assert not mem.first_compatible("Ann", "Mara")


def cand(pid, orgs, middle="", fy=2026):
    from collections import Counter
    return {"profile_id": pid, "full_name": f"P{pid}", "middle_name": middle, "orgs": Counter(orgs),
            "latest_fy": fy, "n_records": sum(1 for _ in orgs), "latest_org": orgs[-1]}


VANCE_M = {"key": "rv_vance_otto", "last": "VANCE", "first": "OTTO", "middle": "J", "name": "Otto J Vance",
           "institution": "UNIVERSITY OF WESTLAND", "sections": [{"section": "GVX", "role": "standing"}]}


def test_resolve():
    one = mem.resolve(VANCE_M, {1: cand(1, ["UNIVERSITY OF WESTLAND"], "J")})
    assert (one["status"], one["profile_id"], one["confidence"]) == ("matched", 1, "high")
    assert "UNIVERSITY OF WESTLAND" in one["reason"]
    moved = mem.resolve(VANCE_M, {1: cand(1, ["OTHER STATE UNIVERSITY"])})
    assert (moved["status"], moved["confidence"]) == ("matched", "medium")
    two = mem.resolve(VANCE_M, {1: cand(1, ["NORTHFIELD UNIVERSITY"]),
                                2: cand(2, ["UNIVERSITY OF WESTLAND", "UNIV OF WESTLAND"], "J", fy=2024)})
    assert (two["status"], two["profile_id"], two["confidence"]) == ("matched", 2, "high")
    amb = mem.resolve(VANCE_M, {1: cand(1, ["NORTHFIELD UNIVERSITY"]), 2: cand(2, ["HARBOR COLLEGE"])})
    assert amb["status"] == "ambiguous" and amb["profile_id"] is None and "VANCE, OTTO" in amb["reason"]
    assert len(amb["candidates"]) == 2
    assert mem.resolve(VANCE_M, {})["status"] == "not_found"
    ov = mem.resolve(VANCE_M, {1: cand(1, ["NORTHFIELD UNIVERSITY"])}, {"vance, otto": 77})
    assert (ov["status"], ov["profile_id"]) == ("override", 77)
    ex = mem.resolve(VANCE_M, {1: cand(1, ["UNIVERSITY OF WESTLAND"])}, {"VANCE, OTTO": None})
    assert ex["status"] == "excluded" and ex["profile_id"] is None


def pi(pid, last, first, middle=""):
    return {"profile_id": pid, "last_name": last, "first_name": first, "middle_name": middle,
            "full_name": f"{first} {last}"}


def member_rec(core, fy, appl, pis, org="UNIVERSITY OF WESTLAND"):
    r = rec(core, fy, "5", fs("GVX", "Genomic Variation Study Section[GVX]"), appl, active=True)
    return {**r, "principal_investigators": pis, "organization": {"org_name": org}}


VANCE_GRANTS = [member_rec("R01HG900001", 2025, 901, [pi(1, "VANCE", "OTTO", "J")]),
                member_rec("R01HG900001", 2026, 902, [pi(1, "VANCE", "OTTO", "J")])]
NAMESAKE = [member_rec("R21NS900002", 2024, 903, [pi(2, "VANCE", "OTTO"), pi(3, "WREN", "AMY")],
                       org="NORTHFIELD UNIVERSITY")]


class FakeMemberAPI:
    """RePORTER search by pi_names / pi_profile_ids / project_nums (+ publications)."""

    min_interval, timeout = 0, 5

    def __init__(self, linked=None):
        self.calls = []
        self.session = self
        self.linked = linked or []

    def search(self, criteria, include_fields=None):
        self.calls.append(criteria)
        allrecs = VANCE_GRANTS + NAMESAKE + [r for v in RECORDS.values() for r in v]
        if "pi_names" in criteria:
            ln = criteria["pi_names"][0]["last_name"]
            out = [r for r in VANCE_GRANTS + NAMESAKE
                   if any(p["last_name"] == ln for p in r["principal_investigators"])]
        elif "pi_profile_ids" in criteria:
            ids = set(criteria["pi_profile_ids"])
            out = [r for r in VANCE_GRANTS + NAMESAKE
                   if any(p["profile_id"] in ids for p in r["principal_investigators"])]
        else:
            out = [r for r in allrecs if r["core_project_num"] in criteria.get("project_nums", [])]
        return {"results": out, "meta": {"total": len(out)}}

    def post(self, url, json=None, timeout=None):  # /v2/publications/search
        class R:
            status_code = 200

            def __init__(s, page):
                s.page = page

            def json(s):
                return {"results": s.page, "meta": {"total": len(self.linked)}}
        off = json["offset"]
        return R([{"coreproject": "R01HG900001", "pmid": p, "applid": 902} for p in self.linked[off:off + 500]])


def test_find_candidates():
    api = FakeMemberAPI()
    c = mem.find_candidates(VANCE_M, api, 2018, 2027)
    assert set(c) == {1, 2}                        # WREN is a co-PI with another name: not a candidate
    assert c[1]["latest_org"] == "UNIVERSITY OF WESTLAND" and c[1]["n_records"] == 2
    assert api.calls[0]["pi_names"] == [{"last_name": "VANCE", "first_name": "OTTO"}]
    assert api.calls[0]["fiscal_years"][0] == 2018
    res = mem.resolve(VANCE_M, c)
    assert (res["status"], res["profile_id"], res["confidence"]) == ("matched", 1, "high")


# ------------------------------------------------------------------ PubMed

def article(pmid, year, authors, title="A paper"):
    au = "".join(f"<Author><LastName>{ln}</LastName><ForeName>{fn}</ForeName><Initials>{ini}</Initials>"
                 + "".join(f"<AffiliationInfo><Affiliation>{a}</Affiliation></AffiliationInfo>" for a in affs)
                 + "</Author>" for ln, fn, ini, affs in authors)
    return f"""<PubmedArticle><MedlineCitation><PMID>{pmid}</PMID><Article>
<Journal><Title>Journal of Things</Title><ISOAbbreviation>J Things</ISOAbbreviation>
<JournalIssue><PubDate><Year>{year}</Year><Month>Mar</Month><Day>5</Day></PubDate></JournalIssue></Journal>
<ArticleTitle>{title} <i>in vivo</i></ArticleTitle>
<Abstract><AbstractText Label="BACKGROUND">Background.</AbstractText><AbstractText>Results.</AbstractText></Abstract>
<AuthorList>{au}</AuthorList>
<PublicationTypeList><PublicationType>Journal Article</PublicationType></PublicationTypeList>
</Article></MedlineCitation><PubmedData><ArticleIdList><ArticleId IdType="pubmed">{pmid}</ArticleId>
<ArticleId IdType="doi">10.1000/{pmid}</ArticleId></ArticleIdList></PubmedData></PubmedArticle>"""


WESTLAND = "Department of Pathology, University of Westland School of Medicine, Los Angeles, CA, USA."
ARTICLES = {
    "501": article("501", 2025, [("Vance", "Otto J", "OJ", [WESTLAND]), ("Wren", "Amy", "A", [])]),
    "502": article("502", 2024, [("Wren", "Amy", "A", []), ("Vance", "Otto", "O", ["Harbor College, Maine."])]),
    "503": article("503", 2023, [("Wren", "Amy", "A", ["University of Westland"])]),          # not an author
    "504": article("504", 2022, [("Kite", "Lee", "L", []), ("Vance", "O", "O", ["Elsewhere Inst."]),
                                 ("Wren", "Amy", "A", [])]),                               # grant-linked
    "505": article("505", 2019, [("Vance", "Otto", "O", [WESTLAND])]),                     # too old
    "506": article("506", 2026, [("Vance", "Otto", "OJ", [])]),                            # no affiliation
}


def articles_xml(ids):
    return "<PubmedArticleSet>" + "".join(ARTICLES[i] for i in ids if i in ARTICLES) + "</PubmedArticleSet>"


class FakeEUtils:
    def __init__(self, count=6, fail=False):
        self.count, self.fail, self.terms, self.fetched = count, fail, [], []

    def esearch(self, term, retmax=300):
        if self.fail:
            raise pubmed.PubMedError("HTTP 503")
        self.terms.append(term)
        return self.count, ["506", "505", "503", "502", "501"]

    def efetch(self, pmids, batch=100):
        self.fetched.append(list(pmids))
        return pubmed.parse_articles(articles_xml(pmids))


def test_parse_articles():
    a = pubmed.parse_articles(articles_xml(["501"]))[0]
    assert (a["pmid"], a["year"], a["date"], a["doi"], a["journal"]) == ("501", 2025, "2025-03-05", "10.1000/501",
                                                                         "J Things")
    assert a["title"] == "A paper in vivo" and a["abstract"] == "BACKGROUND: Background. Results."
    assert a["authors"][0]["affiliations"] == [WESTLAND] and a["publication_types"] == ["Journal Article"]
    assert pubmed.author_index(a, "VANCE", "OTTO") == 0 and pubmed.author_index(a, "VANCE", "ZED") is None
    assert pubmed.affiliation_matches([WESTLAND], ["UNIVERSITY OF WESTLAND"])
    assert not pubmed.affiliation_matches(["Harbor College, Maine."], ["UNIVERSITY OF WESTLAND"])


def test_member_papers():
    eu = FakeEUtils()
    api = FakeMemberAPI(linked=["504"])
    res = pubmed.member_papers(VANCE_M, ["R01HG900001"], ["UNIVERSITY OF WESTLAND"], eu, years=5, api_client=api,
                               today=TODAY)
    assert eu.terms[0] == '(Vance, Otto[FAU] OR "Vance OJ"[au]) AND 2022:3000[dp]'
    src = {p["pmid"]: p["source"] for p in res["papers"]}
    assert src == {"501": "name_affiliation", "504": "grant_linked", "506": "name_only"}
    c = res["counts"]
    assert (c["not_author"], c["other_affiliation"], c["too_old"], c["kept"]) == (1, 1, 1, 3)
    assert [p["pmid"] for p in res["papers"]] == ["506", "501", "504"]          # newest first
    p501 = next(p for p in res["papers"] if p["pmid"] == "501")
    assert p501["role"] == "first" and p501["author_position"] == 1 and p501["member_affiliation"] == WESTLAND
    assert next(p for p in res["papers"] if p["pmid"] == "504")["role"] == "middle"
    # a common name: no name-only papers, and the search is narrowed by institution words
    eu = FakeEUtils(count=900)
    res = pubmed.member_papers(VANCE_M, [], ["UNIVERSITY OF WESTLAND"], eu, api_client=api, today=TODAY)
    assert "WESTLAND[ad]" in eu.terms[1] and "506" not in {p["pmid"] for p in res["papers"]}
    # PubMed down: no papers, no crash
    res = pubmed.member_papers(VANCE_M, [], [], FakeEUtils(fail=True), api_client=api, today=TODAY)
    assert res["papers"] == [] and "503" in res["query"]["error"]


def test_grant_pmids():
    api = FakeMemberAPI(linked=[str(i) for i in range(1, 1201)])
    ids = pubmed.grant_pmids(["R01HG900001"], api)
    assert len(ids) == 1200 and ids[0] == "1200"
    assert pubmed.grant_pmids([], api) == []


def test_eutils_from_config(monkeypatch):
    monkeypatch.setenv("MY_NCBI", "k123")
    e = pubmed.EUtils.from_config({"api_key_env": "MY_NCBI", "email": None})
    assert e.api_key == "k123" and e.min_interval < 0.2 and "email" not in e._params({})
    monkeypatch.delenv("NCBI_API_KEY", raising=False)
    assert pubmed.EUtils.from_config(None).api_key is None


# ------------------------------------------------------------------ one member, end to end

@pytest.fixture
def api_patch(monkeypatch):
    fake = FakeMemberAPI(linked=["504"])
    monkeypatch.setattr("nih_reporter.api.ReporterClient.search",
                        lambda self, criteria, include_fields=None: fake.search(criteria, include_fields))
    return fake


def test_process_member_and_cache(tmp_path, api_patch, monkeypatch):
    ss = studysection.settings({"study_section": {"enabled": True}})
    eu = FakeEUtils()
    r = mem.process_member(VANCE_M, ss, tmp_path, api_client=api_patch, eutils=eu, today=TODAY)
    assert (r["resolution"]["status"], r["profile_id"]) == ("matched", 1)
    assert r["grants"]["n"] == 1 and r["grants"]["core_project_nums"] == ["R01HG900001"]
    assert r["papers"]["n"] == 3 and r["papers"]["grant_linked"] == 1
    g = json.loads((tmp_path / "grants" / "rv_vance_otto.json").read_text())
    assert g["grants"][0]["core_project_num"] == "R01HG900001"
    spec = json.loads((tmp_path / "members" / "rv_vance_otto" / "query.json").read_text())
    assert spec["criteria"]["pi_profile_ids"] == [1] and spec["query_type"] == "reviewer"
    assert len(json.loads((tmp_path / "members" / "rv_vance_otto" / "pubs.json").read_text())["papers"]) == 3
    # cached: no new searches
    n = len(api_patch.calls)
    again = mem.process_member({**VANCE_M, "sections": [{"section": "NEW", "role": "temporary"}]}, ss, tmp_path,
                               api_client=api_patch, eutils=FakeEUtils(fail=True), today=TODAY)
    assert len(api_patch.calls) == n and again["papers"]["n"] == 3 and again["sections"][0]["section"] == "NEW"
    # an override changes the inputs -> recomputed; excluded people get no papers
    ss["members"]["overrides"] = {"VANCE, OTTO": None}
    ex = mem.process_member(VANCE_M, ss, tmp_path, api_client=api_patch, eutils=FakeEUtils(fail=True), today=TODAY)
    assert ex["resolution"]["status"] == "excluded" and ex["grants"]["n"] == 0 and ex["papers"]["n"] == 0


def test_member_without_nih_grants(tmp_path, api_patch):
    ss = studysection.settings({})
    finch = {"key": "rv_finch_abe", "last": "FINCH", "first": "ABE", "middle": "", "name": "Abe Finch",
             "institution": "HARBOR BIOTECH INC", "sections": [{"section": "GVX", "role": "temporary"}]}
    r = mem.process_member(finch, ss, tmp_path, api_client=api_patch, eutils=FakeEUtils(count=3), today=TODAY)
    assert r["resolution"]["status"] == "not_found" and r["profile_id"] is None and r["grants"]["n"] == 0
    assert (tmp_path / "grants" / "rv_finch_abe.json").exists()
    rep = mem.write_members_report([r, mem.process_member(VANCE_M, ss, tmp_path, api_client=api_patch,
                                                          eutils=FakeEUtils(), today=TODAY)], tmp_path / "m")
    assert rep == {"n": 2, "status": {"not_found": 1, "matched": 1}}
    md = (tmp_path / "m" / "members.md").read_text()
    assert "| Otto J Vance | GVX (standing) | matched (high) · profile 1 | 1 | 3 |" in md
    assert "rv_finch_abe" in (tmp_path / "m" / "unresolved.csv").read_text()


# ------------------------------------------------------------------ CLI

def test_cli_studysection_s2(tmp_path, monkeypatch):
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
    aims = tmp_path / "aims.txt"
    aims.write_text(AIMS)
    cfg = tmp_path / "config.yaml"
    cfg.write_text(json.dumps({"output_dir": str(tmp_path / "res")}))
    r = CliRunner().invoke(main, ["ss", str(aims), "-c", str(cfg), "--no-overlap", "--meetings", "1", "--members-only"])
    assert r.exit_code == 0, r.output
    assert "Rosters: GHD (5), GCAT (5); 5 people:" in r.output and "members.md" in r.output
    out = tmp_path / "res" / "study_section"
    for f in ("rosters/GHD.json", "rosters/GCAT.json", "rosters/members.json", "rosters/rosters.md",
              "members/members.md", "members/members.tsv", "members/unresolved.csv",
              "members/rv_vance_otto/member.json", "grants/rv_vance_otto.json"):
        assert (out / f).exists(), f
    people = json.loads((out / "rosters" / "members.json").read_text())["members"]
    vance = next(p for p in people if p["key"] == "rv_vance_otto")
    assert [s["section"] for s in vance["sections"]] == ["GHD", "GCAT"]
    assert mtg_url(2) not in fetcher.calls                  # --meetings 1
    rec_ = json.loads((out / "members" / "rv_vance_otto" / "member.json").read_text())
    assert rec_["profile_id"] == 1 and rec_["papers"]["n"] == 2   # 501 + 506 (rare name, no affiliation)
    # --sections-only: no roster pages read
    fetcher.calls.clear()
    r = CliRunner().invoke(main, ["ss", str(aims), "-c", str(cfg), "--no-overlap", "--sections-only",
                                  "--out-dir", str(tmp_path / "so")])
    assert r.exit_code == 0, r.output
    assert not fetcher.calls and not (tmp_path / "so" / "rosters").exists() and "Rosters:" not in r.output


# ------------------------------------------------------------------ surname variants

def test_surname_variants_and_display():
    assert mem.compound_parts("DAVIS ARMSTRONG") == ["DAVIS-ARMSTRONG", "DAVIS", "ARMSTRONG"]
    assert mem.compound_parts("SMITH-JONES") == ["SMITH JONES", "SMITH", "JONES"]
    assert mem.compound_parts("VANCE") == [] and mem.compound_parts("LO SARDO") == ["LO-SARDO", "SARDO"]
    assert mem.surname_variants({"last": "FONSECA", "middle": "CARVALHO"}) == ["CARVALHO"]
    assert mem.surname_variants({"last": "PARKER", "middle": "CJ"}) == []
    assert ros.display_name({"first": "STEPHEN", "middle": "CJ", "last": "PARKER"}) == "Stephen CJ Parker"
    assert ros.display_name({"first": "CLAUDIA", "middle": "CARVALHO", "last": "FONSECA"}) == \
        "Claudia Carvalho Fonseca"


ROWAN = {"key": "rv_rowan_ines", "last": "ROWAN", "first": "INES", "middle": "TEIXEIRA", "name": "Ines Teixeira Rowan",
         "institution": "UNIVERSITY OF WESTLAND", "sections": []}
VARIANT_ARTICLES = {
    "601": article("601", 2025, [("Teixeira", "Ines M", "IM", [WESTLAND])]),                 # publishes as Teixeira
    "602": article("602", 2024, [("Teixeira", "Ines", "I", ["Harbor College, Maine."])]),    # a namesake
    "603": article("603", 2024, [("Teixeira", "Ines", "I", [])]),                            # no affiliation
}


class VariantEUtils(FakeEUtils):
    def esearch(self, term, retmax=300):
        self.terms.append(term)
        return (0, []) if "Rowan" in term else (3, ["601", "602", "603"])

    def efetch(self, pmids, batch=100):
        return pubmed.parse_articles("<PubmedArticleSet>" + "".join(VARIANT_ARTICLES[i] for i in pmids)
                                     + "</PubmedArticleSet>")


def test_member_papers_surname_variant():
    eu = VariantEUtils()
    res = pubmed.member_papers(ROWAN, [], [], eu, api_client=FakeMemberAPI(), today=TODAY)
    assert eu.terms[1] == "(Teixeira, Ines[FAU]) AND 2022:3000[dp]"
    assert [p["pmid"] for p in res["papers"]] == ["601"]          # affiliation needed for variant papers
    assert res["papers"][0]["as_author"] == "Teixeira IM" and res["query"]["surnames"] == ["ROWAN", "TEIXEIRA"]
    # enough papers under the roster surname: no variant search
    eu = FakeEUtils()
    pubmed.member_papers({**VANCE_M, "middle": "JOHANNES"}, [], ["UNIVERSITY OF WESTLAND"], eu,
                         api_client=FakeMemberAPI(), today=TODAY, min_before_variants=1)
    assert len(eu.terms) == 1


def test_compound_surname_resolution(tmp_path, monkeypatch):
    class API(FakeMemberAPI):
        def search(self, criteria, include_fields=None):
            self.calls.append(criteria)
            if criteria.get("pi_names", [{}])[0].get("last_name") == "DAVIS":
                return {"results": [member_rec("R01HG900009", 2024, 909, [pi(9, "DAVIS", "NICOLE", "MARIE")],
                                               org="NORTHFIELD UNIVERSITY")]}
            return {"results": []}
    api = API()
    monkeypatch.setattr("nih_reporter.api.ReporterClient.search",
                        lambda self, criteria, include_fields=None: api.search(criteria, include_fields))
    m = {"key": "rv_davis_armstrong_nicole", "last": "DAVIS ARMSTRONG", "first": "NICOLE", "middle": "MARIE",
         "name": "Nicole Marie Davis Armstrong", "institution": "NORTHFIELD UNIVERSITY", "sections": []}
    r = mem.process_member(m, studysection.settings({}), tmp_path, api_client=api, eutils=FakeEUtils(count=0),
                           today=TODAY)
    tried = [c["pi_names"][0]["last_name"] for c in api.calls if "pi_names" in c]
    assert tried == ["DAVIS ARMSTRONG", "DAVIS-ARMSTRONG", "DAVIS"]
    assert (r["resolution"]["status"], r["resolution"]["confidence"], r["profile_id"]) == ("matched", "medium", 9)
    assert "found under the surname DAVIS" in r["resolution"]["reason"]
