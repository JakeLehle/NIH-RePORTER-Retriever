"""A study-section member's recent papers: RePORTER grant links + PubMed.

Candidates come from two places:

* **grant-linked**: PMIDs RePORTER links to the member's own grants
  (``/v2/publications/search`` by core project number). Big grants also link papers by
  other people, so a paper is kept only if the member is one of its authors.
* **PubMed author search**: ``Last, First[FAU]`` (or ``"Last FM"[au]`` with a middle
  initial) in the last ``years`` years. For a
  common name (more than ``narrow_above`` hits), the search is narrowed with the
  institution's words as ``[ad]`` terms.

A PubMed paper is kept when the member is an author *and* that author's own affiliation
matches the roster institution or one of the member's grant organisations. With no
affiliation recorded on the author, it is kept only for rare names (``rare_name_max`` hits
or fewer), flagged ``name only``. Papers are sorted newest first and capped at ``max_pubs``.

When the roster surname finds fewer than 5 papers, surname variants are searched too: the
parts of a compound surname ("DAVIS ARMSTRONG" publishes as Armstrong) and a full middle
name used as a surname ("FONSECA, CLAUDIA CARVALHO" publishes as Carvalho). Papers found
that way need an affiliation match.

Abstracts come from E-utilities ``efetch``. NCBI asks for at most 3 requests per second
(10 with an API key from https://www.ncbi.nlm.nih.gov/account/settings/; give the *name*
of the environment variable holding it in ``ncbi.api_key_env``), a ``tool`` name, and
optionally a contact ``email`` (``ncbi.email``; nothing is sent when it is null).
"""

from __future__ import annotations

import logging
import os
import re
import threading
import time
import xml.etree.ElementTree as ET
from datetime import date
from typing import Any

import requests

from . import __version__
from .members import GENERIC, norm_last, org_similarity, org_tokens, surname_variants

log = logging.getLogger(__name__)

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
PUBS_URL = "https://api.reporter.nih.gov/v2/publications/search"
MONTHS = {m: i for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct",
                                      "nov", "dec"], 1)}

_lock = threading.Lock()
_last = 0.0


class PubMedError(RuntimeError):
    pass


class EUtils:
    def __init__(self, email: str | None = None, api_key: str | None = None, tool: str = "nih-reporter-retriever",
                 timeout: float = 60, max_retries: int = 3, session: requests.Session | None = None):
        self.email, self.api_key, self.tool = email, api_key, tool
        self.min_interval = 0.11 if api_key else 0.34
        self.timeout, self.max_retries = timeout, max_retries
        self.session = session or requests.Session()
        self.session.headers.update({"User-Agent": f"nih-reporter-retriever/{__version__}"})

    @classmethod
    def from_config(cls, ncbi: dict[str, Any] | None) -> "EUtils":
        ncbi = ncbi or {}
        key = os.environ.get(ncbi.get("api_key_env") or "NCBI_API_KEY") or None
        return cls(email=ncbi.get("email") or None, api_key=key)

    def _params(self, extra: dict[str, Any]) -> dict[str, Any]:
        p = {"tool": self.tool, **extra}
        if self.email:
            p["email"] = self.email
        if self.api_key:
            p["api_key"] = self.api_key
        return p

    def _call(self, endpoint: str, params: dict[str, Any], post: bool = False) -> requests.Response:
        global _last
        last: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            with _lock:
                wait = _last + self.min_interval - time.monotonic()
                if wait > 0:
                    time.sleep(wait)
                _last = time.monotonic()
            try:
                url = EUTILS + endpoint
                resp = (self.session.post(url, data=self._params(params), timeout=self.timeout) if post
                        else self.session.get(url, params=self._params(params), timeout=self.timeout))
                if resp.status_code == 200:
                    return resp
                last = PubMedError(f"E-utilities HTTP {resp.status_code}: {resp.text[:200]}")
                if resp.status_code < 500 and resp.status_code != 429:
                    raise last
            except requests.RequestException as err:
                last = err
            time.sleep(min(30, 2 ** attempt))
        raise PubMedError(f"E-utilities request failed: {last}")

    def esearch(self, term: str, retmax: int = 300) -> tuple[int, list[str]]:
        data = self._call("esearch.fcgi", {"db": "pubmed", "term": term, "retmode": "json",
                                           "retmax": retmax, "sort": "pub_date"}).json()
        r = data.get("esearchresult") or {}
        if "ERROR" in r:
            raise PubMedError(f"PubMed search error: {r['ERROR']}")
        return int(r.get("count") or 0), list(r.get("idlist") or [])

    def efetch(self, pmids: list[str], batch: int = 100) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for i in range(0, len(pmids), batch):
            resp = self._call("efetch.fcgi", {"db": "pubmed", "id": ",".join(pmids[i:i + batch]),
                                              "retmode": "xml"}, post=True)
            out.extend(parse_articles(resp.text))
        return out


# ------------------------------------------------------------------ parsing

def _text(el: ET.Element | None) -> str:
    return " ".join("".join(el.itertext()).split()) if el is not None else ""


def _pub_date(art: ET.Element, cit: ET.Element) -> tuple[int | None, str | None]:
    for path in ("Journal/JournalIssue/PubDate", "ArticleDate"):
        d = art.find(path)
        if d is None:
            continue
        y = d.findtext("Year") or (re.search(r"\d{4}", d.findtext("MedlineDate") or "") or [None])[0]
        if not y:
            continue
        m = d.findtext("Month") or "1"
        m = MONTHS.get(m[:3].lower(), int(m) if m.isdigit() else 1)
        day = d.findtext("Day") or "1"
        return int(y), f"{int(y):04d}-{m:02d}-{int(day) if day.isdigit() else 1:02d}"
    y = cit.findtext("DateCompleted/Year")
    return (int(y), f"{y}-01-01") if y else (None, None)


def parse_articles(xml: str) -> list[dict[str, Any]]:
    root = ET.fromstring(xml)
    out = []
    for pa in root.findall("PubmedArticle"):
        cit = pa.find("MedlineCitation")
        art = cit.find("Article") if cit is not None else None
        if art is None:
            continue
        year, d = _pub_date(art, cit)
        authors = [{"last": au.findtext("LastName") or au.findtext("CollectiveName") or "",
                    "fore": au.findtext("ForeName") or "", "initials": au.findtext("Initials") or "",
                    "affiliations": [_text(a) for a in au.findall("AffiliationInfo/Affiliation")]}
                   for au in art.findall("AuthorList/Author")]
        ids = {i.get("IdType"): i.text for i in pa.findall("PubmedData/ArticleIdList/ArticleId")}
        abstract = " ".join(
            (f"{t.get('Label')}: " if t.get("Label") else "") + _text(t) for t in art.findall("Abstract/AbstractText"))
        out.append({"pmid": cit.findtext("PMID"), "title": _text(art.find("ArticleTitle")),
                    "journal": art.findtext("Journal/ISOAbbreviation") or art.findtext("Journal/Title"),
                    "year": year, "date": d, "doi": ids.get("doi"), "abstract": abstract,
                    "publication_types": [_text(t) for t in art.findall("PublicationTypeList/PublicationType")],
                    "authors": authors})
    return out


# ------------------------------------------------------------------ matching

def author_index(article: dict[str, Any], last: str | list[str], first: str) -> int | None:
    """Position of the member among the article's authors (None if not an author).
    ``last`` may be a list of surname variants."""
    lns, fi = {norm_last(x) for x in ([last] if isinstance(last, str) else last)}, norm_last(first)[:1]
    for i, a in enumerate(article["authors"]):
        if norm_last(a["last"]) in lns and fi and (norm_last(a["fore"])[:1] == fi
                                                   or norm_last(a["initials"])[:1] == fi):
            return i
    return None


def affiliation_matches(affiliations: list[str], places: list[str]) -> bool:
    """Does one of an author's affiliation strings name one of the places?"""
    for aff in affiliations:
        at = set(org_tokens(aff))
        for p in places:
            pt = set(org_tokens(p))
            if pt and len(pt & at) / len(pt) >= 0.75 or org_similarity(aff, p) >= 0.9:
                return True
    return False


def grant_pmids(cores: list[str], api_client=None, cap: int = 2000) -> list[str]:
    """PMIDs RePORTER links to these grants (newest PMIDs first)."""
    if not cores:
        return []
    from .api import ReporterClient

    api_client = api_client or ReporterClient()
    pmids: set[int] = set()
    offset = 0
    while True:
        from .api import _throttle
        _throttle(api_client.min_interval)
        resp = api_client.session.post(PUBS_URL, json={"criteria": {"core_project_nums": cores},
                                                       "limit": 500, "offset": offset}, timeout=api_client.timeout)
        if resp.status_code != 200:
            log.warning("RePORTER publications search failed (HTTP %s)", resp.status_code)
            break
        data = resp.json()
        page = data.get("results") or []
        pmids.update(int(r["pmid"]) for r in page if r.get("pmid"))
        offset += len(page)
        if not page or offset >= int((data.get("meta") or {}).get("total") or 0) or offset >= cap:
            break
    return [str(p) for p in sorted(pmids, reverse=True)]


def _affiliation_clause(institution: str | None) -> str | None:
    words = [w for w in org_tokens(institution) if len(w) > 2 and w not in GENERIC]
    return " AND ".join(f"{w}[ad]" for w in words[:3]) or None


def _search(eutils: EUtils, name_term: str, institution: str | None, narrow_above: int) -> tuple[int, list[str], str]:
    """esearch, narrowed with the institution's words when the name is common."""
    n, ids = eutils.esearch(name_term, retmax=narrow_above)
    term = name_term
    if n > narrow_above and _affiliation_clause(institution):
        term = f"{name_term} AND ({_affiliation_clause(institution)})"
        _, ids = eutils.esearch(term, retmax=narrow_above)
    return n, ids, term


def member_papers(member: dict[str, Any], grant_cores: list[str], grant_orgs: list[str], eutils: EUtils,
                  years: int = 5, max_pubs: int = 40, api_client=None, today: date | None = None,
                  narrow_above: int = 300, rare_name_max: int = 60, max_candidates: int = 400,
                  min_before_variants: int = 5) -> dict[str, Any]:
    """Papers kept for one member (see module docstring). When the roster surname finds
    fewer than ``min_before_variants`` papers, surname variants are tried too (compound
    surnames, a full middle name used as surname); those need an affiliation match."""
    today = today or date.today()
    first_year = today.year - int(years) + 1
    last, first = member["last"], member["first"]
    # unquoted [FAU] also matches "Last, First M"; add the initials form when the roster has a middle initial
    names = [f"{last.title()}, {first.title()}[FAU]"]
    if (member.get("middle") or "")[:1]:
        names.append(f'"{last.title()} {first[:1].upper()}{member["middle"][:1].upper()}"[au]')
    name_term = f"({' OR '.join(names)}) AND {first_year}:3000[dp]"
    places = [p for p in [member.get("institution"), *grant_orgs] if p]
    linked = grant_pmids(grant_cores, api_client)
    linked_set = set(linked)

    def evaluate(articles: list[dict[str, Any]], lasts: list[str]) -> tuple[list[dict[str, Any]], dict[str, int]]:
        kept: list[dict[str, Any]] = []
        counts = dict.fromkeys(("grant_linked", "name_affiliation", "name_only", "not_author",
                                "other_affiliation", "too_old"), 0)
        for a in articles:
            if not a["year"] or a["year"] < first_year:
                counts["too_old"] += 1
                continue
            i = author_index(a, lasts, first)
            if i is None:
                counts["not_author"] += 1
                continue
            affs = a["authors"][i]["affiliations"]
            if a["pmid"] in linked_set:
                src = "grant_linked"
            elif affs and affiliation_matches(affs, places):
                src = "name_affiliation"
            elif not affs and n_name <= rare_name_max and norm_last(a["authors"][i]["last"]) == norm_last(last):
                src = "name_only"
            else:
                counts["other_affiliation"] += 1
                continue
            counts[src] += 1
            n = len(a["authors"])
            kept.append({k: a[k] for k in ("pmid", "title", "journal", "year", "date", "doi", "abstract",
                                           "publication_types")}
                        | {"source": src, "n_authors": n, "author_position": i + 1,
                           "role": "first" if i == 0 else "last" if i == n - 1 and n > 1 else "middle",
                           "member_affiliation": affs[0] if affs else None,
                           "as_author": f"{a['authors'][i]['last']} {a['authors'][i]['initials']}".strip()})
        return kept, counts

    variants = surname_variants(member)
    try:
        n_name, ids, term = _search(eutils, name_term, member.get("institution"), narrow_above)
        cand = list(dict.fromkeys(linked[: max_candidates // 2] + ids))[:max_candidates]
        articles = eutils.efetch(cand) if cand else []
        lasts = [last]
        kept, counts = evaluate(articles, lasts)
        variant_term = None
        if len(kept) < min_before_variants and variants:
            vnames = " OR ".join(f"{v.title()}, {first.title()}[FAU]" for v in variants[:3])
            _, vids, variant_term = _search(eutils, f"({vnames}) AND {first_year}:3000[dp]",
                                            member.get("institution"), narrow_above)
            seen = set(cand)
            new = [i for i in vids if i not in seen][:max_candidates]
            articles += eutils.efetch(new) if new else []
            lasts = [last, *variants]
            kept, counts = evaluate(articles, lasts)
    except PubMedError as err:
        log.warning("%s: PubMed unavailable (%s); no papers", member.get("name"), err)
        return {"query": {"term": name_term, "error": str(err)}, "counts": {"linked_candidates": len(linked)},
                "papers": []}
    counts = {"linked_candidates": len(linked), "pubmed_name_hits": n_name, "fetched": len(articles), **counts}
    kept.sort(key=lambda p: (p["date"] or "", p["pmid"]), reverse=True)
    counts["kept"] = len(kept)
    return {"query": {"term": term, "variant_term": variant_term, "surnames": lasts, "first_year": first_year,
                      "places": places}, "counts": counts, "papers": kept[:max_pubs], "n_before_cap": len(kept)}
