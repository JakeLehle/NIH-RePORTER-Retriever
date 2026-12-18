"""Study-section pages and rosters from CSR (grants.nih.gov) and eRA (public.era.nih.gov).

For each selected standing study section:

1. The CSR section page (e.g. https://grants.nih.gov/StudySections/DBIB/MGG/GHD) gives the
   section's scope (Summary, Topics, Shared Interests and Overlaps), the link to its
   standing roster (``pubroster/roster.era?CID=...``) and links to the rosters of its
   recent meetings (``pubroster/preRosIndex.era?AGENDA=...&CID=...``, "List of Reviewers
   on <date>").
2. The standing roster lists chartered members with the year their term ends.
3. Each meeting roster lists everyone who reviewed at that meeting; temporary members are
   marked ``*``.

Members are merged: standing members, plus temporary members of the last ``meetings``
meetings, with how many of those meetings each one attended. NIH staff (scientific review
officer, support staff) are left out, and no contact details are kept: the rosters are
used to understand the reviewers' science, never to contact them (NIH policy forbids
applicants from contacting reviewers about an application).

Pages are fetched politely (one request per second) and cached for ``cache_days``.
"""

from __future__ import annotations

import hashlib
import html as htmlmod
import json
import logging
import re
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

from . import __version__
from .pipeline import write_json
from .queries import slugify

log = logging.getLogger(__name__)

ROSTER_LINK = re.compile(r"https?://public\.era\.nih\.gov/pubroster/roster\.era\?CID=(\d+)")
MEETING_LINK = re.compile(r"https?://public\.era\.nih\.gov/pubroster/preRosIndex\.era\?AGENDA=(\d+)&(?:amp;)?CID=(\d+)")
ZIP_END = re.compile(r"\b\d{5}(?:-\d{4})?$")
COUNTRIES = {"CANADA", "UNITED KINGDOM", "UK", "ENGLAND", "SCOTLAND", "GERMANY", "FRANCE", "ITALY", "SPAIN",
             "SWITZERLAND", "NETHERLANDS", "SWEDEN", "DENMARK", "NORWAY", "FINLAND", "BELGIUM", "AUSTRIA",
             "ISRAEL", "AUSTRALIA", "NEW ZEALAND", "JAPAN", "CHINA", "SINGAPORE", "INDIA", "BRAZIL", "MEXICO",
             "SOUTH AFRICA", "IRELAND", "KOREA", "SOUTH KOREA", "TAIWAN", "PORTUGAL", "GREECE", "CHILE"}
DEGREES = {"PHD", "MD", "DSC", "SCD", "DVM", "VMD", "MPH", "MS", "MSC", "MA", "MBA", "DRPH", "PHARMD", "DDS",
           "DMD", "RN", "BSN", "MSN", "DNP", "JD", "BS", "BA", "MBBS", "MBCHB", "OD", "AUD", "PSYD", "EDD",
           "DPH", "DNSC", "MSW", "LCSW", "MHS", "MSCI", "FACC", "FACS", "DPHIL", "PHMD", "PE", "MPA", "MPP",
           "MMSC", "MSPH", "SCM", "MENG", "MED", "PA", "CCC-SLP", "OTR", "PT", "DPT", "OTD", "BCH", "BM"}
STAFF_HEADINGS = ("SCIENTIFIC REVIEW", "EXTRAMURAL SUPPORT", "GRANTS TECHNICAL", "REVIEW ASSISTANT",
                  "PROGRAM ASSISTANT", "SUPPORT STAFF")

_lock = threading.Lock()
_last = 0.0


class RosterError(RuntimeError):
    pass


# ------------------------------------------------------------------ fetching

class PageFetcher:
    """GET with a polite throttle and an on-disk cache (``cache_dir``/<sha>.html)."""

    def __init__(self, cache_dir: str | Path | None = None, cache_days: float = 30, min_interval: float = 1.0,
                 timeout: float = 60, max_retries: int = 3, session: requests.Session | None = None):
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.cache_days = cache_days
        self.min_interval = min_interval
        self.timeout = timeout
        self.max_retries = max_retries
        self.session = session or requests.Session()
        self.fetched: dict[str, str] = {}   # url -> fetched_at, for provenance

    def _throttle(self) -> None:
        global _last
        with _lock:
            wait = _last + self.min_interval - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            _last = time.monotonic()

    def get(self, url: str) -> str:
        path = meta = None
        if self.cache_dir:
            key = hashlib.sha256(url.encode()).hexdigest()[:24]
            path, meta = self.cache_dir / f"{key}.html", self.cache_dir / f"{key}.json"
            if path.exists() and meta.exists():
                m = json.loads(meta.read_text())
                if (time.time() - m.get("epoch", 0)) / 86400 < self.cache_days:
                    self.fetched[url] = m.get("fetched_at")
                    return path.read_text(encoding="utf-8")
        last: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            self._throttle()
            try:
                resp = self.session.get(url, timeout=self.timeout,
                                        headers={"User-Agent": f"nih-reporter-retriever/{__version__}"})
                if resp.status_code == 200:
                    text = resp.text
                    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
                    self.fetched[url] = now
                    if path:
                        path.parent.mkdir(parents=True, exist_ok=True)
                        path.write_text(text, encoding="utf-8")
                        meta.write_text(json.dumps({"url": url, "fetched_at": now, "epoch": time.time()}))
                    return text
                if resp.status_code < 500 and resp.status_code != 429:
                    raise RosterError(f"HTTP {resp.status_code} for {url}")
                last = RosterError(f"HTTP {resp.status_code} for {url}")
            except requests.RequestException as err:
                last = err
            time.sleep(min(30, 2 ** attempt))
        raise RosterError(f"Could not read {url}: {last}")


# ------------------------------------------------------------------ section page

def _clean(text: str) -> str:
    return " ".join(htmlmod.unescape(text or "").split())


def parse_section_page(page: str, url: str | None = None) -> dict[str, Any]:
    """Scope text and roster links from a CSR study-section page."""
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(page, "lxml")
    main = soup.find("main") or soup
    title = _clean((main.find("h1") or soup.find("h1") or soup.new_tag("x")).get_text(" "))

    def section(name: str) -> list[str]:
        h = next((h for h in main.find_all(["h2", "h3"]) if _clean(h.get_text(" ")).lower() == name.lower()), None)
        if not h:
            return []
        out = []
        for el in h.find_all_next():
            if el.name in ("h2", "h3"):
                break
            if el.name in ("p", "li") and not el.find(["p", "li"]):
                t = _clean(el.get_text(" "))
                if t:
                    out.append(t)
        return out

    roster = ROSTER_LINK.search(page)
    meetings = []
    seen = set()
    for a in main.find_all("a", href=True):
        m = MEETING_LINK.search(a["href"])
        if m and m.group(1) not in seen:
            seen.add(m.group(1))
            date = re.search(r"(\d{1,2}/\d{1,2}/\d{4})", a.get_text(" "))
            meetings.append({"agenda": m.group(1), "cid": m.group(2), "url": m.group(0).replace("&amp;", "&"),
                             "date": _iso(date.group(1)) if date else None})
    meetings.sort(key=lambda m: m["date"] or "", reverse=True)
    return {"url": url, "title": title, "summary": " ".join(section("Summary")), "topics": section("Topics"),
            "shared_interests": section("Shared Interests and Overlaps"),
            "roster_url": roster.group(0) if roster else None, "cid": roster.group(1) if roster else None,
            "meetings": meetings}


def _iso(us_date: str) -> str:
    m, d, y = us_date.split("/")
    y = int(y) + (2000 if len(y) == 2 else 0)
    return f"{y:04d}-{int(m):02d}-{int(d):02d}"


# ------------------------------------------------------------------ roster pages

def _segments(page: str) -> list[str]:
    """Roster page -> text segments split at <br>, <p> and bold headings ('@@HEADING')."""
    start = page.find("<h1")
    body = page[start:] if start >= 0 else page
    body = re.sub(r"(?is)<script.*?</script>|<style.*?</style>", " ", body)
    body = re.sub(r"(?is)<b>(.*?)</b>",
                  lambda m: "\n§@@" + re.sub(r"<[^>]+>", " ", m.group(1)) + "§\n", body)
    body = re.sub(r"(?is)<br\s*/?>|</?p(?:\s[^>]*)?>|</?h\d[^>]*>|</?center>", "\n§\n", body)
    text = htmlmod.unescape(re.sub(r"<[^>]+>", " ", body))
    return [s for s in (" ".join(x.split()) for x in text.split("§")) if s]


def _role(heading: str) -> str | None:
    h = re.sub(r"[-\s]+$", "", heading.upper()).strip(" -")
    if "CHAIR" in h:
        return "chair"
    if any(s in h for s in STAFF_HEADINGS):
        return "staff"
    if "MAIL" in h and "REVIEW" in h:
        return "mail_reviewer"
    if "MEMBER" in h or "REVIEWER" in h:
        return "member"
    return None


def _is_address(seg: str) -> bool:
    s = seg.upper().rstrip(" ,.")
    if ZIP_END.search(s):
        return True
    last = s.split(",")[-1].strip()
    return last in COUNTRIES or (s.count(",") >= 2 and bool(re.search(r"\d", last)) and len(last) <= 10)


_NAME = re.compile(r"^[A-Z][A-Z'`\-. ]*,\s*[A-Z]")


def _looks_like_name(seg: str) -> bool:
    if not _NAME.match(seg) or _is_address(seg):
        return False
    parts = [p.strip() for p in re.sub(r"\(\d{2}\)|\*", "", seg).split(",")]
    return len(parts) >= 2 and (len(parts) >= 3 and any(p.replace(".", "") in DEGREES for p in parts[2:])
                                or bool(re.search(r"\(\d{2}\)|\*", seg)))


def parse_name(seg: str) -> dict[str, Any]:
    """'ARBOLEDA, VALERIE A, MD, PHD (29)' / 'ABRAMS, CHARLES K, MD, PHD *'."""
    term = re.search(r"\((\d{2})\)", seg)
    temporary = "*" in seg
    s = re.sub(r"\(\d{2}\)|\*", "", seg).strip(" ,")
    parts = [p.strip() for p in s.split(",") if p.strip()]
    last = parts[0] if parts else ""
    given = parts[1] if len(parts) > 1 else ""
    degrees = [p for p in parts[2:]]
    tokens = given.split()
    first = tokens[0] if tokens else ""
    middle = " ".join(tokens[1:])
    return {"last": last, "first": first, "middle": middle, "degrees": degrees,
            "term_end": 2000 + int(term.group(1)) if term else None, "temporary": temporary}


def display_name(m: dict[str, Any]) -> str:
    def cap(x: str) -> str:
        return "-".join(w.capitalize() for w in x.split("-")) if x.isupper() else x
    middle = " ".join(w if len(w) <= 2 else cap(w) for w in (m["middle"] or "").split())  # initials stay "CJ"
    parts = [" ".join(cap(w) for w in m["first"].split()), middle, " ".join(cap(w) for w in m["last"].split())]
    return " ".join(p for p in parts if p)


def parse_roster(page: str) -> dict[str, Any]:
    """Members of a standing or meeting roster page (staff left out)."""
    segs = _segments(page)
    h1 = re.search(r"(?is)<h1[^>]*>(.*?)</h1>", page)
    title = _clean(re.sub(r"<[^>]+>", " ", h1.group(1))) if h1 else None
    meeting = next((s.lstrip("@").strip() for s in segs
                    if re.search(r"\d{2}/\d{2}/\d{2}\s*-\s*\d{2}/\d{2}/\d{2}", s)), None)
    people: list[dict[str, Any]] = []
    role: str | None = None
    cur: list[str] | None = None
    cur_role = None

    def close(lines: list[str] | None, r: str | None) -> None:
        if not lines or r == "staff" or r is None:
            return
        name = parse_name(lines[0])
        body: list[str] = []
        for ln in lines[1:]:  # join wrapped lines ("...MEDICINE," + "HUMAN GENETICS, AND ...")
            if body and (body[-1].endswith(",") or ln.startswith("AND ") or ln.startswith("& ")):
                body[-1] = f"{body[-1]} {ln}"
            else:
                body.append(ln)
        addr = body.pop() if body and _is_address(body[-1]) else None
        city = state = postal = country = None
        if addr:
            bits = [b.strip() for b in addr.split(",") if b.strip()]
            city = bits[0] if bits else None
            if ZIP_END.search(addr):
                state, postal, country = (bits[1] if len(bits) > 2 else None), bits[-1], "USA"
            else:
                country = bits[-1] if bits else None
        people.append({**name, "role": "temporary" if (name["temporary"] and r == "member") else r,
                       "title": body[0] if body else None,
                       "departments": body[1:-1] if len(body) > 2 else [],
                       "institution": body[-1] if len(body) > 1 else None,
                       "city": city, "state": state, "postal_code": postal, "country": country})

    for seg in segs:
        if seg.startswith("@@"):
            r = _role(seg[2:])
            if r:
                close(cur, cur_role)
                cur, role = None, r
            continue
        if role is None:
            continue
        if cur is None:
            if _looks_like_name(seg) or (role != "staff" and _NAME.match(seg)):
                cur, cur_role = [seg], role
            continue
        if _looks_like_name(seg) and len(cur) >= 2:  # next person, previous had no address line
            close(cur, cur_role)
            if cur_role == "chair":
                role = "member"
            cur, cur_role = [seg], role
            continue
        cur.append(seg)
        if _is_address(seg):
            close(cur, cur_role)
            if cur_role == "chair":   # standing rosters list members without a heading
                role = "member"
            cur = None
    close(cur, cur_role)
    for p in people:
        if p["role"] in ("member", "chair") and p.get("temporary"):
            p["role"] = "temporary"
    return {"title": title, "meeting": meeting, "members": people}


# ------------------------------------------------------------------ merging

def member_key(m: dict[str, Any]) -> str:
    return "rv_" + slugify(f"{m['last']} {m['first']}")


def merge_rosters(code: str, standing: dict[str, Any] | None, meetings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One entry per person for a section: standing members + meeting reviewers."""
    out: dict[str, dict[str, Any]] = {}

    def add(p: dict[str, Any], source: str, date: str | None) -> None:
        k = member_key(p)
        e = out.get(k)
        if e is None:
            e = out[k] = {"key": k, **{f: p.get(f) for f in ("last", "first", "middle", "degrees", "title",
                                                             "departments", "institution", "city", "state",
                                                             "country")},
                          "name": display_name(p), "section": code, "standing": False, "chair": False,
                          "term_end": None, "meetings": [], "mail_reviewer": False}
        if source == "standing":
            e["standing"] = True
            e["term_end"] = p.get("term_end")
        else:
            e["meetings"].append(date)
            # the newest roster has the newest institution
            for f in ("title", "departments", "institution", "city", "state", "country"):
                if p.get(f) and (not e.get("_newest") or (date or "") > e["_newest"]):
                    e[f] = p.get(f)
            e["_newest"] = max(e.get("_newest") or "", date or "")
        e["chair"] = e["chair"] or p.get("role") == "chair"
        e["mail_reviewer"] = e["mail_reviewer"] or p.get("role") == "mail_reviewer"

    for p in (standing or {}).get("members", []):
        add(p, "standing", None)
    for mt in meetings:
        for p in mt["members"]:
            add(p, "meeting", mt.get("date"))
    rows = []
    for e in out.values():
        e.pop("_newest", None)
        e["meetings"] = sorted({d for d in e["meetings"] if d}, reverse=True)
        e["n_meetings"] = len(e["meetings"])
        e["role"] = "chair" if e["chair"] else "standing" if e["standing"] else (
            "mail reviewer" if e["mail_reviewer"] else "temporary")
        rows.append(e)
    rows.sort(key=lambda e: ({"chair": 0, "standing": 1, "temporary": 2, "mail reviewer": 3}[e["role"]],
                             -e["n_meetings"], e["last"], e["first"]))
    return rows


def fetch_section(s: dict[str, Any], fetcher: PageFetcher, meetings: int = 3) -> dict[str, Any]:
    """Section page + standing roster + last ``meetings`` meeting rosters -> merged members."""
    if not s.get("csr_url"):
        raise RosterError(f"{s['key']} has no CSR page (not a current CSR standing section), so no roster")
    page = parse_section_page(fetcher.get(s["csr_url"]), s["csr_url"])
    standing = parse_roster(fetcher.get(page["roster_url"])) if page["roster_url"] else None
    mts = []
    for mt in page["meetings"][:max(0, int(meetings))]:
        try:
            r = parse_roster(fetcher.get(mt["url"]))
        except RosterError as err:
            log.warning("%s: meeting roster %s unavailable (%s)", s["key"], mt["url"], err)
            continue
        mts.append({**mt, "n_members": len(r["members"]), "members": r["members"]})
    members = merge_rosters(s["key"], standing, mts)
    if not members:
        log.warning("%s: no members found on its roster pages; the page layout may have changed", s["key"])
    return {
        "key": s["key"], "name": s.get("name"), "kind": s.get("kind"), "csr_url": s["csr_url"],
        "scope": {k: page[k] for k in ("summary", "topics", "shared_interests")},
        "roster_url": page["roster_url"],
        "standing_roster": {"title": (standing or {}).get("title"), "n_members": len((standing or {}).get("members", []))},
        "meetings": [{k: m[k] for k in ("date", "url", "agenda", "n_members")} for m in mts],
        "members": members,
        "fetched_at": {u: t for u, t in fetcher.fetched.items()
                       if u in {s["csr_url"], page["roster_url"], *(m["url"] for m in mts)}},
    }


def fetch_rosters(ranking: dict[str, Any], out_dir: str | Path, meetings: int = 3, cache_days: float = 30,
                  session: requests.Session | None = None, fetcher: PageFetcher | None = None) -> dict[str, Any]:
    """Rosters of every selected section -> rosters/<KEY>.json, rosters/members.json, rosters/rosters.md."""
    out = Path(out_dir)
    fetcher = fetcher or PageFetcher(out / "cache", cache_days, session=session)
    by_key = {s["key"]: s for s in ranking["sections"]}
    sections, skipped = [], []
    for key in ranking["selected"]:
        s = by_key[key]
        try:
            sec = fetch_section(s, fetcher, meetings)
        except RosterError as err:
            log.warning("%s", err)
            skipped.append({"key": key, "reason": str(err)})
            continue
        write_json(sec, out / f"{slugify(key).upper()}.json")
        sections.append(sec)
        log.info("%s: %d members (%d standing, %d meetings)", key, len(sec["members"]),
                 sec["standing_roster"]["n_members"], len(sec["meetings"]))
    # one entry per person across sections
    people: dict[str, dict[str, Any]] = {}
    for sec in sections:
        for m in sec["members"]:
            p = people.setdefault(m["key"], {k: v for k, v in m.items()
                                             if k not in ("section", "standing", "chair", "term_end", "meetings",
                                                          "n_meetings", "role", "mail_reviewer")})
            p.setdefault("sections", []).append({k: m[k] for k in ("section", "role", "standing", "term_end",
                                                                    "meetings", "n_meetings")})
    members = sorted(people.values(), key=lambda p: (p["last"], p["first"]))
    result = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "settings": {"meetings": meetings, "cache_days": cache_days},
              "sections": [{k: s[k] for k in ("key", "name", "csr_url", "roster_url")} | {
                  "n_members": len(s["members"]), "meetings": [m["date"] for m in s["meetings"]]} for s in sections],
              "skipped": skipped, "members": members}
    write_json(result, out / "members.json")
    write_rosters_report(result, sections, out / "rosters.md")
    return result


def write_rosters_report(result: dict[str, Any], sections: list[dict[str, Any]], path: Path) -> None:
    lines = ["# Study-section rosters", "",
             "Rosters are public. They are used here only to understand the reviewers' science. "
             "NIH policy: applicants must not contact study-section members about an application.", "",
             f"- **Sections:** {', '.join(s['key'] for s in sections) or 'none'}; "
             f"**people:** {len(result['members'])} (standing members + temporary members of the last "
             f"{result['settings']['meetings']} meetings)"]
    for sk in result["skipped"]:
        lines.append(f"- **Skipped {sk['key']}:** {sk['reason']}")
    for s in sections:
        lines += ["", f"## {s['key']}: {s['name']}", "", s["scope"]["summary"] or "", "",
                  f"Standing roster: {s['standing_roster']['n_members']} members ({s['roster_url']}). Meetings: "
                  + (", ".join(f"{m['date']} ({m['n_members']})" for m in s["meetings"]) or "none listed"), "",
                  "| Member | Role | Meetings | Institution | Term ends |", "|---|---|---:|---|---:|"]
        for m in s["members"]:
            lines.append(f"| {m['name']} | {m['role']} | {m['n_meetings']} | {m.get('institution') or ''} | "
                         f"{m.get('term_end') or ''} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
