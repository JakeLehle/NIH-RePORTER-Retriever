"""Rank study sections for a set of similar funded grants.

Each similar grant votes once, for the study section of its latest *competing*
review (new or renewal application, award type 1 or 2; non-competing years repeat
that review). Votes are weighted by Matchmaker rank, ``1 / log2(rank + 1)``, and
by recency: a review older than the ``recent_fy`` window counts ``old_review_weight``.

Study-section names in RePORTER come in three shapes:

  "Genetics of Health and Disease Study Section[GHD]"   standing section (code GHD)
  "Special Emphasis Panel[ZRG1 CB-E (50)]"               CSR special emphasis panel
  "ZHG1-HGR-P(M2)"                                       institute (here NHGRI) panel

Standing sections found in CSR's index of standing study sections
(https://grants.nih.gov/StudySections/StandingStudySections, cached) are
``csr_standing``; other bracketed codes are institute-chartered committees
or sections CSR has retired since the grant was reviewed (``standing_other``,
e.g. NHGRI's GNOM-G, or MGA from before CSR's 2020-2022 reorganisation).
``ZRG1-*`` panels are ``csr_sep``, other ``Z***`` panels ``ic_sep``. "NSS" (no
study section, e.g. the R00 phase of a K99/R00) counts as no section.
"""

from __future__ import annotations

import json
import logging
import math
import re
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from . import __version__
from .pipeline import write_json

log = logging.getLogger(__name__)

CSR_INDEX_URL = "https://grants.nih.gov/StudySections/StandingStudySections"
CSR_BASE = "https://grants.nih.gov"

KINDS = {
    "csr_standing": "CSR standing study section",
    "standing": "standing study section",
    "standing_other": "not a current CSR section (retired, or an institute committee)",
    "csr_sep": "CSR special emphasis panel",
    "ic_sep": "institute special emphasis panel",
}
SHORT = {"csr_standing": "CSR standing", "standing": "standing", "standing_other": "not current CSR",
         "csr_sep": "CSR SEP", "ic_sep": "institute SEP"}
STANDING_KINDS = ("csr_standing", "standing")
SEP_KINDS = ("csr_sep", "ic_sep")

_BRACKET = re.compile(r"^(.*?)\s*\[([^\]]+)\]\s*$")
_SEP = re.compile(r"^Z[A-Z]{2}\d")
NO_SECTION = {"NSS"}
_INDEX_LINK = re.compile(r'href="(?:https://grants\.nih\.gov)?(/StudySections/([A-Z]+)/([A-Z]+)/([A-Z0-9-]+))"')


class SectionError(RuntimeError):
    pass


# ------------------------------------------------------------------ parsing

def parse_section(fs: dict[str, Any] | None) -> dict[str, Any] | None:
    """Normalise one ``full_study_section`` record. None when there is no section."""
    fs = fs or {}
    srg = (fs.get("srg_code") or "").strip()
    raw = " ".join((fs.get("name") or "").split())
    if not srg and not raw:
        return None
    raw = raw or srg
    if raw.upper() in NO_SECTION or (srg.upper() in NO_SECTION and not _BRACKET.match(raw)):
        return None
    m = _BRACKET.match(raw)
    label, code = (m.group(1).strip(), m.group(2).strip()) if m else (None, raw)
    if _SEP.match(code):
        # "ZRG1 CB-E (50)" / "ZRG1-CB-E(50)R" / "ZHG1-HGR-P(M2)" -> key ZRG1-CB-E / ZHG1-HGR-P
        flat = re.sub(r"\s*\(", "(", code)
        flat = re.sub(r"\s+", "-", flat.strip())
        key = re.sub(r"\(.*$", "", flat).strip("-") or srg or flat
        parts = key.split("-")
        return {"key": key, "code": key, "srg_code": srg or parts[0], "raw_name": raw,
                "name": "Special Emphasis Panel", "kind": "csr_sep" if key.startswith("ZRG1") else "ic_sep",
                "family": "-".join(parts[:2]), "irg": parts[1] if len(parts) > 1 else None}
    return {"key": code, "code": code, "srg_code": srg or code.split("-")[0], "raw_name": raw,
            "name": label or code, "kind": "standing", "family": code, "irg": None}


# ------------------------------------------------------------------ CSR index

def parse_csr_index(html: str) -> dict[str, dict[str, Any]]:
    """{code: {url, division, branch}} from the CSR standing-study-sections page."""
    out: dict[str, dict[str, Any]] = {}
    for path, div, branch, code in _INDEX_LINK.findall(html):
        out.setdefault(code, {"url": CSR_BASE + path, "division": div, "branch": branch})
    return out


def fetch_csr_index(cache: str | Path | None = None, cache_days: float = 30, url: str = CSR_INDEX_URL,
                    session: requests.Session | None = None, timeout: float = 60) -> dict[str, Any] | None:
    """CSR's standing-section index, cached in ``cache`` for ``cache_days``.

    Returns None (with a warning) if the page cannot be read and there is no cache:
    sections are then classified from their names alone."""
    cache = Path(cache) if cache else None
    old = None
    if cache and cache.exists():
        old = json.loads(cache.read_text())
        age = (time.time() - old.get("fetched_epoch", 0)) / 86400
        if age < cache_days and old.get("sections"):
            return old
    session = session or requests.Session()
    try:
        resp = session.get(url, timeout=timeout,
                           headers={"User-Agent": f"nih-reporter-retriever/{__version__}"})
        resp.raise_for_status()
        sections = parse_csr_index(resp.text)
        if len(sections) < 20:
            raise SectionError(f"only {len(sections)} study-section links found on {url}; the page may have changed")
    except (requests.RequestException, SectionError) as err:
        if old:
            log.warning("CSR index unavailable (%s); using the cached copy from %s", err, old.get("fetched_at"))
            return old
        log.warning("CSR index unavailable (%s); classifying sections from their names only", err)
        return None
    data = {"url": url, "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "fetched_epoch": time.time(), "sections": sections}
    if cache:
        write_json(data, cache)
    log.info("CSR index: %d standing study sections", len(sections))
    return data


# ------------------------------------------------------------------ ranking

def rank_weight(rank: int) -> float:
    return 1.0 / math.log2(rank + 1)


def rank_sections(similar: dict[str, Any], n_sections: int = 3, include_sep: bool = False,
                  pin: list[str] | None = None, exclude: list[str] | None = None,
                  old_review_weight: float = 0.5, csr_index: dict[str, Any] | None = None) -> dict[str, Any]:
    """Score study sections from ``similar_grants.json`` content; choose the top ones."""
    pin = [p.strip().upper() for p in pin or [] if p.strip()]
    exclude = {e.strip().upper() for e in exclude or [] if e.strip()}
    index = (csr_index or {}).get("sections") or {}
    cutoff = similar["window"]["first_fy"]
    pool = [g for g in similar["grants"] if g.get("in_pool")]
    agg: dict[str, dict[str, Any]] = {}
    no_section = 0
    for g in pool:
        rev = g.get("review")
        if not rev:
            no_section += 1
            continue
        recent = (rev.get("fiscal_year") or 0) >= cutoff
        w = rank_weight(g["rank"]) * (1.0 if recent else old_review_weight)
        s = agg.setdefault(rev["key"], {
            **{k: rev[k] for k in ("key", "code", "srg_code", "name", "kind", "family", "irg")},
            "score": 0.0, "n_grants": 0, "n_active": 0, "n_recent_reviews": 0,
            "activity_codes": Counter(), "institutes": Counter(), "raw_names": Counter(), "grants": []})
        s["score"] += w
        s["n_grants"] += 1
        s["n_active"] += bool(g.get("is_active"))
        s["n_recent_reviews"] += recent
        s["activity_codes"][g.get("activity_code") or "?"] += 1
        s["institutes"][g.get("institute") or "?"] += 1
        s["raw_names"][rev["raw_name"]] += 1
        s["grants"].append({"rank": g["rank"], "core_project_num": g["core_project_num"],
                            "title": g.get("title"), "appl_id": g.get("appl_id"),
                            "review_fy": rev.get("fiscal_year"), "weight": round(w, 4),
                            "is_active": g.get("is_active")})
    total = sum(s["score"] for s in agg.values()) or 1.0
    rows = []
    for s in agg.values():
        kind = s["kind"]
        info = index.get(s["code"])
        if kind == "standing":
            kind = "csr_standing" if info else ("standing_other" if index else "standing")
        if kind == "csr_sep" and s["irg"]:
            s["irg_sections"] = sorted(c for c, v in index.items() if v.get("branch") == s["irg"])
        s.update(kind=kind, kind_label=KINDS[kind], score=round(s["score"], 4),
                 share=round(s["score"] / total, 4), csr_url=(info or {}).get("url"),
                 csr_branch=(info or {}).get("branch"), csr_division=(info or {}).get("division"),
                 activity_codes=dict(s["activity_codes"].most_common()),
                 institutes=dict(s["institutes"].most_common()),
                 raw_names=dict(s["raw_names"].most_common()),
                 grants=sorted(s["grants"], key=lambda x: x["rank"]))
        rows.append(s)
    rows.sort(key=lambda s: (-s["score"], s["key"]))
    for i, s in enumerate(rows, 1):
        s["rank"] = i

    eligible = STANDING_KINDS + (SEP_KINDS if include_sep else ())
    # pinned sections come on top of the n_sections best eligible ones
    by_key = {s["key"].upper(): s for s in rows}
    selected = [by_key[p]["key"] for p in pin if p in by_key and p not in exclude]
    n_auto = 0
    for s in rows:
        if n_auto >= n_sections:
            break
        if s["kind"] in eligible and s["key"].upper() not in exclude and s["key"] not in selected:
            selected.append(s["key"])
            n_auto += 1
    missing_pins = [p for p in pin if p not in by_key]
    for s in rows:
        s["selected"] = s["key"] in selected
        s["pinned"] = s["key"].upper() in pin
        s["excluded"] = s["key"].upper() in exclude

    families: dict[str, dict[str, Any]] = {}
    for s in rows:
        if s["kind"] in SEP_KINDS:
            f = families.setdefault(s["family"], {"family": s["family"], "kind": s["kind"], "irg": s["irg"],
                                                  "score": 0.0, "n_grants": 0, "panels": [],
                                                  "irg_sections": s.get("irg_sections") or []})
            f["score"] = round(f["score"] + s["score"], 4)
            f["n_grants"] += s["n_grants"]
            f["panels"].append(s["key"])
    return {
        "settings": {"n_sections": n_sections, "include_sep": include_sep, "pin": pin,
                     "exclude": sorted(exclude), "old_review_weight": old_review_weight},
        "window": similar["window"],
        "csr_index": {"used": bool(index), "fetched_at": (csr_index or {}).get("fetched_at"),
                      "n_sections": len(index)},
        "n_pool": len(pool), "n_with_section": len(pool) - no_section, "n_without_section": no_section,
        "selected": selected, "missing_pins": missing_pins,
        "sections": rows, "sep_families": sorted(families.values(), key=lambda f: -f["score"]),
    }


# ------------------------------------------------------------------ outputs

def _bar(x: float, width: int = 20) -> str:
    return "█" * max(1, round(x * width)) if x > 0 else ""


def _short(t: str | None, n: int = 70) -> str:
    t = " ".join((t or "").split())
    return t if len(t) <= n else t[: n - 1].rstrip() + "…"


def write_outputs(ranking: dict[str, Any], out_dir: str | Path, overlap: dict[str, Any] | None = None,
                  top: int = 25) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_json(ranking, out / "sections.json")
    cols = ["rank", "key", "name", "kind", "score", "share", "n_grants", "n_active", "n_recent_reviews",
            "activity_codes", "institutes", "selected", "csr_url"]
    df = pd.DataFrame([{**{c: s.get(c) for c in cols},
                        "activity_codes": "; ".join(f"{k} {v}" for k, v in s["activity_codes"].items()),
                        "institutes": "; ".join(f"{k} {v}" for k, v in s["institutes"].items()),
                        "top_grants": "; ".join(g["core_project_num"] for g in s["grants"][:5])}
                       for s in ranking["sections"]])
    df.to_csv(out / "section_ranking.csv", index=False)

    w = ranking["window"]
    lines = ["# Study-section ranking", "",
             f"- **Similar grants in the pool:** {ranking['n_pool']} (Matchmaker's most similar projects funded "
             f"FY{w['first_fy']}–FY{w['current_fy']}"
             + (f", activity codes {', '.join(w['activity_codes'])}" if w.get("activity_codes") else "") + ")",
             f"- **With a study section on record:** {ranking['n_with_section']} "
             f"({ranking['n_without_section']} without one are not counted)",
             "- **Score:** one vote per grant for the section of its latest competing review (new or renewal), "
             "weighted 1/log2(rank+1) by similarity rank; reviews before "
             f"FY{w['first_fy']} count ×{ranking['settings']['old_review_weight']}.",
             "- **Kinds:** CSR standing = a current CSR study section (rosters available); not current CSR = "
             "retired in CSR's reorganisation or an institute committee; SEP = special emphasis panel.",
             "- **CSR index:** " + (f"{ranking['csr_index']['n_sections']} standing sections "
                                    f"(read {ranking['csr_index']['fetched_at']})" if ranking["csr_index"]["used"]
                                    else "not available, so sections are classified by name only")]
    if overlap:
        lines.append(f"- **Overlap screen:** **{overlap['status']}**, see `../overlap/overlap_report.md`")
    sel = [s for s in ranking["sections"] if s["selected"]]
    lines.append("- **Selected for rosters:** " + (", ".join(f"**{s['key']}** ({s['name']})" for s in sel)
                                                   or "none"))
    if ranking.get("missing_pins"):
        lines.append(f"- **Pinned but not found among the similar grants:** {', '.join(ranking['missing_pins'])}")
    lines += ["", "## Ranked sections", "",
              "| # | Section | Kind | Score | Share | Grants (active) | Activity codes | Selected |",
              "|---:|---|---|---:|---|---:|---|:---:|"]
    for s in ranking["sections"][:top]:
        name = s["key"] if s["name"] in (s["key"], "Special Emphasis Panel") else f"{s['key']}: {s['name']}"
        if s["csr_url"]:
            name = f"[{name}]({s['csr_url']})"
        codes = ", ".join(f"{k} {v}" for k, v in list(s["activity_codes"].items())[:3])
        flag = "✓" + (" (pinned)" if s["pinned"] else "") if s["selected"] else ("excluded" if s["excluded"] else "")
        lines.append(f"| {s['rank']} | {name} | {SHORT[s['kind']]} | {s['score']:.2f} | `{_bar(s['share'])}` "
                     f"{s['share']:.0%} | {s['n_grants']} ({s['n_active']}) | {codes} | {flag} |")
    if len(ranking["sections"]) > top:
        lines.append(f"\n{len(ranking['sections']) - top} more in `section_ranking.csv`.")
    if ranking["sep_families"]:
        lines += ["", "## Special emphasis panels, grouped", "",
                  "SEPs are put together for each meeting, so they have no standing roster. Groups show where "
                  "similar work went when it was not reviewed by a standing section.", "",
                  "| Group | Kind | Score | Grants | Panels | Standing sections in the same review group |",
                  "|---|---|---:|---:|---|---|"]
        for f in ranking["sep_families"][:12]:
            lines.append(f"| {f['family']} | {SHORT[f['kind']]} | {f['score']:.2f} | {f['n_grants']} | "
                         f"{', '.join(f['panels'][:4])}{' …' if len(f['panels']) > 4 else ''} | "
                         f"{', '.join(f['irg_sections'][:8])} |")
    for s in sel:
        lines += ["", f"## {s['key']}: {s['name']}", "",
                  f"{s['kind_label']}; score {s['score']:.2f} ({s['share']:.0%} of all votes); "
                  f"{s['n_grants']} similar grants, {s['n_active']} active; "
                  f"institutes: {', '.join(f'{k} {v}' for k, v in list(s['institutes'].items())[:5])}."]
        if s["csr_url"]:
            lines.append(f"CSR page (roster link): {s['csr_url']}")
        lines += ["", "| Similarity rank | Grant | Title | Review FY |", "|---:|---|---|---:|"]
        for g in s["grants"][:8]:
            link = (f"[{g['core_project_num']}](https://reporter.nih.gov/project-details/{g['appl_id']})"
                    if g.get("appl_id") else g["core_project_num"])
            lines.append(f"| {g['rank']} | {link} | {_short(g['title'])} | {g['review_fy'] or ''} |")
    lines += ["", "Change `study_section.sections` in the config (n_sections, include_sep, pin, exclude) "
              "or the flags of `nih-reporter studysection` to change the choice."]
    (out / "section_ranking.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
