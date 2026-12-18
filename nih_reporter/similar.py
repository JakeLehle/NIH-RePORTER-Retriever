"""Funded grants similar to a piece of text (your Specific Aims), with the study
section that reviewed each one.

1. RePORTER Matchmaker's ``/Projects`` service returns the (up to) 500 most similar
   projects, ranked (``match_score``). Despite its "active projects" switch the list
   is mostly recent grants, active or ended; asking for all projects times out.
2. Every similar grant is looked up in the official RePORTER API (all fiscal years)
   for its abstract, PIs, institute and ``full_study_section``.
3. The study section of a grant is the one on its latest *competing* record (award
   type 1 = new, 2 = renewal). Non-competing years (type 5) repeat that review and
   supplements (type 3) are reviewed separately, so neither is used, unless a grant
   has no competing record in RePORTER (then the latest main record with a section).
4. The pool for ranking is the grants funded in the last ``recent_fy`` fiscal years
   (NIH fiscal years start on October 1), optionally only some activity codes.
"""

from __future__ import annotations

import logging
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

from .matchmaker import MAX_TEXT_CHARS, MatchmakerClient, MatchmakerError, _display
from .pipeline import write_json
from .sections import parse_section

log = logging.getLogger(__name__)

API_FIELDS = ["ApplId", "CoreProjectNum", "ProjectNum", "FiscalYear", "AwardType", "FullStudySection",
              "ActivityCode", "IsActive", "ProjectTitle", "AbstractText", "PrincipalInvestigators",
              "Organization", "AgencyIcAdmin", "ProjectStartDate", "ProjectEndDate", "SubprojectId"]


def current_fy(today: date | None = None) -> int:
    today = today or date.today()
    return today.year + 1 if today.month >= 10 else today.year


def _award_type(rec: dict[str, Any]) -> str:
    return str(rec.get("award_type") or "").strip()


def _main(recs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Records of the grant itself: no subprojects, no supplements."""
    m = [r for r in recs if not r.get("subproject_id") and not _award_type(r).startswith("3")]
    return m or [r for r in recs if not r.get("subproject_id")] or recs


def competing_review(recs: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The study section of a grant's latest competing review, parsed (None if unknown)."""
    main = _main(recs)
    order = sorted(main, key=lambda r: (r.get("fiscal_year") or 0, r.get("appl_id") or 0), reverse=True)
    for source, pick in (("competing", lambda r: _award_type(r)[:1] in ("1", "2")), ("inferred", lambda r: True)):
        for r in order:
            if pick(r):
                sec = parse_section(r.get("full_study_section"))
                if sec:
                    return {**sec, "fiscal_year": r.get("fiscal_year"), "award_type": _award_type(r),
                            "project_num": r.get("project_num"), "source": source}
    return None


def summarise_grant(core: str, recs: list[dict[str, Any]]) -> dict[str, Any]:
    main = _main(recs)
    latest = max(main, key=lambda r: (r.get("fiscal_year") or 0, r.get("appl_id") or 0))
    with_abstract = [r for r in sorted(main, key=lambda r: r.get("fiscal_year") or 0, reverse=True)
                     if (r.get("abstract_text") or "").strip()]
    pis = []
    for p in latest.get("principal_investigators") or []:
        name = _display(p.get("full_name") or "")
        if name and name not in pis:
            pis.append(name)
    fys = [r.get("fiscal_year") for r in main if r.get("fiscal_year")]
    return {
        "core_project_num": core, "project_num": latest.get("project_num"), "appl_id": latest.get("appl_id"),
        "title": latest.get("project_title"),
        "abstract": " ".join((with_abstract[0]["abstract_text"] if with_abstract else "").split()),
        "activity_code": latest.get("activity_code"),
        "institute": (latest.get("agency_ic_admin") or {}).get("abbreviation"),
        "organization": (latest.get("organization") or {}).get("org_name"),
        "pis": pis, "first_fy": min(fys) if fys else None, "latest_fy": max(fys) if fys else None,
        "project_end_date": (latest.get("project_end_date") or "")[:10] or None,
        "is_active": any(r.get("is_active") for r in recs),
        "review": competing_review(recs),
    }


def fetch_records(cores: list[str], api_client=None, batch: int = 100) -> dict[str, list[dict[str, Any]]]:
    """Every RePORTER record (all fiscal years) of each core project number."""
    from .api import ReporterClient

    api_client = api_client or ReporterClient()
    by_core: dict[str, list[dict[str, Any]]] = {}
    for i in range(0, len(cores), batch):
        res = api_client.search({"project_nums": cores[i:i + batch]}, include_fields=API_FIELDS)
        for rec in res["results"]:
            by_core.setdefault(rec.get("core_project_num"), []).append(rec)
    return by_core


def find_similar(text: str, out_dir: str | Path, limit: int = 500, recent_fy: int = 5,
                 activity_codes: list[str] | None = None, active_only: bool = True,
                 client: MatchmakerClient | None = None, api_client=None,
                 today: date | None = None) -> dict[str, Any]:
    """Matchmaker similar projects + API details -> ``similar_grants.json`` in out_dir."""
    readable = text.strip()
    text = " ".join(text.split())
    if not text:
        raise MatchmakerError("The aims text is empty.")
    if len(text) > MAX_TEXT_CHARS:
        raise MatchmakerError(f"Matchmaker accepts up to {MAX_TEXT_CHARS:,} characters; the text has "
                              f"{len(text):,}. Trim it to the aims page.")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "aims_extracted.txt").write_text(readable + "\n", encoding="utf-8")
    client = client or MatchmakerClient()
    projects = client.similar_projects(text, active_only)[: int(limit)]
    log.info("Matchmaker returned %d similar projects", len(projects))
    cores = list(dict.fromkeys(p.get("core_project_num") for p in projects if p.get("core_project_num")))
    records = fetch_records(cores, api_client) if cores else {}
    log.info("Found %d of %d similar grants in the RePORTER API", len(records), len(cores))

    fy_now = current_fy(today)
    first_fy = fy_now - int(recent_fy) + 1
    codes = {c.strip().upper() for c in activity_codes or [] if c.strip()}
    grants, seen = [], set()
    for rank, p in enumerate(projects, 1):
        core = p.get("core_project_num")
        if not core or core in seen:
            continue
        seen.add(core)
        if core in records:
            g = summarise_grant(core, records[core])
        else:  # not in the API (rare): keep Matchmaker's own fields
            g = {"core_project_num": core, "project_num": p.get("full_project_num"), "appl_id": p.get("appl_id"),
                 "title": p.get("project_title"), "abstract": "", "activity_code": p.get("activity_code"),
                 "institute": p.get("admin_icd_long_abbr"), "organization": p.get("org_name"), "pis": [],
                 "first_fy": p.get("fiscal_year"), "latest_fy": p.get("fiscal_year"), "project_end_date": None,
                 "is_active": p.get("is_active") == "Y", "review": None}
        g["rank"] = len(grants) + 1
        g["matchmaker_rank"] = rank
        g["match_score"] = p.get("match_score")
        g["in_api"] = core in records
        g["in_window"] = (g.get("latest_fy") or 0) >= first_fy
        g["in_pool"] = g["in_window"] and (not codes or (g.get("activity_code") or "").upper() in codes)
        grants.append(g)

    pool = [g for g in grants if g["in_pool"]]
    result = {
        "retrieved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "text_chars": len(text),
        "settings": {"limit": limit, "recent_fy": recent_fy, "activity_codes": sorted(codes),
                     "active_only": active_only},
        "window": {"current_fy": fy_now, "first_fy": first_fy, "activity_codes": sorted(codes)},
        "stats": {"matchmaker_projects": len(projects), "grants": len(grants), "in_api": len(records),
                  "in_window": sum(g["in_window"] for g in grants), "in_pool": len(pool),
                  "pool_with_section": sum(1 for g in pool if g.get("review")),
                  "pool_active": sum(1 for g in pool if g.get("is_active"))},
        "grants": grants,
    }
    write_json(result, out / "similar_grants.json")
    write_json({"retrieved_at": result["retrieved_at"], "text": text, "projects": projects},
               out / "matchmaker_projects.json")
    log.info("Similar-grant pool: %d grants funded FY%d-FY%d (%d with a study section)",
             len(pool), first_fy, fy_now, result["stats"]["pool_with_section"])
    return result
