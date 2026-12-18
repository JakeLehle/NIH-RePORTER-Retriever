"""Study-section members -> RePORTER PI profiles -> their grants and papers.

Resolution (roster name + institution -> one RePORTER ``profile_id``):

1. Search RePORTER for grants of PIs with that last and first name in the last
   ``resolve_fiscal_years`` (10) fiscal years.
2. Every PI on those records with a matching last name and a compatible first name is a
   candidate profile; each candidate's score is how well its organisations match the
   roster institution (0-1), +0.1 when the middle initial agrees, -0.3 when it conflicts.
3. One candidate: **high** confidence if its organisation matches (>= 0.6), otherwise
   **medium** (people move; the roster has the current institution). Several: the best
   one is **high** if it matches and leads by >= 0.2, **medium** if it only leads by
   >= 0.2, else **low** (ambiguous: excluded until fixed with ``members.overrides``).

A compound surname that finds nobody ("DAVIS ARMSTRONG") is retried with its parts; a
match found that way is at most **medium** confidence.

Members without NIH grants as PI (e.g. industry or overseas reviewers) are kept, with
papers only. ``members.overrides`` maps "LAST, FIRST" to a profile id, or to null to
leave someone out.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import logging
import re
import time
import unicodedata
from collections import Counter
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from .landscape import build_grant_file
from .pipeline import fetch_query, write_json, write_spec
from .queries import QuerySpec
from .similar import current_fy

log = logging.getLogger(__name__)

RESOLVE_FIELDS = ["ApplId", "CoreProjectNum", "FiscalYear", "PrincipalInvestigators", "Organization"]
ABBR = {"UNIV": "UNIVERSITY", "HOSP": "HOSPITAL", "CTR": "CENTER", "CNTR": "CENTER", "INST": "INSTITUTE",
        "MED": "MEDICAL", "SCH": "SCHOOL", "HLTH": "HEALTH", "SCI": "SCIENCES", "SCIS": "SCIENCES",
        "SCIENCE": "SCIENCES", "COLL": "COLLEGE", "RES": "RESEARCH", "FDN": "FOUNDATION", "CHILDRENS": "CHILDREN",
        "CHILDREN'S": "CHILDREN", "ST": "SAINT", "MT": "MOUNT", "LAB": "LABORATORY", "LABS": "LABORATORY",
        "LABORATORIES": "LABORATORY", "NATL": "NATIONAL", "DEPT": "DEPARTMENT", "TECH": "TECHNOLOGY",
        "TECHNOL": "TECHNOLOGY", "HOSPITALS": "HOSPITAL", "CENTRE": "CENTER"}
# bump when matching or paper selection changes, so cached reviewers are redone
LOGIC_VERSION = 2
STOP = {"THE", "OF", "AT", "AND", "&", "IN", "FOR", "A", "INC", "LLC"}
# words that say what kind of place it is, not which one
GENERIC = {"UNIVERSITY", "COLLEGE", "SCHOOL", "MEDICINE", "MEDICAL", "CENTER", "INSTITUTE", "HOSPITAL", "HEALTH",
           "SCIENCES", "DEPARTMENT", "RESEARCH", "LABORATORY", "FOUNDATION", "NATIONAL", "SYSTEM", "CLINIC",
           "CAMPUS", "DIVISION", "GRADUATE", "CHILDREN"}


def _ascii(s: str) -> str:
    return unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode()


def norm_last(s: str) -> str:
    return re.sub(r"[^A-Z]", "", _ascii(s).upper())


def org_tokens(name: str | None) -> list[str]:
    words = re.sub(r"[^A-Z0-9' ]+", " ", _ascii(name or "").upper().replace("&", " AND ")).split()
    return [ABBR.get(w, w).replace("'", "") for w in words if w not in STOP]


def org_similarity(a: str | None, b: str | None) -> float:
    """0-1: how likely two organisation names are the same place."""
    ta, tb = set(org_tokens(a)), set(org_tokens(b))
    if not ta or not tb:
        return 0.0
    sa, sb = "".join(sorted(ta)), "".join(sorted(tb))
    ratio = difflib.SequenceMatcher(None, sa, sb).ratio()
    da, db = ta - GENERIC, tb - GENERIC
    if da and db and not da & db:  # "UNIVERSITY OF X" vs "Y UNIVERSITY": different places
        return round(ratio, 3) if ratio >= 0.9 else 0.0
    inter = len(ta & tb)
    jac = inter / len(ta | tb)
    cont = inter / min(len(ta), len(tb)) * 0.8 if min(len(ta), len(tb)) >= 2 else 0.0
    return round(max(jac, cont, ratio if ratio >= 0.9 else 0.0), 3)


def first_compatible(a: str, b: str) -> bool:
    a, b = norm_last(a), norm_last(b)
    if not a or not b:
        return False
    if a == b:
        return True
    if len(a) == 1 or len(b) == 1:
        return a[0] == b[0]
    return len(min(a, b, key=len)) >= 3 and (a.startswith(b) or b.startswith(a))


def override_key(m: dict[str, Any]) -> str:
    return f"{m['last']}, {m['first']}".upper()


def compound_parts(last: str) -> list[str]:
    """Other ways a two-part surname is filed: 'DAVIS ARMSTRONG' -> DAVIS-ARMSTRONG, DAVIS, ARMSTRONG."""
    parts = [p for p in re.split(r"[\s\-]+", last or "") if p]
    if len(parts) < 2:
        return []
    # particles such as LO, DE, LA are not surnames on their own
    out = ["-".join(parts) if " " in last else " ".join(parts), *(p for p in parts if len(p) > 2)]
    return [v for v in dict.fromkeys(out) if v != last]


def surname_variants(m: dict[str, Any]) -> list[str]:
    """Compound-surname parts, then full middle names used as surnames
    ('FONSECA, CLAUDIA CARVALHO' publishes as Carvalho)."""
    middles = [w for w in (m.get("middle") or "").split() if len(w.strip(".")) > 2]
    return [v for v in dict.fromkeys(compound_parts(m["last"]) + middles) if v != m["last"]]


# ------------------------------------------------------------------ resolution

def find_candidates(member: dict[str, Any], api_client, fy_from: int, fy_to: int,
                    last: str | None = None) -> dict[int, dict[str, Any]]:
    last = last or member["last"]
    crit = {"pi_names": [{"last_name": last, "first_name": member["first"]}],
            "fiscal_years": list(range(fy_from, fy_to + 1))}
    res = api_client.search(crit, include_fields=RESOLVE_FIELDS)
    cands: dict[int, dict[str, Any]] = {}
    for rec in res["results"]:
        org = (rec.get("organization") or {}).get("org_name")
        for pi in rec.get("principal_investigators") or []:
            pid = pi.get("profile_id")
            if not pid or norm_last(pi.get("last_name")) != norm_last(last):
                continue
            if not first_compatible(pi.get("first_name") or "", member["first"]):
                continue
            c = cands.setdefault(pid, {"profile_id": pid, "full_name": pi.get("full_name"),
                                       "middle_name": pi.get("middle_name") or "", "orgs": Counter(),
                                       "latest_fy": 0, "n_records": 0, "latest_org": None})
            c["orgs"][org] += 1
            c["n_records"] += 1
            fy = rec.get("fiscal_year") or 0
            if fy >= c["latest_fy"]:
                c["latest_fy"], c["latest_org"] = fy, org
    return cands


def resolve(member: dict[str, Any], cands: dict[int, dict[str, Any]],
            overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Pick the member's RePORTER profile (see module docstring)."""
    key = override_key(member)
    ov = {str(k).upper().strip(): v for k, v in (overrides or {}).items()}
    scored = []
    for c in cands.values():
        sims = sorted(((org_similarity(member.get("institution"), o), o) for o in c["orgs"] if o), reverse=True)
        org, best_org = sims[0] if sims else (0.0, None)
        mi, ci = (member.get("middle") or "")[:1].upper(), (c["middle_name"] or "")[:1].upper()
        bonus = 0.1 if mi and ci and mi == ci else (-0.3 if mi and ci and mi != ci else 0.0)
        scored.append({"profile_id": c["profile_id"], "full_name": c["full_name"], "org_score": org,
                       "score": round(org + bonus, 3), "matched_org": best_org if org >= 0.6 else None,
                       "latest_org": c["latest_org"], "latest_fy": c["latest_fy"],
                       "orgs": [o for o, _ in c["orgs"].most_common(4)], "n_records": c["n_records"]})
    scored.sort(key=lambda c: (-c["score"], -c["latest_fy"]))
    base = {"candidates": scored[:5]}
    if key in ov:
        if ov[key] is None:
            return {**base, "status": "excluded", "profile_id": None, "confidence": None,
                    "reason": "left out by members.overrides"}
        return {**base, "status": "override", "profile_id": int(ov[key]), "confidence": "high",
                "reason": "set by members.overrides"}
    if not scored:
        return {**base, "status": "not_found", "profile_id": None, "confidence": None,
                "reason": "no NIH grants as PI under this name in the period searched"}
    best = scored[0]
    gap = best["score"] - (scored[1]["score"] if len(scored) > 1 else 0.0)
    if len(scored) == 1:
        conf = "high" if best["score"] >= 0.6 else ("low" if best["score"] < 0 else "medium")
        why = ("only profile with this name; " + (f"organisation matches ({best['matched_org']})"
               if best["matched_org"] else f"organisation differs (latest: {best['latest_org']})"))
    elif best["score"] >= 0.6 and gap >= 0.2:
        conf, why = "high", f"{len(scored)} profiles with this name; organisation matches {best['matched_org']}"
    elif gap >= 0.2:
        conf, why = "medium", f"{len(scored)} profiles with this name; best organisation match {best['latest_org']}"
    else:
        conf, why = "low", f"{len(scored)} profiles with this name and no clear organisation match"
    if conf == "low":
        return {**base, "status": "ambiguous", "profile_id": None, "confidence": conf,
                "reason": why + f"; set members.overrides['{key}'] to the right profile id"}
    return {**base, "status": "matched", "profile_id": best["profile_id"], "confidence": conf, "reason": why}


# ------------------------------------------------------------------ grants

def member_grants(member: dict[str, Any], profile_id: int | None, out_dir: Path, grant_path: Path,
                  fy_from: int, fy_to: int, api_cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Grants with the member as PI in FY fy_from..fy_to -> a standard grant file."""
    spec = QuerySpec(query_id=member["key"], query_type="reviewer", value=member["name"], label=member["name"],
                     group=",".join(s["section"] for s in member.get("sections", [])),
                     criteria={"pi_profile_ids": [int(profile_id)] if profile_id else [],
                               "fiscal_years": list(range(fy_from, fy_to + 1))},
                     complete_grants=True)
    spec_path, raw_path = out_dir / "query.json", out_dir / "raw.json"
    write_spec(spec, spec_path)
    if profile_id:
        fetch_query(spec_path, raw_path, api_cfg)
    else:  # no NIH profile: an empty portfolio keeps the downstream steps uniform
        write_json({"query": spec.to_dict(), "retrieved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "total": 0, "results": [], "search_records": 0, "grant_lookup_records": 0}, raw_path)
    return build_grant_file(raw_path, grant_path)


# ------------------------------------------------------------------ one member

def _digest(*parts: Any) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:16]


def process_member(member: dict[str, Any], ss: dict[str, Any], out_root: str | Path, api_client=None,
                   eutils=None, api_cfg: dict[str, Any] | None = None, today: date | None = None,
                   force: bool = False) -> dict[str, Any]:
    """Resolve one member, pull their grants and papers.

    Writes ``members/<key>/member.json`` + ``pubs.json`` and ``grants/<key>.json`` under
    out_root (the study_section folder). Reuses a result younger than
    ``members.cache_days`` with the same inputs, unless ``force``."""
    from . import pubmed
    from .api import ReporterClient

    mcfg = ss["members"]
    out_root = Path(out_root)
    mdir = out_root / "members" / member["key"]
    grant_path = out_root / "grants" / f"{member['key']}.json"
    rec_path = mdir / "member.json"
    inputs = _digest(LOGIC_VERSION, {k: member.get(k) for k in ("key", "last", "first", "middle", "institution")},
                     {k: mcfg.get(k) for k in ("fiscal_years", "resolve_fiscal_years", "pub_years", "max_pubs")},
                     mcfg.get("overrides", {}).get(override_key(member), "unset"))
    if not force and rec_path.exists() and grant_path.exists() and (mdir / "pubs.json").exists():
        old = json.loads(rec_path.read_text())
        age = (time.time() - old.get("epoch", 0)) / 86400
        if old.get("inputs") == inputs and age < float(mcfg.get("cache_days", 30)):
            old["sections"] = member.get("sections", old.get("sections"))
            write_json(old, rec_path)
            return old

    api_client = api_client or ReporterClient(
        min_interval=float((api_cfg or {}).get("min_seconds_between_requests", 1.0)))
    fy = current_fy(today)
    rfy = int(mcfg.get("resolve_fiscal_years", 10))
    gfy = int(mcfg.get("fiscal_years", 5))
    cands = find_candidates(member, api_client, fy - rfy + 1, fy)
    found_as = None
    for alt in ([] if cands else compound_parts(member["last"])):  # 'DAVIS ARMSTRONG' filed as DAVIS
        cands = find_candidates(member, api_client, fy - rfy + 1, fy, last=alt)
        if cands:
            found_as = alt
            break
    res = resolve(member, cands, mcfg.get("overrides"))
    if found_as and res["status"] == "matched":
        res["confidence"] = "medium" if res["confidence"] == "high" else res["confidence"]
        res["reason"] += f"; found under the surname {found_as}"
    pid = res["profile_id"] if res["status"] in ("matched", "override") else None
    mdir.mkdir(parents=True, exist_ok=True)
    gdoc = member_grants(member, pid, mdir, grant_path, fy - gfy + 1, fy, api_cfg)
    cores = [g["core_project_num"] for g in gdoc["grants"] if g.get("core_project_num")]
    orgs = sorted({g["organization"]["name"] for g in gdoc["grants"] if (g.get("organization") or {}).get("name")})
    if res["status"] == "excluded":
        pubs = {"papers": [], "counts": {}, "note": "left out by members.overrides"}
    else:
        eutils = eutils or pubmed.EUtils.from_config(ss.get("ncbi"))
        pubs = pubmed.member_papers(member, cores, orgs, eutils, years=int(mcfg.get("pub_years", 5)),
                                    max_pubs=int(mcfg.get("max_pubs", 40)), api_client=api_client, today=today)
    write_json(pubs, mdir / "pubs.json")
    rec = {**member, "resolution": res, "profile_id": pid,
           "grants": {"n": len(gdoc["grants"]), "fiscal_years": [fy - gfy + 1, fy], "core_project_nums": cores,
                      "organizations": orgs, "activity_codes": gdoc["overview"]["activity_codes"],
                      "total_award_latest_fy": gdoc["overview"]["total_award_latest_fy"]},
           "papers": {"n": len(pubs["papers"]), **pubs.get("counts", {})},
           "inputs": inputs, "epoch": time.time(),
           "retrieved_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    write_json(rec, rec_path)
    log.info("%s: %s (%s), %d grants, %d papers", member["name"], res["status"], res.get("confidence"),
             rec["grants"]["n"], rec["papers"]["n"])
    return rec


# ------------------------------------------------------------------ report

def write_members_report(records: list[dict[str, Any]], out_dir: str | Path) -> dict[str, Any]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for r in records:
        res = r["resolution"]
        rows.append({"key": r["key"], "name": r["name"], "institution": r.get("institution"),
                     "sections": "; ".join(f"{s['section']} ({s['role']})" for s in r.get("sections", [])),
                     "status": res["status"], "confidence": res.get("confidence"), "profile_id": r.get("profile_id"),
                     "n_grants": r["grants"]["n"], "n_papers": r["papers"]["n"], "reason": res.get("reason"),
                     "candidates": "; ".join(f"{c['profile_id']} {c['latest_org']} ({c['score']})"
                                             for c in res.get("candidates", [])[:3])})
    df = pd.DataFrame(rows)
    df.to_csv(out / "members.tsv", sep="\t", index=False)
    bad = df[df["status"].isin(["ambiguous", "not_found"])] if len(df) else df
    bad.to_csv(out / "unresolved.csv", index=False)
    counts = Counter(df["status"]) if len(df) else Counter()
    lines = ["# Study-section members", "",
             f"- **People:** {len(df)}; matched to a RePORTER profile: "
             f"{counts['matched'] + counts['override']} (high confidence "
             f"{int((df['confidence'] == 'high').sum()) if len(df) else 0}); no NIH grants as PI: "
             f"{counts['not_found']}; ambiguous: {counts['ambiguous']}; left out: {counts['excluded']}",
             f"- **Grants (as PI, recent fiscal years):** {int(df['n_grants'].sum()) if len(df) else 0}; "
             f"**papers (last years):** {int(df['n_papers'].sum()) if len(df) else 0}",
             "- Fix a wrong or ambiguous match in the config: `study_section.members.overrides: "
             "{\"LAST, FIRST\": <profile_id>}` (or `null` to leave someone out). Candidates are in "
             "`unresolved.csv` and `members.tsv`.", "",
             "| Member | Sections | Match | Grants | Papers | Institution |", "|---|---|---|---:|---:|---|"]
    for r in rows:
        match = r["status"] + (f" ({r['confidence']})" if r["confidence"] and r["status"] == "matched" else "")
        if r["profile_id"]:
            match += f" · profile {r['profile_id']}"
        lines.append(f"| {r['name']} | {r['sections']} | {match} | {r['n_grants']} | {r['n_papers']} | "
                     f"{r['institution'] or ''} |")
    (out / "members.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"n": len(df), "status": dict(counts)}
