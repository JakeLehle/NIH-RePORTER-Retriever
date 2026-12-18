"""Study-section mode: which study section will review these aims?

S1: similar funded grants -> overlap screen -> ranked study sections.
S2: rosters of the selected sections -> members matched to RePORTER profiles -> their
    grants and recent papers.
Used by ``nih-reporter studysection`` and by the Snakemake rules in
``workflow/rules/study_section.smk``. Outputs go to ``<output_dir>/study_section/``:

  similar/similar_grants.json, aims_extracted.txt, matchmaker_projects.json
  overlap/overlap.json, overlap_report.md        (needs Ollama)
  sections/sections.json, section_ranking.csv, section_ranking.md, csr_index.json
  rosters/<SECTION>.json, members.json, rosters.md
  members/<rv_key>/member.json, pubs.json; members/members.md, members.tsv, unresolved.csv
  grants/<rv_key>.json                           (standard grant files, as for officers)
"""

from __future__ import annotations

import copy
import json
import logging
from pathlib import Path
from typing import Any

from . import overlap as ov
from . import sections as sec
from .similar import find_similar

log = logging.getLogger(__name__)

DEFAULTS: dict[str, Any] = {
    "enabled": False,
    "aims": None,                 # defaults to matchmaker.aims_file
    "output_subdir": "study_section",
    "embed_model": None,          # defaults to atlas.embed_model, then nomic-embed-text
    "similar": {"limit": 500, "recent_fy": 5, "activity_codes": [], "active_only": True},
    "overlap": {"enabled": True, "check_top": 10, "cosine_flag": 0.85, "stop_on": None,
                "prompt": "workflow/prompts/overlap_check.txt"},
    "sections": {"n_sections": 3, "include_sep": False, "pin": [], "exclude": [],
                 "old_review_weight": 0.5, "csr_index_url": sec.CSR_INDEX_URL, "cache_days": 30},
    "roster": {"meetings": 3, "cache_days": 30},
    "members": {"fiscal_years": 5, "resolve_fiscal_years": 10, "pub_years": 5, "max_pubs": 40,
                "overrides": {}, "cache_days": 30},
}


def _merge(base: dict[str, Any], over: dict[str, Any] | None) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        out[k] = _merge(out[k], v) if isinstance(out.get(k), dict) and isinstance(v, dict) else v
    return out


def settings(cfg: dict[str, Any] | None) -> dict[str, Any]:
    """The study_section block of a full config, with defaults filled in."""
    cfg = cfg or {}
    s = _merge(DEFAULTS, cfg.get("study_section"))
    s["aims"] = s.get("aims") or (cfg.get("matchmaker") or {}).get("aims_file")
    s["embed_model"] = s.get("embed_model") or (cfg.get("atlas") or {}).get("embed_model") or "nomic-embed-text"
    s["members"]["overrides"] = s["members"].get("overrides") or {}
    s["ncbi"] = dict(cfg.get("ncbi") or {})
    s["api"] = dict(cfg.get("api") or {})
    return s


def out_dir(cfg: dict[str, Any] | None) -> Path:
    cfg = cfg or {}
    return Path(cfg.get("output_dir", "results")) / settings(cfg)["output_subdir"]


def resolve_prompt(path: str | None) -> Path:
    p = Path(path or ov.DEFAULT_PROMPT)
    if not p.is_absolute() and not p.exists():
        p = Path(__file__).resolve().parent.parent / p
    return p


def run_similar(text: str, ss: dict[str, Any], out: Path, client=None, api_client=None) -> dict[str, Any]:
    s = ss["similar"]
    return find_similar(text, out / "similar", limit=int(s["limit"]), recent_fy=int(s["recent_fy"]),
                        activity_codes=s.get("activity_codes") or [], active_only=bool(s.get("active_only", True)),
                        client=client, api_client=api_client)


def run_overlap(similar: dict[str, Any], text: str, ss: dict[str, Any], out: Path, llm) -> dict[str, Any]:
    o = ss["overlap"]
    res = ov.screen(similar, text, llm, embed_model=ss["embed_model"], check_top=int(o["check_top"]),
                    cosine_flag=o.get("cosine_flag"), stop_on=o.get("stop_on"),
                    prompt_path=resolve_prompt(o.get("prompt")), cache_dir=out / "overlap" / "cache")
    ov.write_report(res, out / "overlap")
    return res


def run_sections(similar: dict[str, Any], ss: dict[str, Any], out: Path,
                 overlap_result: dict[str, Any] | None = None, session=None) -> dict[str, Any]:
    s = ss["sections"]
    index = sec.fetch_csr_index(out / "sections" / "csr_index.json", float(s.get("cache_days", 30)),
                                url=s.get("csr_index_url") or sec.CSR_INDEX_URL, session=session)
    ranking = sec.rank_sections(similar, n_sections=int(s["n_sections"]), include_sep=bool(s["include_sep"]),
                                pin=s.get("pin") or [], exclude=s.get("exclude") or [],
                                old_review_weight=float(s.get("old_review_weight", 0.5)), csr_index=index)
    if overlap_result:
        ranking["overlap_status"] = overlap_result.get("status")
    sec.write_outputs(ranking, out / "sections", overlap_result)
    return ranking


def run_rosters(ranking: dict[str, Any], ss: dict[str, Any], out: Path, session=None) -> dict[str, Any]:
    from .rosters import fetch_rosters

    r = ss["roster"]
    return fetch_rosters(ranking, out / "rosters", meetings=int(r["meetings"]), cache_days=float(r["cache_days"]),
                         session=session)


def run_member(member: dict[str, Any], ss: dict[str, Any], out: Path, api_client=None, eutils=None,
               force: bool = False) -> dict[str, Any]:
    from .members import process_member

    return process_member(member, ss, out, api_client=api_client, eutils=eutils, api_cfg=ss.get("api"),
                          force=force)


def run_members(roster: dict[str, Any], ss: dict[str, Any], out: Path, api_client=None, eutils=None,
                force: bool = False) -> dict[str, Any]:
    from .members import write_members_report

    records = [run_member(m, ss, out, api_client, eutils, force) for m in roster["members"]]
    return write_members_report(records, out / "members")


def members_report(roster_json: str | Path, out: Path) -> dict[str, Any]:
    """members.md / .tsv / unresolved.csv from the member.json files (Snakemake's last S2 step)."""
    from .members import write_members_report

    roster = load_json(roster_json)
    records = [{**load_json(out / "members" / m["key"] / "member.json"), "sections": m.get("sections", [])}
               for m in roster["members"]]
    return write_members_report(records, out / "members")


def run(text: str, cfg: dict[str, Any], out: Path | None = None, overlap: bool = True, members: bool = True,
        client=None, api_client=None, llm=None, session=None, eutils=None) -> dict[str, Any]:
    """Run phases S1 (and, with ``members``, S2) end to end. Raises OverlapStop when the
    overlap gate says STOP (after writing the overlap report)."""
    ss = settings(cfg)
    out = Path(out) if out else out_dir(cfg)
    similar = run_similar(text, ss, out, client, api_client)
    ov_res = None
    if overlap and ss["overlap"].get("enabled", True):
        if llm is None:
            from .llm import OllamaClient
            llm = OllamaClient.from_config((cfg.get("summarize") or {}).get("ollama") or {})
        ov_res = run_overlap(similar, text, ss, out, llm)
        ov.check_gate(out / "overlap" / "overlap.json")
    ranking = run_sections(similar, ss, out, ov_res, session)
    result = {"out_dir": str(out), "similar": similar["stats"], "overlap": ov_res and {
        "status": ov_res["status"], "counts": ov_res["counts"]},
        "selected": ranking["selected"], "top": [
            {k: s[k] for k in ("rank", "key", "name", "kind", "score", "share", "n_grants")}
            for s in ranking["sections"][:10]]}
    if members and ranking["selected"]:
        roster = run_rosters(ranking, ss, out, session)
        result["rosters"] = {"sections": roster["sections"], "skipped": roster["skipped"],
                             "n_members": len(roster["members"])}
        result["members"] = run_members(roster, ss, out, api_client, eutils)
    return result


def load_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text())
