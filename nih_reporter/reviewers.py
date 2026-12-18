"""Study-section reviewer summaries (phase S3).

One summary per study-section member, from three inputs written in S2:
``members/<rv_key>/member.json`` (roster entry + RePORTER match), ``grants/<rv_key>.json``
(their grants as PI) and ``members/<rv_key>/pubs.json`` (their recent papers).

1. Grant digests: the same per-grant extraction and cache as the officer summaries.
2. Papers go straight into the synthesis (title, journal, year, author role and the start of
   the abstract), newest first, with first/senior-author papers kept first when the paper
   budget (``max_paper_chars``) is tight. One synthesis call per reviewer: a per-paper
   digest would cost ~40 model calls per person for little gain over the abstracts.
3. Synthesis (``reviewer_synthesis.txt``): expertise, methods, recent directions, what
   their funding covers, questions they care about, gaps in their own work, and what they
   are likely to ask. Cached by everything it depends on.

The summary JSON has the same core shape as an officer summary (``portfolio``,
``overview``, ``synthesis_markdown``, ``grant_digests``) plus ``reviewer`` and ``papers``,
so the card and atlas code read both.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .landscape import _sha256
from .llm import LLMError, OllamaClient
from .pipeline import read_json, write_json
from .summarize import GRANT_ID_RE, REPO_ROOT, Prompt, _md_cell, digest_text, grant_digest

log = logging.getLogger(__name__)

PROMPTS = REPO_ROOT / "workflow" / "prompts"
DEFAULT_PROMPT = PROMPTS / "reviewer_synthesis.txt"
PMID_RE = re.compile(r"PMID[:\s]*(\d{5,9})")
ROLE_WORD = {"first": "first", "last": "senior", "middle": "middle"}


def _resolve(path: str | Path | None, default: Path) -> Path:
    p = Path(path or default)
    if not p.is_absolute() and not p.exists() and (REPO_ROOT / p).exists():
        p = REPO_ROOT / p
    return p


def role_line(sections: list[dict[str, Any]]) -> str:
    """'GHD standing member (term ends 2028) · GCAT temporary (2 meetings)'."""
    out = []
    for s in sections or []:
        role = s.get("role") or ""
        if role in ("chair", "standing"):
            txt = f"{s['section']} {'chair' if role == 'chair' else 'standing member'}"
            if s.get("term_end"):
                txt += f" (term ends {s['term_end']})"
        else:
            n = s.get("n_meetings") or 0
            txt = f"{s['section']} {role or 'reviewer'}" + (f" ({n} meeting{'s' * (n != 1)})" if n else "")
        out.append(txt)
    return " · ".join(out)


def paper_facts(papers: list[dict[str, Any]]) -> dict[str, Any]:
    years: dict[str, int] = {}
    for p in papers:
        if p.get("year"):
            years[str(p["year"])] = years.get(str(p["year"]), 0) + 1
    return {"n_papers": len(papers), "papers_by_year": dict(sorted(years.items())),
            "n_first_or_senior": sum(1 for p in papers if p.get("role") in ("first", "last")),
            "n_grant_linked": sum(1 for p in papers if p.get("source") == "grant_linked")}


def paper_block(p: dict[str, Any], abstract_chars: int) -> str:
    ab = " ".join((p.get("abstract") or "").split())
    if len(ab) > abstract_chars:
        ab = ab[:abstract_chars].rsplit(" ", 1)[0] + " …"
    head = (f"[PMID {p['pmid']}] {p.get('title') or ''} ({p.get('journal') or 'n/a'}, {p.get('year') or 'n/a'}; "
            f"{ROLE_WORD.get(p.get('role'), p.get('role') or '')} author)")
    return head + (f"\n  {ab}" if ab else "")


def paper_blocks(papers: list[dict[str, Any]], budget: int, min_abstract: int = 250,
                 max_abstract: int = 900) -> list[str]:
    """Papers as text blocks within ``budget`` characters. Abstracts are shortened evenly;
    if even the shortest version does not fit, middle-author papers are dropped first
    (oldest first), then the oldest of the rest. The result is in date order, newest first."""
    keep = list(papers)
    while keep:
        per = (budget - sum(len(paper_block(p, 0)) + 4 for p in keep)) // max(1, len(keep))
        if per >= min_abstract or len(keep) == 1:
            per = max(0, min(max_abstract, per))
            return [paper_block(p, per) for p in keep]
        middle = [p for p in keep if p.get("role") == "middle"]
        keep.remove((middle or keep)[-1])
    return []


def profile_text(rec: dict[str, Any], doc: dict[str, Any], pf: dict[str, Any]) -> str:
    res = rec.get("resolution") or {}
    ov = doc["overview"]
    codes = "; ".join(f"{k} ({v})" for k, v in list((ov.get("activity_codes") or {}).items())[:8])
    fy = (rec.get("grants") or {}).get("fiscal_years") or []
    period = f"FY{fy[0]}-FY{fy[1]}" if len(fy) == 2 else "recent fiscal years"
    lines = [
        f"- Name: {rec.get('name')}; {rec.get('title') or ''} at {rec.get('institution') or 'n/a'}",
        f"- Study sections: {role_line(rec.get('sections') or [])}",
        f"- NIH grants as PI ({period}): {ov.get('n_grants', 0)}" + (f" ({codes})" if codes else ""),
        f"- RePORTER profile match: {res.get('status')} ({res.get('confidence') or 'n/a'})",
        f"- Papers in the last years: {pf['n_papers']} ({pf['n_first_or_senior']} as first or senior author); "
        f"by year: {', '.join(f'{y}: {n}' for y, n in pf['papers_by_year'].items()) or 'none'}",
    ]
    return "\n".join(lines)


def _cache_key(client: OllamaClient, prompt: Prompt, fields: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps([client.content_key(), prompt.digest, fields], sort_keys=True,
                                     default=str).encode()).hexdigest()


def summarize_reviewer(member_json: str | Path, grant_file: str | Path, pubs_json: str | Path,
                       out_json: str | Path, out_md: str | Path, cfg: dict[str, Any],
                       cache_dir: str | Path | None = None, client: OllamaClient | None = None,
                       prompt_path: str | Path | None = None, max_paper_chars: int = 18000) -> dict[str, Any]:
    """Summarise one reviewer. ``cfg`` is the summarize block (ollama settings, prompts)."""
    from .summarize import load_prompts

    rec, doc, pubs = read_json(member_json), read_json(grant_file), read_json(pubs_json)
    papers = pubs.get("papers") or []
    grants = doc["grants"]
    pf = paper_facts(papers)
    key = rec["key"]
    client = client or OllamaClient.from_config(cfg.get("ollama") or {})
    prompt = Prompt(_resolve(prompt_path, DEFAULT_PROMPT))
    cache = Path(cache_dir) if cache_dir else None

    digests: dict[str, dict[str, Any]] = {}
    synthesis, from_cache = "", False
    if grants or papers:
        client.check()
        gprompt = load_prompts(cfg)["grant_extraction"]
        gcache = cache / re.sub(r"[^A-Za-z0-9._-]+", "_", client.model) if cache else None
        for g in grants:
            try:
                digests[g["core_project_num"]] = grant_digest(client, gprompt, g, gcache)
            except (LLMError, ValueError) as err:
                log.warning("Could not digest %s (%s); using title only", g["core_project_num"], err)
                digests[g["core_project_num"]] = {"research_question": "(digest failed)", "approach": ""}
        blocks = [digest_text(g, digests[g["core_project_num"]]) for g in grants]
        fields = {"reviewer": rec.get("name"), "profile": profile_text(rec, doc, pf),
                  "grants": "\n\n".join(blocks) or "(no NIH grants as PI in this period)",
                  "papers": "\n\n".join(paper_blocks(papers, max_paper_chars)) or "(no papers found)"}
        skey = _cache_key(client, prompt, fields)
        sfile = cache / "synthesis" / f"{key}.json" if cache else None
        cached = read_json(sfile) if sfile and sfile.exists() else None
        if cached and cached.get("cache_key") == skey:
            synthesis, from_cache = cached["synthesis"], True
        else:
            system, user = prompt.render(**fields)
            log.info("Reviewer synthesis for %s (%d grants, %d papers)", rec.get("name"), len(grants), len(papers))
            synthesis = client.chat(system, user)
            if sfile:
                write_json({"cache_key": skey, "model": client.model, "synthesis": synthesis}, sfile)
    else:
        synthesis = ("_No NIH grants as PI and no papers were found for this member, so there is nothing to "
                     "summarise. Check the match in members/unresolved.csv._")

    known_g = {g["core_project_num"] for g in grants}
    known_p = {str(p["pmid"]) for p in papers}
    unknown = sorted((set(GRANT_ID_RE.findall(synthesis)) - known_g)
                     | {f"PMID {x}" for x in set(PMID_RE.findall(synthesis)) - known_p})
    portfolio = {**doc["search"], "portfolio_id": key, "query_type": "reviewer", "label": rec.get("name")}
    result = {
        "schema_version": 1,
        "kind": "reviewer",
        "portfolio": portfolio,
        "overview": {**doc["overview"], **pf},
        "reviewer": {k: rec.get(k) for k in ("key", "name", "title", "departments", "institution", "city",
                                             "state", "country", "sections", "profile_id")}
                    | {"role_line": role_line(rec.get("sections") or []),
                       "match": {k: (rec.get("resolution") or {}).get(k) for k in ("status", "confidence", "reason")}},
        "papers": [{k: p.get(k) for k in ("pmid", "title", "journal", "year", "date", "doi", "role", "source",
                                          "author_position", "n_authors")} for p in papers],
        "summary": {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "model": client.model, "prompt": str(prompt.path), "synthesis_from_cache": from_cache,
                    "source_file": str(grant_file), "source_sha256": _sha256(grant_file),
                    "pubs_file": str(pubs_json), "pubs_sha256": _sha256(pubs_json)},
        "cited_ids_not_in_portfolio": unknown,
        "synthesis_markdown": synthesis,
        "grant_digests": [{"core_project_num": g["core_project_num"], "title": g["title"],
                           **digests.get(g["core_project_num"], {})} for g in grants],
    }
    write_json(result, out_json)
    Path(out_md).write_text(render_markdown(result), encoding="utf-8")
    return result


def render_markdown(s: dict[str, Any]) -> str:
    r, ov, meta = s["reviewer"], s["overview"], s["summary"]
    lines = [f"# Reviewer: {r['name']}", "",
             f"- **Institution:** {r.get('title') or ''}{', ' if r.get('title') else ''}{r.get('institution') or 'n/a'}",
             f"- **Study sections:** {r['role_line'] or 'n/a'}",
             f"- **NIH grants as PI (recent fiscal years):** {ov.get('n_grants', 0)} · **papers:** {ov['n_papers']} "
             f"({ov['n_first_or_senior']} first or senior author)",
             f"- **RePORTER match:** {r['match'].get('status')} ({r['match'].get('confidence') or 'n/a'})"
             + (f" · profile {r['profile_id']}" if r.get("profile_id") else ""),
             f"- **Summarised:** {meta['generated_at']} with `{meta['model']}` (local, via Ollama)", "",
             "> Generated by a language model from the member's grant abstracts and paper abstracts, to help you "
             "understand the reviewers' science. NIH policy: do not contact study-section members about an "
             "application.", ""]
    if s["cited_ids_not_in_portfolio"]:
        lines += [f"> ⚠️ The model cited IDs that are not in this member's material: "
                  f"{', '.join(s['cited_ids_not_in_portfolio'])}. Treat those statements with caution.", ""]
    lines += [s["synthesis_markdown"].strip(), "", "---", "", "## Appendix: grants and papers", ""]
    if s["grant_digests"]:
        lines += ["| Grant | Title | Research question |", "|---|---|---|"]
        lines += [f"| {d['core_project_num']} | {_md_cell(d.get('title'))} | {_md_cell(d.get('research_question'))} |"
                  for d in s["grant_digests"]]
        lines.append("")
    if s["papers"]:
        lines += ["| PMID | Year | Role | Title | Journal |", "|---|---|---|---|---|"]
        lines += [f"| [{p['pmid']}](https://pubmed.ncbi.nlm.nih.gov/{p['pmid']}/) | {p.get('year') or ''} | "
                  f"{ROLE_WORD.get(p.get('role'), p.get('role') or '')} | {_md_cell(p.get('title'))} | "
                  f"{_md_cell(p.get('journal'))} |" for p in s["papers"]]
    return "\n".join(lines) + "\n"
