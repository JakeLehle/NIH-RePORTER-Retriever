"""Study-section mode: which study section will review these aims?

S1: similar funded grants -> overlap screen -> ranked study sections.
S2: rosters of the selected sections -> members matched to RePORTER profiles -> their
    grants and recent papers.
S3: reviewer summaries (local LLM) -> reviewer flashcards + deck -> reviewer network with
    your aims as a node.
Used by ``nih-reporter studysection`` and by the Snakemake rules in
``workflow/rules/study_section.smk``. Outputs go to ``<output_dir>/study_section/``:

  similar/similar_grants.json, aims_extracted.txt, matchmaker_projects.json
  overlap/overlap.json, overlap_report.md        (needs Ollama)
  sections/sections.json, section_ranking.csv, section_ranking.md, csr_index.json
  rosters/<SECTION>.json, members.json, rosters.md
  members/<rv_key>/member.json, pubs.json; members/members.md, members.tsv, unresolved.csv
  grants/<rv_key>.json                           (standard grant files, as for officers)
  summaries/<rv_key>.json, .md                   (needs Ollama)
  cards/<rv_key>.json, _front.png, _back.png, .pdf; cards/deck.pptx, deck.pdf
  atlas/network.html, atlas/build/*.tsv          (reviewer network; atlas.path to share one)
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
    "reviewers": {"enabled": None, "cards": True, "atlas": True, "max_paper_chars": 18000,
                  "prompt": "workflow/prompts/reviewer_synthesis.txt",
                  "card_prompt": "workflow/prompts/reviewer_flashcard.txt"},
    "atlas": {"path": None, "anchor": True, "anchor_top_k": 5},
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


def atlas_settings(cfg: dict[str, Any] | None, out: Path | None = None) -> dict[str, Any]:
    """Reviewer-network settings: the top-level ``atlas`` block (embedding model, similarity,
    top_k, ...) overridden by ``study_section.atlas``. The store defaults to
    <study_section>/atlas, so reviewers never mix with the officer atlas."""
    cfg = cfg or {}
    ss = settings(cfg)
    base = {k: v for k, v in (cfg.get("atlas") or {}).items() if k not in ("enabled", "path")}
    a = {**base, **{k: v for k, v in ss["atlas"].items() if v is not None}}
    a["embed_model"] = a.get("embed_model") or ss["embed_model"]
    a["path"] = str(ss["atlas"].get("path") or (Path(out) if out else out_dir(cfg)) / "atlas")
    return a


def reviewers_enabled(cfg: dict[str, Any] | None) -> bool:
    """S3 (reviewer summaries, cards, network) needs the local LLM. study_section.reviewers.enabled
    wins; left unset it follows summarize.enabled."""
    cfg = cfg or {}
    v = settings(cfg)["reviewers"].get("enabled")
    if v is None:
        v = (cfg.get("summarize") or {}).get("enabled", True)
    return bool(v)


def card_settings(cfg: dict[str, Any] | None) -> dict[str, Any]:
    cfg = cfg or {}
    ss, cards_cfg = settings(cfg), cfg.get("cards") or {}
    return {"ollama": (cfg.get("summarize") or {}).get("ollama") or {},
            "reviewer_prompt": ss["reviewers"].get("card_prompt"), "image": cards_cfg.get("image"),
            "size": cards_cfg.get("size")}


def run_reviewer_summary(key: str, ss: dict[str, Any], out: Path, cfg: dict[str, Any], client=None) -> dict[str, Any]:
    from .reviewers import summarize_reviewer

    r = ss["reviewers"]
    m = out / "members" / key
    return summarize_reviewer(m / "member.json", out / "grants" / f"{key}.json", m / "pubs.json",
                              out / "summaries" / f"{key}.json", out / "summaries" / f"{key}.md",
                              cfg.get("summarize") or {}, cache_dir=out / "summaries" / "cache", client=client,
                              prompt_path=resolve_prompt(r.get("prompt")),
                              max_paper_chars=int(r.get("max_paper_chars", 18000)))


def run_reviewer_card(key: str, out: Path, cfg: dict[str, Any], client=None) -> dict[str, Any]:
    from .cards import build_card
    from .pipeline import write_json

    card = build_card(out / "summaries" / f"{key}.json", card_settings(cfg), client=client,
                      cache_dir=out / "cards" / "cache")
    write_json(card, out / "cards" / f"{key}.json")
    return card


def run_reviewer_atlas(keys: list[str], out: Path, cfg: dict[str, Any], client=None,
                       aims_text: str | None = None, with_cards: bool = True) -> dict[str, Any]:
    from .atlas import Atlas, build

    a = atlas_settings(cfg, out)
    with Atlas(a["path"]) as store:
        for k in keys:
            card = out / "cards" / f"{k}.json"
            store.add_summary(out / "summaries" / f"{k}.json", a, client, grant_path=out / "grants" / f"{k}.json",
                              card_path=card if with_cards and card.exists() else None,
                              image_manifest=out / "cards" / "images" / "manifest.json",
                              pubs_path=out / "members" / k / "pubs.json")
    anchor = {"label": "Your aims", "text": aims_text,
              "description": "Your Specific Aims, embedded with the same model."} if a.get("anchor") and aims_text else None
    return build(a["path"], a, client, anchor=anchor)


def run_reviewers(roster: dict[str, Any], ss: dict[str, Any], out: Path, cfg: dict[str, Any], client=None,
                  aims_text: str | None = None) -> dict[str, Any]:
    """S3 for every member: summaries, then cards + deck, then the reviewer network."""
    from .cards import make_cards
    from .llm import OllamaClient

    client = client or OllamaClient.from_config((cfg.get("summarize") or {}).get("ollama") or {})
    keys = [m["key"] for m in roster["members"]]
    for k in keys:
        run_reviewer_summary(k, ss, out, cfg, client)
    res: dict[str, Any] = {"summaries": len(keys)}
    r = ss["reviewers"]
    if r.get("cards", True) and keys:
        c = make_cards([out / "summaries" / f"{k}.json" for k in keys], out / "cards", card_settings(cfg),
                       client=client)
        res["cards"] = {"cards": c["cards"], "slides": c.get("slides"),
                        "clamped": sum(1 for f in c["files"] if f.get("clamped"))}
    if r.get("atlas", True) and keys:
        b = run_reviewer_atlas(keys, out, cfg, client, aims_text, with_cards=r.get("cards", True))
        res["atlas"] = {k: b.get(k) for k in ("n_officers", "n_edges", "n_modules", "viewer", "anchor")}
    return res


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
        client=None, api_client=None, llm=None, session=None, eutils=None, reviewers: bool = False) -> dict[str, Any]:
    """Run phases S1 (with ``members``, S2; with ``reviewers`` too, S3) end to end. Raises
    OverlapStop when the overlap gate says STOP (after writing the overlap report)."""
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
        if reviewers and roster["members"]:
            if llm is None:
                from .llm import OllamaClient
                llm = OllamaClient.from_config((cfg.get("summarize") or {}).get("ollama") or {})
            result["reviewers"] = run_reviewers(roster, ss, out, cfg, llm, aims_text=text)
    return result


def load_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text())
