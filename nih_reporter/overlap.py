"""Overlap screen: does the draft aims page duplicate science NIH already funds?

1. Embed the aims (whole text and paragraph-sized chunks, so one overlapping aim
   is not diluted by the rest) and the title + abstract of every similar grant,
   with an Ollama embedding model (nomic-embed-text by default).
2. Similarity of a grant = the highest cosine between its abstract and the whole
   aims or any aims chunk.
3. The ``check_top`` most similar grants, plus any at or above ``cosine_flag``,
   get a side-by-side judgment from the local LLM: none / partial / substantial.
4. Status: PASS (no partial or substantial), WARN (some), or STOP when a verdict
   reaches ``stop_on`` (null = never stop).

This is a self-check before applying, not NIH's official overlap review.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .llm import LLMError, OllamaClient
from .pipeline import write_json

log = logging.getLogger(__name__)

VERDICTS = ("none", "partial", "substantial")
LEVEL = {v: i for i, v in enumerate(VERDICTS)}
DEFAULT_PROMPT = Path(__file__).resolve().parent.parent / "workflow" / "prompts" / "overlap_check.txt"


class OverlapStop(RuntimeError):
    pass


def _sha(*parts: Any) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:20]


def chunks(text: str, min_chars: int = 400, max_chunks: int = 12) -> list[str]:
    """Paragraph-sized pieces of the aims (merged until >= min_chars)."""
    paras = [" ".join(p.split()) for p in re.split(r"\n\s*\n|\n(?=\s*(?:Aim|AIM|Specific Aim)\s*\d)", text)]
    out: list[str] = []
    buf = ""
    for p in (p for p in paras if p):
        buf = f"{buf} {p}".strip()
        if len(buf) >= min_chars:
            out.append(buf)
            buf = ""
    if buf:
        if out and len(buf) < min_chars / 2:
            out[-1] = f"{out[-1]} {buf}"
        else:
            out.append(buf)
    if len(out) > max_chunks:  # merge neighbours until it fits
        size = -(-len(out) // max_chunks)
        out = [" ".join(out[i:i + size]) for i in range(0, len(out), size)]
    return out


def grant_text(g: dict[str, Any]) -> str:
    return f"{g.get('title') or ''}. {g.get('abstract') or ''}".strip()


def _unit(m: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(m, axis=1, keepdims=True)
    return m / np.where(n == 0, 1, n)


class EmbedCache:
    """{sha(model, text): vector} in one JSON file."""

    def __init__(self, path: Path | None):
        self.path = path
        self.data: dict[str, list[float]] = {}
        if path and path.exists():
            self.data = json.loads(path.read_text())

    def embed(self, client: OllamaClient, model: str, texts: list[str]) -> np.ndarray:
        keys = [_sha(model, t) for t in texts]
        todo = [(k, t) for k, t in zip(keys, texts) if k not in self.data]
        todo = list(dict(todo).items())
        if todo:
            log.info("Embedding %d texts with %s", len(todo), model)
            vecs = client.embed([t for _, t in todo], model)
            self.data.update({k: v for (k, _), v in zip(todo, vecs)})
            if self.path:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self.path.write_text(json.dumps(self.data))
        return np.array([self.data[k] for k in keys], dtype=float)


def similarities(aims: str, grants: list[dict[str, Any]], client: OllamaClient, model: str,
                 cache: EmbedCache) -> list[dict[str, Any]]:
    parts = [" ".join(aims.split())] + chunks(aims)
    a = _unit(cache.embed(client, model, parts))
    has = [g for g in grants if (g.get("abstract") or g.get("title"))]
    if not has:
        return []
    m = _unit(cache.embed(client, model, [grant_text(g) for g in has]))
    sims = m @ a.T                       # grants x (whole + chunks)
    out = []
    for g, row in zip(has, sims):
        best = int(np.argmax(row))
        out.append({"core_project_num": g["core_project_num"], "cosine": round(float(row.max()), 4),
                    "cosine_whole": round(float(row[0]), 4),
                    "best_chunk": None if best == 0 else best, "rank": g["rank"]})
    out.sort(key=lambda r: -r["cosine"])
    return out


def judge(client: OllamaClient, system: str, aims: str, g: dict[str, Any]) -> dict[str, Any]:
    user = (f"DRAFT SPECIFIC AIMS:\n{aims.strip()}\n\n"
            f"FUNDED GRANT {g['core_project_num']} ({g.get('activity_code') or ''}, {g.get('institute') or ''}, "
            f"FY{g.get('first_fy')}-FY{g.get('latest_fy')}, PI: {', '.join(g.get('pis') or []) or 'unknown'}, "
            f"{g.get('organization') or ''})\nTitle: {g.get('title') or ''}\n"
            f"Abstract: {g.get('abstract') or '(no abstract in RePORTER)'}")
    try:
        r = client.chat_json(system, user)
    except (LLMError, ValueError) as err:
        log.warning("Overlap check of %s failed: %s", g["core_project_num"], err)
        return {"verdict": "unclear", "explanation": f"model reply could not be read ({err})"}
    v = str(r.get("verdict") or "").strip().lower()
    r["verdict"] = v if v in LEVEL else "unclear"
    for k in ("overlapping_aims", "shared", "different"):
        r[k] = [str(x) for x in (r.get(k) or []) if str(x).strip()][:4] if isinstance(r.get(k), list) else []
    r["explanation"] = str(r.get("explanation") or "")
    r["advice"] = str(r.get("advice") or "")
    return r


def screen(similar: dict[str, Any], aims: str, client: OllamaClient, embed_model: str = "nomic-embed-text",
           check_top: int = 10, cosine_flag: float | None = 0.85, stop_on: str | None = None,
           prompt_path: str | Path | None = None, cache_dir: str | Path | None = None) -> dict[str, Any]:
    if stop_on is not None and stop_on not in ("partial", "substantial"):
        raise ValueError("overlap.stop_on must be null, 'partial' or 'substantial'")
    system = Path(prompt_path or DEFAULT_PROMPT).read_text(encoding="utf-8")
    cache_dir = Path(cache_dir) if cache_dir else None
    grants = [g for g in similar["grants"] if g.get("in_api")]
    by_core = {g["core_project_num"]: g for g in grants}
    sims = similarities(aims, grants, client, embed_model, EmbedCache(cache_dir / "embeddings.json" if cache_dir else None))
    picked = [s for i, s in enumerate(sims) if i < check_top or (cosine_flag is not None and s["cosine"] >= cosine_flag)]
    judged_cache: dict[str, Any] = {}
    jpath = cache_dir / "judgments.json" if cache_dir else None
    if jpath and jpath.exists():
        judged_cache = json.loads(jpath.read_text())
    hits = []
    for s in picked:
        g = by_core[s["core_project_num"]]
        key = _sha(client.content_key(), system, " ".join(aims.split()), grant_text(g))
        if key not in judged_cache:
            judged_cache[key] = judge(client, system, aims, g)
            if jpath:
                write_json(judged_cache, jpath)
        j = judged_cache[key]
        hits.append({**s, "flagged_by_cosine": cosine_flag is not None and s["cosine"] >= cosine_flag,
                     "title": g.get("title"), "appl_id": g.get("appl_id"), "activity_code": g.get("activity_code"),
                     "institute": g.get("institute"), "pis": g.get("pis"), "organization": g.get("organization"),
                     "fy": f"{g.get('first_fy')}-{g.get('latest_fy')}", "is_active": g.get("is_active"), **j})
    worst = max((LEVEL.get(h["verdict"], -1) for h in hits), default=-1)
    if stop_on and worst >= LEVEL[stop_on]:
        status = "STOP"
    elif worst >= LEVEL["partial"]:
        status = "WARN"
    else:
        status = "PASS"
    counts = {v: sum(1 for h in hits if h["verdict"] == v) for v in VERDICTS + ("unclear",)}
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "status": status, "stop_on": stop_on, "counts": counts,
        "settings": {"embed_model": embed_model, "check_top": check_top, "cosine_flag": cosine_flag,
                     "llm": client.settings()},
        "n_compared": len(sims), "aims_chunks": chunks(aims), "hits": hits,
        "similarity": sims,
    }


def write_report(result: dict[str, Any], out_dir: str | Path) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_json(result, out / "overlap.json")
    c = result["counts"]
    s = result["settings"]
    lines = ["# Overlap screen", "",
             f"**Status: {result['status']}**: {c['substantial']} substantial, {c['partial']} partial, "
             f"{c['none']} none" + (f", {c['unclear']} unclear" if c["unclear"] else "")
             + f" among the {len(result['hits'])} most similar funded grants checked side by side.", "",
             f"- Compared with {result['n_compared']} similar grants by embedding ({s['embed_model']}); the top "
             f"{s['check_top']}" + (f" and any with cosine ≥ {s['cosine_flag']}" if s["cosine_flag"] is not None else "")
             + f" were read by {s['llm']['model']}.",
             "- Stop rule: " + (f"stop when a verdict is {result['stop_on']} or worse" if result["stop_on"]
                                else "warn only (`study_section.overlap.stop_on: null`)"),
             "- This is a self-check before applying, not NIH's official overlap review. Read the flagged "
             "grants yourself.", ""]
    order = sorted(result["hits"], key=lambda h: (-LEVEL.get(h["verdict"], -1), -h["cosine"]))
    lines += ["| Verdict | Cosine | Grant | Title | PI | Active |", "|---|---:|---|---|---|:---:|"]
    for h in order:
        link = (f"[{h['core_project_num']}](https://reporter.nih.gov/project-details/{h['appl_id']})"
                if h.get("appl_id") else h["core_project_num"])
        lines.append(f"| {h['verdict']} | {h['cosine']:.3f} | {link} | {(h.get('title') or '')[:80]} | "
                     f"{', '.join(h.get('pis') or [])[:40]} | {'✓' if h.get('is_active') else ''} |")
    for h in order:
        if h["verdict"] in ("partial", "substantial", "unclear"):
            lines += ["", f"## {h['verdict'].title()}: {h['core_project_num']}, {h.get('title') or ''}", "",
                      f"{h.get('activity_code') or ''} · {h.get('institute') or ''} · FY{h['fy']} · "
                      f"{', '.join(h.get('pis') or [])} · {h.get('organization') or ''}", "",
                      h.get("explanation") or ""]
            if h.get("overlapping_aims"):
                lines.append(f"\n- **Overlapping aims:** {', '.join(h['overlapping_aims'])}")
            if h.get("shared"):
                lines.append("- **Shared:** " + "; ".join(h["shared"]))
            if h.get("different"):
                lines.append("- **Different:** " + "; ".join(h["different"]))
            if h.get("advice"):
                lines.append(f"- **To stand apart:** {h['advice']}")
    (out / "overlap_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def check_gate(overlap_json: str | Path | None) -> dict[str, Any] | None:
    """Raise OverlapStop if the overlap screen said STOP; return the result otherwise."""
    if not overlap_json or not Path(overlap_json).exists():
        return None
    res = json.loads(Path(overlap_json).read_text())
    if res.get("status") == "STOP":
        bad = [h["core_project_num"] for h in res["hits"] if LEVEL.get(h["verdict"], -1) >= LEVEL[res["stop_on"]]]
        raise OverlapStop(f"Overlap screen: {', '.join(bad)} judged {res['stop_on']} or worse overlap. Read "
                          f"{Path(overlap_json).with_name('overlap_report.md')}; to continue anyway set "
                          "study_section.overlap.stop_on: null (or a higher level).")
    return res
