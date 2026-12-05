"""Phase 2: summarise a checked grant file with a local LLM (Ollama).

Two steps, so portfolios of any size fit a local model's context window:

1. Grant digests - for each grant, extract the research question, aims,
   approach, methods, model systems, area and outputs (JSON). Cached per grant
   under ``cache_dir``, keyed on the model, prompt and grant text, so reruns
   after a data refresh only process new or changed grants.
2. Portfolio synthesis - all digests (plus exact counts from the grant file)
   go to the model in one call, which writes the landscape report: overview,
   themes, approaches, patterns, gaps and opportunities. If the digests are
   too long for one call they are split into parts, each part is summarised,
   and the part notes are combined in a final call.

Prompts live in workflow/prompts/*.txt and can be edited or replaced via the
config. A template has a "=== SYSTEM ===" and a "=== USER ===" section and
{{PLACEHOLDER}} fields.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from .landscape import _sha256
from .llm import LLMError, OllamaClient
from .pipeline import read_json, write_json

log = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PROMPTS = {
    "grant_extraction": REPO_ROOT / "workflow" / "prompts" / "grant_extraction.txt",
    "partial_synthesis": REPO_ROOT / "workflow" / "prompts" / "partial_synthesis.txt",
    "portfolio_synthesis": REPO_ROOT / "workflow" / "prompts" / "portfolio_synthesis.txt",
}
GRANT_ID_RE = re.compile(r"\b[A-Z][A-Z0-9]{2}[A-Z]{2}\d{6}\b")
DIGEST_KEYS = ["research_question", "specific_aims", "approach", "methods_and_technologies",
               "model_systems", "research_area", "outputs", "keywords"]


# ---------------------------------------------------------------- prompts

class Prompt:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        text = self.path.read_text(encoding="utf-8")
        if "=== USER ===" not in text:
            raise ValueError(f"{path}: prompt needs '=== SYSTEM ===' and '=== USER ===' sections")
        system, user = text.split("=== USER ===", 1)
        self.system = system.replace("=== SYSTEM ===", "").strip()
        self.user = user.strip()
        self.digest = hashlib.sha256(text.encode()).hexdigest()[:16]

    def render(self, **fields: Any) -> tuple[str, str]:
        user = self.user
        for key, value in fields.items():
            user = user.replace("{{" + key.upper() + "}}", "" if value is None else str(value))
        return self.system, user


def load_prompts(cfg: dict[str, Any]) -> dict[str, Prompt]:
    paths = {**DEFAULT_PROMPTS, **{k: Path(v) for k, v in (cfg.get("prompts") or {}).items() if v}}
    resolved = {}
    for name, path in paths.items():
        if not path.is_absolute() and not path.exists() and (REPO_ROOT / path).exists():
            path = REPO_ROOT / path  # relative to the repository rather than the cwd
        resolved[name] = Prompt(path)
    return resolved


# ---------------------------------------------------------------- step 1: digests

def _pi(grant: dict[str, Any]) -> str:
    pis = grant.get("principal_investigators") or []
    return "; ".join(p["name"] for p in pis) or "n/a"


def grant_digest(client: OllamaClient, prompt: Prompt, grant: dict[str, Any],
                 cache_dir: Path | None, stats: dict[str, Any] | None = None) -> dict[str, Any]:
    """Digest one grant (or return the cached digest).

    The cache key covers only what changes the content: model, temperature,
    seed, the prompt and the grant text (``client.content_key()``). Speed
    settings - context size, thinking, output cap, parallelism - are not part
    of it. If ``stats`` is given, records "cached" (bool) and "seconds".
    """
    fields = {
        "grant_id": grant["core_project_num"],
        "title": grant["title"],
        "activity_code": grant["activity_code"],
        "institute": (grant.get("institute") or {}).get("abbreviation"),
        "pi": _pi(grant),
        "organization": (grant.get("organization") or {}).get("name"),
        "start": grant["dates"].get("project_start"),
        "end": grant["dates"].get("project_end"),
        "abstract": grant.get("abstract") or "(no abstract available)",
        "phr": grant.get("public_health_relevance") or "(none)",
    }
    key = hashlib.sha256(json.dumps(
        [client.content_key(), prompt.digest, fields], sort_keys=True).encode()).hexdigest()
    if stats is not None:
        stats.update(cached=False, seconds=0.0)

    cache_file = cache_dir / f"{grant['core_project_num']}.json" if cache_dir else None
    if cache_file and cache_file.exists():
        cached = read_json(cache_file)
        if cached.get("cache_key") == key:
            if stats is not None:
                stats["cached"] = True
            return cached["digest"]

    started = time.monotonic()
    if not grant.get("abstract"):
        digest = {k: "" if k in ("research_question", "approach") else [] for k in DIGEST_KEYS}
        digest["research_question"] = "(no abstract available - see title)"
    else:
        system, user = prompt.render(**fields)
        raw = client.chat_json(system, user, digest=True)
        digest = {k: raw.get(k, "" if k in ("research_question", "approach") else []) for k in DIGEST_KEYS}
    if stats is not None:
        stats["seconds"] = round(time.monotonic() - started, 2)
    if cache_file:
        write_json({"cache_key": key, "model": client.model, "digest": digest}, cache_file)
    return digest


def _as_list(v: Any) -> list[str]:
    if isinstance(v, list):
        return [str(x) for x in v if x]
    return [str(v)] if v else []


def digest_text(grant: dict[str, Any], digest: dict[str, Any]) -> str:
    """Compact text block for one grant, used as synthesis input."""
    lines = [
        f"[{grant['core_project_num']}] {grant['title']}",
        f"  {grant['activity_code']} | PI: {_pi(grant)} | {(grant.get('organization') or {}).get('name')} | "
        f"{grant['dates'].get('project_start')} to {grant['dates'].get('project_end')}",
        f"  Question: {digest.get('research_question', '')}",
    ]
    aims = _as_list(digest.get("specific_aims"))
    if aims:
        lines.append("  Aims: " + " | ".join(aims))
    lines.append(f"  Approach: {digest.get('approach', '')}")
    for label, key in [("Methods", "methods_and_technologies"), ("Model systems", "model_systems"),
                       ("Area", "research_area"), ("Outputs", "outputs")]:
        vals = _as_list(digest.get(key))
        if vals:
            lines.append(f"  {label}: {'; '.join(vals)}")
    return "\n".join(lines)


# ---------------------------------------------------------------- step 2: synthesis

def synthesis_cache_key(client: OllamaClient, prompts: dict[str, Prompt], doc: dict[str, Any],
                        blocks: list[str], max_chars: int) -> str:
    """Everything the synthesis depends on except the retrieval date: model settings,
    prompts, the grant digests (in order) and the portfolio facts. A refresh where none of
    these changed reuses the previous synthesis instead of calling the model."""
    ov = {k: v for k, v in doc["overview"].items()}
    s = doc["search"]
    payload = [client.content_key(), prompts["partial_synthesis"].digest, prompts["portfolio_synthesis"].digest,
               max_chars, s.get("label"), s.get("searched_for"), s.get("query_type"), ov, blocks]
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


def content_sha(summary: dict[str, Any]) -> str:
    """Fingerprint of a summary's content (synthesis, digests, facts), ignoring run
    metadata such as timestamps and timings."""
    payload = [summary.get("synthesis_markdown"), summary.get("grant_digests"), summary.get("overview")]
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


def overview_text(doc: dict[str, Any]) -> str:
    ov = doc["overview"]
    s = doc["search"]

    def top(d: dict[str, int], n: int = 12) -> str:
        return "; ".join(f"{k} ({v})" for k, v in list(d.items())[:n]) or "n/a"

    lines = [
        f"- Search: {s['query_type']} = {s['searched_for']} (retrieved {s.get('retrieved_at')})",
        f"- Active grants: {ov['n_grants']}",
        f"- Total award, latest fiscal year: ${ov['total_award_latest_fy']:,.0f}",
        f"- Activity codes: {top(ov['activity_codes'])}",
        f"- Institutes: {top(ov['institutes'])}",
        f"- Program officers: {top(ov['program_officers'])}",
        f"- Funding opportunities: {top(ov['funding_opportunities'])}",
        f"- Project end years: {top(ov['project_end_years'])}",
        f"- Top organizations: {top(ov['organizations'], 8)}",
        f"- NIH spending categories: {top(ov['spending_categories'])}",
    ]
    return "\n".join(lines)


def chunk_blocks(blocks: list[str], max_chars: int) -> list[list[str]]:
    chunks: list[list[str]] = [[]]
    size = 0
    for b in blocks:
        if chunks[-1] and size + len(b) > max_chars:
            chunks.append([])
            size = 0
        chunks[-1].append(b)
        size += len(b) + 2
    return [c for c in chunks if c]


def synthesize(client: OllamaClient, prompts: dict[str, Prompt], doc: dict[str, Any],
               blocks: list[str], max_chars: int) -> tuple[str, int]:
    name = doc["search"].get("label") or doc["search"]["searched_for"]
    ptype = doc["search"]["query_type"].replace("_", " ")
    chunks = chunk_blocks(blocks, max_chars)
    if len(chunks) == 1:
        heading, material = "GRANT DIGESTS (one per funded grant):", "\n\n".join(blocks)
    else:
        notes = []
        for i, chunk in enumerate(chunks, 1):
            log.info("Synthesis part %d/%d (%d grants)", i, len(chunks), len(chunk))
            system, user = prompts["partial_synthesis"].render(
                portfolio=name, n_grants=len(chunk), part=i, n_parts=len(chunks),
                digests="\n\n".join(chunk))
            notes.append(f"### Notes on part {i} of {len(chunks)}\n\n" + client.chat(system, user))
        heading = "ANALYST NOTES (the portfolio was read in parts; notes cite grant IDs):"
        material = "\n\n".join(notes)
    system, user = prompts["portfolio_synthesis"].render(
        portfolio=name, portfolio_type=ptype, overview=overview_text(doc),
        material_heading=heading, material=material)
    log.info("Final synthesis for %s", name)
    return client.chat(system, user), len(chunks)


# ---------------------------------------------------------------- outputs

def _digest_timing_text(t: dict[str, Any]) -> str:
    if not t.get("digests_run"):
        return "no grants digested"
    return (f"{t['digests_run']} grants digested (median {t['digest_seconds_median']}s, "
            f"p90 {t['digest_seconds_p90']}s, max {t['digest_seconds_max']}s)")


def _md_cell(text: Any) -> str:
    return " ".join(str(text or "").split()).replace("|", "/")


_EMPTY_DIGEST_CELL = "(not stated in abstract)"


def _digest_cell(text: Any) -> str:
    """Appendix cell for a digest field the model extracted.

    Renders a visible placeholder when the digest is empty, so a faithful
    "nothing to extract" (e.g. a thin supplement abstract) is not mistaken
    for a failed lookup that left the cell blank."""
    return _md_cell(text) or _EMPTY_DIGEST_CELL


def render_markdown(doc: dict[str, Any], digests: dict[str, dict[str, Any]], synthesis: str,
                    meta: dict[str, Any], unknown_ids: list[str]) -> str:
    s, ov = doc["search"], doc["overview"]
    lines = [
        f"# Portfolio summary: {s.get('label') or s['searched_for']}",
        "",
        f"- **Search:** {s['query_type']} = {s['searched_for']}",
        f"- **Active grants:** {ov['n_grants']} · **Total award (latest FY):** ${ov['total_award_latest_fy']:,.0f}",
        f"- **Data retrieved:** {s.get('retrieved_at')} · **Summarised:** {meta['generated_at']} "
        f"with `{meta['model']}` (local, via Ollama)",
        f"- **Source:** `{meta['source_file']}`",
    ]
    t = meta.get("timing") or {}
    if t:
        st = meta.get("ollama_settings") or {}
        lines.append(
            f"- **Run:** {_digest_timing_text(t)}, {t['digests_from_cache']} from cache, "
            f"synthesis {'from cache' if t.get('synthesis_from_cache') else str(t['synthesis_wall_seconds']) + 's'}"
            f" · think={st.get('think')}, "
            f"parallel={t['parallel_requests']}")
    lines += [
        "",
        "> Generated by a language model from grant abstracts. Check claims against the cited "
        "grants (links in the table at the end) before relying on them.",
        "",
    ]
    if unknown_ids:
        lines += [f"> ⚠️ The model cited IDs that are not in this portfolio: {', '.join(unknown_ids)}. "
                  "Treat those statements with caution.", ""]
    lines += [synthesis.strip(), "", "---", "", "## Appendix: grant digests", "",
              "| Grant | Title | PI | Ends | Research question | Approach |",
              "|---|---|---|---|---|---|"]
    for g in doc["grants"]:
        d = digests.get(g["core_project_num"], {})
        lines.append(
            f"| [{g['core_project_num']}]({g.get('reporter_url') or ''}) | {_md_cell(g['title'])} | "
            f"{_md_cell(_pi(g))} | {g['dates'].get('project_end')} | "
            f"{_digest_cell(d.get('research_question'))} | {_digest_cell(d.get('approach'))} |")
    return "\n".join(lines) + "\n"


def summarize_portfolio(grant_file: str | Path, out_json: str | Path, out_md: str | Path,
                        cfg: dict[str, Any], cache_dir: str | Path | None = None,
                        manifest: str | Path | None = None,
                        client: OllamaClient | None = None,
                        progress: Callable[[int, int], None] | None = None) -> dict[str, Any]:
    grant_file = Path(grant_file)
    if manifest is not None:
        m = read_json(manifest)
        entry = next((f for f in m["files"] if Path(f["file"]).name == grant_file.name), None)
        if m.get("status") != "ok" or entry is None:
            raise ValueError(f"{grant_file.name} is not listed as checked in {manifest}")
        if entry.get("sha256") != _sha256(grant_file):
            raise ValueError(f"{grant_file.name} changed after it was checked; rerun check_grant_files")

    ollama_cfg = cfg.get("ollama") or {}
    client = client or OllamaClient.from_config(ollama_cfg)
    log.info("Summarising %s with model %s at %s", grant_file.name, client.model, client.base_url)
    client.check()
    prompts = load_prompts(cfg)
    doc = read_json(grant_file)
    grants = doc["grants"]
    cache = Path(cache_dir) / re.sub(r"[^A-Za-z0-9._-]+", "_", client.model) if cache_dir else None

    parallel = max(1, int(cfg.get("parallel_requests", 1)))
    log.info("Settings: think=%s, num_ctx_digest=%s, num_predict_digest=%s, num_ctx=%s, parallel_requests=%d",
             client.think, client.num_ctx_digest, client.num_predict_digest, client.num_ctx, parallel)
    digests: dict[str, dict[str, Any]] = {}
    timings: dict[str, dict[str, Any]] = {}
    done = 0
    lock = threading.Lock()
    digest_started = time.monotonic()

    def run_one(g: dict[str, Any]) -> None:
        nonlocal done
        core = g["core_project_num"]
        st: dict[str, Any] = {}
        try:
            d = grant_digest(client, prompts["grant_extraction"], g, cache, st)
        except (LLMError, ValueError) as err:
            log.warning("Could not digest %s (%s); using title only", core, err)
            d = {"research_question": "(digest failed)", "approach": ""}
            st.setdefault("cached", False)
            st["failed"] = True
        with lock:
            digests[core] = d
            timings[core] = st
            done += 1
            n = done
        log.info("Digest %d/%d: %s (%s)", n, len(grants), core,
                 "cached" if st.get("cached") else f"{st.get('seconds', 0):.1f}s")
        if progress:
            progress(n, len(grants))

    if parallel == 1:
        for g in grants:
            run_one(g)
    else:
        with ThreadPoolExecutor(max_workers=parallel) as pool:
            for fut in [pool.submit(run_one, g) for g in grants]:
                fut.result()
    digest_wall = time.monotonic() - digest_started

    synth_started = time.monotonic()
    synthesis_cached = False
    if grants:
        blocks = [digest_text(g, digests[g["core_project_num"]]) for g in grants]
        max_chars = int(cfg.get("max_chars_per_call", 60000))
        skey = synthesis_cache_key(client, prompts, doc, blocks, max_chars)
        sfile = (Path(cache_dir) / "synthesis" / f"{grant_file.stem}.json") if cache_dir else None
        cached = read_json(sfile) if sfile and sfile.exists() else None
        if cached and cached.get("cache_key") == skey:
            synthesis, n_parts, synthesis_cached = cached["synthesis"], cached["parts"], True
            log.info("Synthesis for %s unchanged (same grants, digests, facts and prompts): from cache",
                     grant_file.stem)
        else:
            synthesis, n_parts = synthesize(client, prompts, doc, blocks, max_chars)
            if sfile:
                write_json({"cache_key": skey, "model": client.model, "synthesis": synthesis, "parts": n_parts},
                           sfile)
    else:
        synthesis, n_parts = "_This search matched no active grants, so there is nothing to summarise._", 0
    synth_wall = time.monotonic() - synth_started

    secs = sorted(t["seconds"] for t in timings.values()
                  if not t.get("cached") and not t.get("failed") and t.get("seconds") is not None)
    timing = {
        "grants": len(grants),
        "digests_from_cache": sum(1 for t in timings.values() if t.get("cached")),
        "digests_run": len(secs),
        "digests_failed": sum(1 for t in timings.values() if t.get("failed")),
        "digest_seconds_median": round(statistics.median(secs), 1) if secs else None,
        "digest_seconds_p90": round(secs[min(len(secs) - 1, int(0.9 * len(secs)))], 1) if secs else None,
        "digest_seconds_max": round(secs[-1], 1) if secs else None,
        "digest_wall_seconds": round(digest_wall, 1),
        "synthesis_wall_seconds": round(synth_wall, 1),
        "synthesis_from_cache": synthesis_cached,
        "parallel_requests": parallel,
    }
    log.info("Timing: %s; %d from cache; digest wall %ss, synthesis %ss", _digest_timing_text(timing),
             timing["digests_from_cache"], timing["digest_wall_seconds"], timing["synthesis_wall_seconds"])

    known = {g["core_project_num"] for g in grants}
    unknown = sorted(set(GRANT_ID_RE.findall(synthesis)) - known)
    meta = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": client.model,
        "ollama_options": client.options,
        "ollama_settings": client.settings(),
        "timing": timing,
        "prompts": {k: str(p.path) for k, p in prompts.items()},
        "source_file": str(grant_file),
        "source_sha256": _sha256(grant_file),
        "synthesis_parts": n_parts,
    }
    result = {
        "schema_version": 1,
        "portfolio": doc["search"],
        "overview": doc["overview"],
        "summary": meta,
        "cited_ids_not_in_portfolio": unknown,
        "synthesis_markdown": synthesis,
        "grant_digests": [
            {"core_project_num": g["core_project_num"], "title": g["title"],
             **digests[g["core_project_num"]]} for g in grants
        ],
    }
    write_json(result, out_json)
    Path(out_md).write_text(render_markdown(doc, digests, synthesis, meta, unknown), encoding="utf-8")
    return result
