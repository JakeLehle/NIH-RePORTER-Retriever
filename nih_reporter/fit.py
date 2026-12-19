"""Study-section mode, phase S4: how well the aims fit each reviewer and each section.

Steps (each cached on disk, so re-runs only redo what changed):

1. ``split_aims``: the aims page -> individual aims ("Aim 1", ...). Numbered headings are
   used when present; otherwise the local LLM splits the page; otherwise the whole page is
   one aim. The page is also embedded with the reviewer network's model.
2. ``member_fit``: per reviewer, the LLM reads their summary and the aims and gives a class
   (core / adjacent / peripheral / outside), a level per aim, the questions the aims speak
   to, likely critiques and what would excite them. Embedding facts are attached from the
   reviewer network: Spearman of the aims to the reviewer (``anchor_similarity.tsv``) and
   the closest single grant or paper of theirs (cosine).
3. ``section_fit``: scores every reviewer (fit = embedding percentile x ``embed_weight`` +
   class score x the rest; novelty from the LLM and from how far the closest item is),
   then per selected section: aim coverage (an aim is covered when >= 2 members are core
   or adjacent), the share of members in the "adjacent" sweet band, the mean fit of the
   three best-fitting members, and an LLM verdict with text for the PHS Assignment Request
   Form. Writes fit/member_fit.csv|json and fit/section_fit.json|md.

The LLM judgment is advice about expertise, not a prediction of scores.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .llm import LLMError, OllamaClient
from .pipeline import read_json, write_json
from .summarize import Prompt

log = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent
PROMPTS = REPO_ROOT / "workflow" / "prompts"
CLASSES = ("core", "adjacent", "peripheral", "outside")
CLASS_SCORE = {"core": 1.0, "adjacent": 0.8, "peripheral": 0.35, "outside": 0.0}
LEVELS = ("core", "adjacent", "peripheral", "none")
NOVELTY = {"high": 1.0, "medium": 0.5, "low": 0.0}
SECTION_WEIGHTS = {"coverage_share": 0.4, "top3_fit": 0.35, "sweet_share": 0.25}
POLICY = ("NIH policy: do not contact study-section members about an application. Fit here is a "
          "reading of their published expertise, not a prediction of scores or assignments.")
MAX_SUMMARY_CHARS = 6000

_AIM_HEAD = re.compile(r"^\s*(?:\*\*|#+\s*)?(?:specific\s+)?aim\s*(\d+|[ivx]+)\b\s*[:.)\-–—]?\s*(.*)$", re.I)


def _resolve(path: str | Path | None, name: str) -> Path:
    p = Path(path or PROMPTS / name)
    if not p.is_absolute() and not p.exists() and (REPO_ROOT / p).exists():
        p = REPO_ROOT / p
    return p


def _key(*parts: Any) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()


def _cached_json(cache: Path | None, key: str, make):
    if cache and cache.exists():
        c = read_json(cache)
        if c.get("cache_key") == key:
            return c["reply"], True
    reply = make()
    if cache:
        write_json({"cache_key": key, "reply": reply}, cache)
    return reply, False


# ------------------------------------------------------------------ 1. aims

def aims_from_headings(text: str) -> list[dict[str, str]]:
    """'Aim 1: ...' / 'Specific Aim 2.' / '**Aim 3**' headings -> aims, with the text up to
    the next heading. Needs at least two distinct numbered aims."""
    lines = text.splitlines()
    heads = []
    for i, ln in enumerate(lines):
        m = _AIM_HEAD.match(ln.strip().strip("*"))
        if m and len(ln.strip()) < 400:
            heads.append((i, m.group(1).upper(), m.group(2).strip(" *")))
    seen, aims = set(), []
    for j, (i, num, title) in enumerate(heads):
        if num in seen:
            continue
        seen.add(num)
        end = heads[j + 1][0] if j + 1 < len(heads) else len(lines)
        body = " ".join(" ".join(lines[i + 1:end]).split())
        title = title or body[:160]
        aims.append({"id": f"Aim {num}", "title": title[:300], "summary": body[:600]})
    return aims if len(aims) >= 2 else []


def split_aims(text: str, client: OllamaClient | None = None, cfg: dict[str, Any] | None = None,
               out_json: str | Path | None = None, embed_model: str | None = None) -> dict[str, Any]:
    """The aims as a list (+ the page's embedding when ``embed_model`` is given)."""
    cfg = cfg or {}
    text = text.strip()
    aims, method = aims_from_headings(text), "headings"
    if not aims and client is not None:
        prompt = Prompt(_resolve(cfg.get("aims_prompt"), "aims_split.txt"))
        system, user = prompt.render(aims_text=text[:20000])
        try:
            raw = client.chat_json(system, user)
            aims = [{"id": str(a.get("id") or f"Aim {i}"), "title": str(a.get("title") or "")[:300],
                     "summary": str(a.get("summary") or "")[:600]}
                    for i, a in enumerate(raw.get("aims") or [], 1) if isinstance(a, dict)][:6]
            method = "llm"
        except (LLMError, ValueError) as err:
            log.warning("Could not split the aims with the LLM (%s); using the whole page", err)
            aims = []
    if not aims:
        aims, method = [{"id": "Aim 1", "title": "The whole aims page", "summary": text[:600]}], "whole"
    res: dict[str, Any] = {"method": method, "aims": aims, "text": text,
                           "text_sha256": hashlib.sha256(text.encode()).hexdigest()}
    if embed_model and client is not None:
        res["embedding"] = {"model": embed_model, "vector": client.embed([text[:20000]], embed_model)[0]}
    if out_json:
        write_json(res, out_json)
    return res


def aims_text_block(aims: dict[str, Any]) -> str:
    return "\n".join(f"- {a['id']}: {a['title']}" + (f" — {a['summary']}" if a.get("summary") else "")
                     for a in aims["aims"])


# ------------------------------------------------------------------ 2. one reviewer

def closest_item(atlas_path: str | Path | None, po_key: str, vector: list[float] | None,
                 model: str | None) -> dict[str, Any] | None:
    """Cosine of the aims to each of the reviewer's grants/papers in the network store; the closest."""
    if not (atlas_path and vector and model) or not (Path(atlas_path) / "atlas.sqlite").exists():
        return None
    from .atlas import Atlas, _from_blob, _unit

    a = _unit(np.array(vector, dtype=np.float64))
    with Atlas(atlas_path) as store:
        rows = store.con.execute(
            "SELECT g.core_project_num AS id, g.title AS title, gv.vector AS vector FROM officers o "
            "JOIN grants g ON g.version_id = o.latest_version "
            "JOIN grant_vectors gv ON gv.text_sha256 = g.text_sha256 AND gv.model = ? "
            "WHERE o.po_key = ?", (model, po_key)).fetchall()
    if not rows:
        return None
    sims = [(float(a @ _unit(_from_blob(r["vector"]))), r["id"], r["title"]) for r in rows]
    cos, iid, title = max(sims)
    return {"id": iid, "title": title, "cosine": round(cos, 4), "n_items": len(rows)}


def anchor_table(atlas_path: str | Path | None) -> dict[str, dict[str, float]]:
    p = Path(atlas_path) / "build" / "anchor_similarity.tsv" if atlas_path else None
    if not p or not p.exists():
        return {}
    df = pd.read_csv(p, sep="\t")
    return {str(r.key): {"rho": float(r.rho), "cosine": float(r.cosine)} for r in df.itertuples()}


def _aim_key(label: Any) -> str:
    """'Aim 1', 'Aim 1: Map ...', 'Specific Aim I', '1' -> '1' / 'i'; else the lowercased label."""
    t = str(label).strip().lower()
    m = re.search(r"\baim\s*([0-9]+|[ivx]+)\b", t) or re.fullmatch(r"([0-9]+|[ivx]+)[.):]?", t)
    return m.group(1) if m else t


def _norm_reply(raw: dict[str, Any], aim_ids: list[str]) -> dict[str, Any]:
    cls = str(raw.get("class") or "").strip().lower()
    if cls not in CLASSES:
        log.warning("Member fit: class %r is not one of %s; using peripheral", raw.get("class"), CLASSES)
        cls = "peripheral"
    entries = [x for x in raw.get("per_aim") or [] if isinstance(x, dict)]
    by_key = {_aim_key(a): a for a in aim_ids}
    per: dict[str, dict[str, str]] = {}
    for i, x in enumerate(entries):
        aim = by_key.get(_aim_key(x.get("aim", "")))
        if aim is None and len(entries) == len(aim_ids):      # unlabelled, but one entry per aim
            aim = aim_ids[i]
        if aim is None or aim in per:
            continue
        lv = str(x.get("level") or "none").strip().lower()
        per[aim] = {"level": lv if lv in LEVELS else "none", "why": str(x.get("why") or "")}
    if entries and not per:
        log.warning("Member fit: per-aim entries %s match none of %s", [x.get("aim") for x in entries], aim_ids)

    def lst(k, n):
        v = raw.get(k) or []
        return [str(s) for s in (v if isinstance(v, list) else [v]) if str(s).strip()][:n]

    nov = str(raw.get("novelty_to_them") or "medium").lower()
    return {"class": cls, "confidence": str(raw.get("confidence") or "medium").lower(),
            "per_aim": [{"aim": a, **per.get(a, {"level": "none", "why": ""})} for a in aim_ids],
            "questions_addressed": lst("questions_addressed", 4), "likely_critiques": lst("likely_critiques", 4),
            "would_excite": lst("would_excite", 3), "novelty_to_them": nov if nov in NOVELTY else "medium",
            "rationale": str(raw.get("rationale") or "")}


def member_fit(aims: dict[str, Any], summary_json: str | Path, client: OllamaClient | None,
               cfg: dict[str, Any] | None = None, out_json: str | Path | None = None,
               atlas_path: str | Path | None = None, cache_dir: str | Path | None = None) -> dict[str, Any]:
    """LLM fit judgment for one reviewer, with the embedding facts attached."""
    cfg = cfg or {}
    s = read_json(summary_json)
    rv = s.get("reviewer") or {}
    key = s["portfolio"]["portfolio_id"]
    akey = key.removeprefix("rv_")
    emb = aims.get("embedding") or {}
    anchor = anchor_table(atlas_path).get(akey)
    close = closest_item(atlas_path, akey, emb.get("vector"), emb.get("model"))
    aim_ids = [a["id"] for a in aims["aims"]]
    has_material = bool(s.get("grant_digests") or s.get("papers"))
    res: dict[str, Any] = {"key": key, "name": rv.get("name"), "institution": rv.get("institution"),
                           "sections": [x.get("section") for x in rv.get("sections") or []],
                           "roles": {x.get("section"): x.get("role") for x in rv.get("sections") or []},
                           "role_line": rv.get("role_line"), "match": (rv.get("match") or {}).get("confidence"),
                           "n_grants": (s.get("overview") or {}).get("n_grants", 0),
                           "n_papers": (s.get("overview") or {}).get("n_papers", 0),
                           "embedding": {"rho": (anchor or {}).get("rho"), "cosine": (anchor or {}).get("cosine"),
                                         "closest": close}}
    if not has_material:
        res.update({"class": "unknown", "confidence": "low", "per_aim": [{"aim": a, "level": "none", "why": ""}
                                                                        for a in aim_ids],
                    "questions_addressed": [], "likely_critiques": [], "would_excite": [],
                    "novelty_to_them": "medium", "rationale": "No NIH grants or recent papers were found.",
                    "from_cache": False})
    else:
        if client is None:
            raise LLMError("member fit needs an Ollama client")
        prompt = Prompt(_resolve(cfg.get("prompt"), "member_fit.txt"))
        note = []
        if anchor:
            note.append(f"Spearman similarity of the aims to this member's work: {anchor['rho']:.2f}")
        if close:
            note.append(f"closest item of theirs: {close['id']} '{close['title']}' (cosine {close['cosine']:.2f})")
        fields = {"reviewer": rv.get("name"), "role": rv.get("role_line") or "n/a",
                  "embedding": "; ".join(note) or "not available",
                  "summary": (s.get("synthesis_markdown") or "")[:MAX_SUMMARY_CHARS],
                  "aims": aims_text_block(aims), "aims_text": aims["text"][:12000]}
        system, user = prompt.render(**fields)
        ck = _key(client.content_key(), prompt.digest, fields)
        cache = Path(cache_dir) / f"{key}.json" if cache_dir else None
        try:
            raw, hit = _cached_json(cache, ck, lambda: client.chat_json(system, user))
        except (LLMError, ValueError) as err:
            raise LLMError(f"Could not get the fit for {rv.get('name')}: {err}") from err
        res.update(_norm_reply(raw, aim_ids), from_cache=hit)
        res["model"] = client.model
    if out_json:
        write_json(res, out_json)
    return res


# ------------------------------------------------------------------ 3. scores + sections

def _percentile(values: list[float | None]) -> list[float | None]:
    idx = [i for i, v in enumerate(values) if v is not None]
    out: list[float | None] = [None] * len(values)
    if not idx:
        return out
    if len(idx) == 1:
        out[idx[0]] = 0.5
        return out
    ranks = pd.Series([values[i] for i in idx]).rank(method="average").to_numpy()
    for i, r in zip(idx, ranks):
        out[i] = float((r - 1) / (len(idx) - 1))
    return out


def score_members(fits: list[dict[str, Any]], embed_weight: float = 0.4) -> list[dict[str, Any]]:
    """Adds fit_score, novelty_score and in_sweet_band to each member fit (in place)."""
    rho_p = _percentile([(f.get("embedding") or {}).get("rho") for f in fits])
    far = [None if not (f.get("embedding") or {}).get("closest") else 1 - f["embedding"]["closest"]["cosine"]
           for f in fits]
    far_p = _percentile(far)
    for f, rp, fp in zip(fits, rho_p, far_p):
        if f["class"] == "unknown":
            f.update(fit_score=None, novelty_score=None, in_sweet_band=False, embed_percentile=rp)
            continue
        cs = CLASS_SCORE[f["class"]]
        fit = cs if rp is None else embed_weight * rp + (1 - embed_weight) * cs
        nv = NOVELTY[f["novelty_to_them"]]
        nov = nv if fp is None else 0.5 * nv + 0.5 * fp
        f.update(fit_score=round(fit, 3), novelty_score=round(nov, 3), in_sweet_band=f["class"] == "adjacent",
                 embed_percentile=None if rp is None else round(rp, 3))
    return fits


def section_metrics(section: str, fits: list[dict[str, Any]], aim_ids: list[str]) -> dict[str, Any]:
    members = [f for f in fits if section in f["sections"]]
    known = [f for f in members if f["class"] != "unknown"]
    cover = {a: [f["name"] for f in known
                 if any(p["aim"] == a and p["level"] in ("core", "adjacent") for p in f["per_aim"])]
             for a in aim_ids}
    covered = [a for a in aim_ids if len(cover[a]) >= 2]
    fits_sorted = sorted((f["fit_score"] for f in known), reverse=True)
    top3 = float(np.mean(fits_sorted[:3])) if fits_sorted else 0.0
    sweet = sum(f["in_sweet_band"] for f in known)
    engaged = [f for f in known if f["class"] in ("core", "adjacent")] or known
    novelty = float(np.mean([f["novelty_score"] for f in engaged])) if engaged else 0.0
    m = {"section": section, "n_members": len(members), "n_assessed": len(known),
         "classes": {c: sum(f["class"] == c for f in members) for c in CLASSES + ("unknown",)},
         "coverage": {a: cover[a] for a in aim_ids}, "aims_covered": covered,
         "coverage_share": round(len(covered) / len(aim_ids), 3) if aim_ids else 0.0,
         "top3_fit": round(top3, 3), "sweet_share": round(sweet / len(known), 3) if known else 0.0,
         "novelty": round(novelty, 3)}
    m["score"] = round(sum(w * m[k] for k, w in SECTION_WEIGHTS.items()), 3)
    return m


def _section_prompt_fields(sec: dict[str, Any], m: dict[str, Any], fits: list[dict[str, Any]],
                           aims: dict[str, Any]) -> dict[str, str]:
    members = sorted([f for f in fits if sec["key"] in f["sections"] and f["class"] != "unknown"],
                     key=lambda f: -(f["fit_score"] or 0))
    rows = [f"- {f['name']} ({f['roles'].get(sec['key'])}): {f['class']}, fit {f['fit_score']:.2f}; "
            f"would ask: {'; '.join(f['likely_critiques'][:2]) or 'n/a'}" for f in members[:15]]
    cov = [f"- {a}: {len(n)} member(s)" + (f" ({', '.join(n[:4])})" if n else "") for a, n in m["coverage"].items()]
    c = m["classes"]
    metrics = (f"{m['n_members']} members ({m['n_assessed']} with grants or papers): {c['core']} core, "
               f"{c['adjacent']} adjacent, {c['peripheral']} peripheral, {c['outside']} outside. Aims covered by "
               f">= 2 members: {len(m['aims_covered'])} of {len(m['coverage'])}. Mean fit of the 3 best-fitting "
               f"members: {m['top3_fit']:.2f}. Share in the adjacent band: {m['sweet_share']:.0%}. "
               f"Novelty to engaged members: {m['novelty']:.2f}.")
    return {"section": f"{sec['key']} ({sec.get('name') or ''})", "scope": sec.get("scope") or "n/a",
            "metrics": metrics, "coverage": "\n".join(cov), "members": "\n".join(rows) or "(none assessed)",
            "aims": aims_text_block(aims)}


def section_fit(aims: dict[str, Any], fits: list[dict[str, Any]], sections: list[dict[str, Any]],
                client: OllamaClient | None, cfg: dict[str, Any] | None = None, out_dir: str | Path | None = None,
                overlap: dict[str, Any] | None = None, cache_dir: str | Path | None = None) -> dict[str, Any]:
    """Score reviewers and sections, ask the LLM for a verdict per section, write fit/*."""
    cfg = cfg or {}
    score_members(fits, float(cfg.get("embed_weight", 0.4)))
    aim_ids = [a["id"] for a in aims["aims"]]
    prompt = Prompt(_resolve(cfg.get("section_prompt"), "section_fit.txt"))
    out_sections = []
    for sec in sections:
        m = section_metrics(sec["key"], fits, aim_ids)
        m["name"] = sec.get("name")
        verdict: dict[str, Any] = {}
        if m["n_assessed"] and client is not None:
            fields = _section_prompt_fields(sec, m, fits, aims)
            system, user = prompt.render(**fields)
            ck = _key(client.content_key(), prompt.digest, fields)
            cache = Path(cache_dir) / f"section_{sec['key']}.json" if cache_dir else None
            try:
                verdict, _ = _cached_json(cache, ck, lambda: client.chat_json(system, user))
            except (LLMError, ValueError) as err:
                log.warning("No section verdict for %s: %s", sec["key"], err)
        m["verdict"] = {k: verdict.get(k) for k in ("verdict", "reasons", "risks", "expertise_needed",
                                                    "assignment_request")}
        out_sections.append(m)
    out_sections.sort(key=lambda m: -m["score"])
    res = {"aims": aims["aims"], "aims_method": aims["method"], "weights": SECTION_WEIGHTS,
           "embed_weight": float(cfg.get("embed_weight", 0.4)), "overlap_status": (overlap or {}).get("status"),
           "sections": out_sections, "recommended": out_sections[0]["section"] if out_sections else None,
           "members": fits, "policy": POLICY}
    if out_dir:
        write_outputs(res, out_dir)
    return res


def write_outputs(res: dict[str, Any], out_dir: str | Path) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_json(res, out / "section_fit.json")
    write_json(res["members"], out / "member_fit.json")
    rows = [{"key": f["key"], "name": f["name"], "sections": "; ".join(f["sections"]),
             "role_line": f.get("role_line"), "class": f["class"], "confidence": f.get("confidence"),
             "fit_score": f.get("fit_score"), "novelty_score": f.get("novelty_score"),
             "embed_rho": (f.get("embedding") or {}).get("rho"),
             "closest_item": ((f.get("embedding") or {}).get("closest") or {}).get("id"),
             "closest_cosine": ((f.get("embedding") or {}).get("closest") or {}).get("cosine"),
             **{p["aim"]: p["level"] for p in f["per_aim"]},
             "questions_addressed": " | ".join(f["questions_addressed"]),
             "likely_critiques": " | ".join(f["likely_critiques"]), "would_excite": " | ".join(f["would_excite"])}
            for f in sorted(res["members"], key=lambda f: -(f.get("fit_score") or -1))]
    pd.DataFrame(rows).to_csv(out / "member_fit.csv", index=False)
    (out / "section_fit.md").write_text(render_markdown(res), encoding="utf-8")


def _md(s: Any) -> str:
    return str(s or "").replace("|", "/").replace("\n", " ")


def render_markdown(res: dict[str, Any]) -> str:
    aim_ids = [a["id"] for a in res["aims"]]
    lines = ["# Study-section fit", "", f"> {res['policy']}", ""]
    if res.get("overlap_status"):
        lines += [f"Overlap screen (S1): **{res['overlap_status']}**.", ""]
    lines += ["## Your aims", ""] + [f"- **{a['id']}**: {_md(a['title'])}" for a in res["aims"]]
    lines += ["", f"_Split from the page by: {res['aims_method']}._", ""]
    if res["recommended"]:
        lines += [f"**Recommended section: {res['recommended']}** (highest section score).", ""]
    lines += ["## Sections", "",
              "| Section | Score | Aims covered | Top-3 fit | Adjacent share | Novelty | Core / adj / periph / outside | Verdict |",
              "|---|---|---|---|---|---|---|---|"]
    for m in res["sections"]:
        c = m["classes"]
        lines.append(f"| {m['section']} | {m['score']:.2f} | {len(m['aims_covered'])}/{len(aim_ids)} | "
                     f"{m['top3_fit']:.2f} | {m['sweet_share']:.0%} | {m['novelty']:.2f} | "
                     f"{c['core']} / {c['adjacent']} / {c['peripheral']} / {c['outside']} | "
                     f"{_md(m['verdict'].get('verdict')) or 'n/a'} |")
    w = res["weights"]
    lines += ["", f"Score = {w['coverage_share']} × aims covered + {w['top3_fit']} × mean fit of the 3 best-fitting "
              f"members + {w['sweet_share']} × share of members in the adjacent band. Member fit = "
              f"{res['embed_weight']} × embedding percentile + {1 - res['embed_weight']:.1f} × LLM class "
              "(core 1, adjacent 0.8, peripheral 0.35, outside 0). An aim is covered when at least two members "
              "are core or adjacent to it.", ""]
    for m in res["sections"]:
        v = m["verdict"]
        lines += [f"## {m['section']}" + (f": {_md(m.get('name'))}" if m.get("name") else ""), ""]
        if v.get("verdict"):
            lines += [f"**{v['verdict']}**", ""]
        for title, k in (("Reasons", "reasons"), ("Risks", "risks"), ("Expertise the review needs", "expertise_needed")):
            if v.get(k):
                lines += [f"*{title}:*", ""] + [f"- {_md(x)}" for x in v[k]] + [""]
        if v.get("assignment_request"):
            lines += ["*For the PHS Assignment Request Form (edit before use):*", "", f"> {_md(v['assignment_request'])}", ""]
        lines += ["| Aim | Members at core/adjacent level |", "|---|---|"]
        lines += [f"| {a} | {len(n)}{(': ' + ', '.join(n)) if n else ''} |" for a, n in m["coverage"].items()]
        members = sorted([f for f in res["members"] if m["section"] in f["sections"]],
                         key=lambda f: -(f.get("fit_score") if f.get("fit_score") is not None else -1))
        lines += ["", "| Member | Role | Class | Fit | Novelty | " + " | ".join(aim_ids) + " | Likely critique |",
                  "|---|---|---|---|---|" + "---|" * len(aim_ids) + "---|"]
        for f in members:
            lv = {p["aim"]: p["level"] for p in f["per_aim"]}
            fs = "" if f.get("fit_score") is None else f"{f['fit_score']:.2f}"
            ns = "" if f.get("novelty_score") is None else f"{f['novelty_score']:.2f}"
            lines.append(f"| {_md(f['name'])} | {f['roles'].get(m['section'])} | {f['class']} | {fs} | {ns} | "
                         + " | ".join(lv.get(a, "") for a in aim_ids)
                         + f" | {_md((f['likely_critiques'] or [''])[0])} |")
        lines.append("")
    return "\n".join(lines) + "\n"
