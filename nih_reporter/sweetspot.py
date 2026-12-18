"""Sweet-spot report: program officers (PO mode) x study sections (study-section mode).

PO fit per officer = 0.5 x Matchmaker share (how many of the grants most similar to the aims
this officer manages, relative to the top officer) + 0.5 x embedding percentile (Spearman of
the aims to the officer's portfolio in the officer atlas). Either part alone when the other
is missing.

Pair score = PO fit x section score x (0.5 + 0.5 x section novelty). The top pairs get LLM
framing advice: which aim to lead with, terms to use, novelty to stress, critiques to
pre-empt, and the gap in the officer's portfolio the aims fill.

Writes sweet_spot.json, sweet_spot.md and a self-contained sweet_spot.html (PO x section
matrix, a fit-vs-novelty scatter of the reviewers, the advice).
"""

from __future__ import annotations

import hashlib
import html
import json
import logging
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .fit import POLICY, _percentile, _resolve, aims_text_block
from .llm import LLMError, OllamaClient
from .pipeline import read_json, write_json
from .summarize import Prompt

log = logging.getLogger(__name__)

PALETTE = ["#0d9488", "#2563eb", "#9333ea", "#ea580c", "#16a34a", "#db2777", "#ca8a04", "#475569"]
MAX_PORTFOLIO_CHARS = 5000


class SweetSpotError(RuntimeError):
    pass


def _norm(name: str) -> str:
    return re.sub(r"[^a-z]", "", (name or "").lower())


def _name_keys(name: str) -> set[str]:
    """'Jane Q Doe' -> {'janeqdoe', 'janedoe'} so middle initials don't block a match."""
    parts = [p for p in re.split(r"[\s,]+", name or "") if p]
    keys = {_norm(name)}
    if len(parts) >= 2:
        keys.add(_norm(parts[0] + parts[-1]))
    return keys


def officer_fit(po_dir: str | Path, aims: dict[str, Any], atlas_path: str | Path | None = None,
                atlas_cfg: dict[str, Any] | None = None, client: OllamaClient | None = None) -> list[dict[str, Any]]:
    """Every officer with a summary in the PO run, with matchmaker/embedding/combined fit."""
    po_dir = Path(po_dir)
    officers = []
    for f in sorted((po_dir / "summaries").glob("po_*.json")):
        s = read_json(f)
        p = s.get("portfolio") or {}
        name = p.get("label") or p.get("searched_for") or f.stem
        inst = next(iter((s.get("overview") or {}).get("institutes") or {}), None)
        officers.append({"pid": p.get("portfolio_id") or f.stem, "name": name, "institute": inst,
                         "summary_file": str(f), "n_grants": (s.get("overview") or {}).get("n_grants"),
                         "synthesis": s.get("synthesis_markdown") or ""})
    if not officers:
        raise SweetSpotError(f"No officer summaries (summaries/po_*.json) in {po_dir}: run the PO mode with "
                             "summaries first")
    # Matchmaker counts
    mm = po_dir / "matchmaker" / "program_officers_all.tsv"
    counts: dict[str, int] = {}
    if mm.exists():
        settings = {}
        mj = po_dir / "matchmaker" / "matchmaker.json"
        if mj.exists():
            settings = read_json(mj).get("settings") or {}
        col = "matchmaker_count" if settings.get("count_source") == "matchmaker" else "current_count"
        df = pd.read_csv(mm, sep="\t")
        for r in df.itertuples():
            for k in _name_keys(str(r.name)):
                counts[k] = max(counts.get(k, 0), int(getattr(r, col) or 0))
    top = max(counts.values()) if counts else 0
    for o in officers:
        c = max((counts.get(k, 0) for k in _name_keys(o["name"])), default=0)
        o["matchmaker_count"] = c if counts else None
        o["matchmaker_share"] = round(c / top, 3) if top else None
    # embedding percentile in the officer atlas
    rho = {}
    if atlas_path and (Path(atlas_path) / "atlas.sqlite").exists():
        from .atlas import Atlas, anchor_similarity, config

        acfg = config(atlas_cfg)
        emb = aims.get("embedding") or {}
        with Atlas(atlas_path) as store:
            meta, vecs = store.officer_table(acfg)
        if meta:
            vec = emb.get("vector") if emb.get("model") == acfg["embed_model"] else None
            if vec is None and client is not None:
                vec = client.embed([aims["text"][:20000]], acfg["embed_model"])[0]
            if vec is not None:
                r, _ = anchor_similarity(vecs, np.array(vec), acfg["center"])
                pct = _percentile([float(x) for x in r])
                rho = {m["po_key"]: (float(x), p) for m, x, p in zip(meta, r, pct)}
    for o in officers:
        e = rho.get(o["pid"].removeprefix("po_"))
        o["embed_rho"] = None if e is None else round(e[0], 4)
        o["embed_percentile"] = None if e is None else round(e[1], 3)
        parts = [x for x in (o["matchmaker_share"], o["embed_percentile"]) if x is not None]
        o["po_fit"] = round(float(np.mean(parts)), 3) if parts else 0.5
    officers.sort(key=lambda o: -o["po_fit"])
    return officers


def pairs(officers: list[dict[str, Any]], sections: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for o in officers:
        for s in sections:
            score = o["po_fit"] * s["score"] * (0.5 + 0.5 * s["novelty"])
            out.append({"po": o["pid"], "po_name": o["name"], "section": s["section"], "po_fit": o["po_fit"],
                        "section_score": s["score"], "section_novelty": s["novelty"], "score": round(score, 4)})
    out.sort(key=lambda p: -p["score"])
    return out


def _section_text(s: dict[str, Any], members: list[dict[str, Any]]) -> str:
    v = s.get("verdict") or {}
    mem = [m for m in members if s["section"] in m["sections"] and m["class"] != "unknown"]
    crit = Counter(c for m in mem for c in m["likely_critiques"]).most_common(5)
    qs = Counter(q for m in mem for q in m["questions_addressed"]).most_common(5)
    lines = [f"Verdict: {v.get('verdict') or 'n/a'}; score {s['score']:.2f}; adjacent share "
             f"{s['sweet_share']:.0%}; novelty {s['novelty']:.2f}"]
    lines += [f"Reason: {r}" for r in v.get("reasons") or []]
    lines += [f"{a}: covered by {len(n)} member(s)" for a, n in s["coverage"].items()]
    lines += [f"Members ask: {q}" for q, _ in qs] + [f"Likely critique: {c}" for c, _ in crit]
    return "\n".join(lines)


def advise(pair: dict[str, Any], officer: dict[str, Any], section: dict[str, Any], fit_res: dict[str, Any],
           aims: dict[str, Any], client: OllamaClient, prompt: Prompt, cache_dir: Path | None) -> dict[str, Any]:
    fields = {"po": f"{officer['name']} ({officer.get('institute') or 'n/a'})",
              "portfolio": officer["synthesis"][:MAX_PORTFOLIO_CHARS],
              "section": f"{section['section']} ({section.get('name') or ''})",
              "section_fit": _section_text(section, fit_res["members"]), "aims": aims_text_block(aims)}
    system, user = prompt.render(**fields)
    key = hashlib.sha256(json.dumps([client.content_key(), prompt.digest, fields], sort_keys=True).encode()).hexdigest()
    cache = cache_dir / f"{pair['po']}__{pair['section']}.json" if cache_dir else None
    if cache and cache.exists() and read_json(cache).get("cache_key") == key:
        return read_json(cache)["reply"]
    try:
        raw = client.chat_json(system, user)
    except (LLMError, ValueError) as err:
        log.warning("No framing advice for %s x %s: %s", pair["po_name"], pair["section"], err)
        return {}
    if cache:
        write_json({"cache_key": key, "reply": raw}, cache)
    return raw


def build(po_dir: str | Path, ss_dir: str | Path, client: OllamaClient | None, cfg: dict[str, Any] | None = None,
          atlas_path: str | Path | None = None, atlas_cfg: dict[str, Any] | None = None,
          out_dir: str | Path | None = None) -> dict[str, Any]:
    """cfg = study_section.sweet_spot settings (top_pairs, po_top, prompt)."""
    cfg = cfg or {}
    ss_dir = Path(ss_dir)
    out = Path(out_dir) if out_dir else ss_dir
    fpath = ss_dir / "fit" / "section_fit.json"
    if not fpath.exists():
        raise SweetSpotError(f"{fpath} not found: run the study-section mode through the fit step first")
    fit_res = read_json(fpath)
    aims = read_json(ss_dir / "fit" / "aims.json")
    sections = fit_res["sections"]
    officers = officer_fit(po_dir, aims, atlas_path, atlas_cfg, client)[:int(cfg.get("po_top") or 10)]
    ranked = pairs(officers, sections)
    by_po = {o["pid"]: o for o in officers}
    by_sec = {s["section"]: s for s in sections}
    advice = []
    if client is not None:
        prompt = Prompt(_resolve(cfg.get("prompt"), "sweet_spot.txt"))
        for p in ranked[:int(cfg.get("top_pairs") or 3)]:
            a = advise(p, by_po[p["po"]], by_sec[p["section"]], fit_res, aims, client, prompt,
                       out / "sweet_spot_cache")
            advice.append({**p, "advice": a})
    res = {"po_run": str(po_dir), "ss_run": str(ss_dir), "aims": aims["aims"],
           "officers": [{k: v for k, v in o.items() if k != "synthesis"} for o in officers],
           "sections": [{k: s[k] for k in ("section", "name", "score", "coverage_share", "top3_fit",
                                           "sweet_share", "novelty")} | {"verdict": (s.get("verdict") or {}).get("verdict")}
                        for s in sections],
           "pairs": ranked, "top": advice, "recommended_section": fit_res.get("recommended"),
           "overlap_status": fit_res.get("overlap_status"), "policy": POLICY}
    out.mkdir(parents=True, exist_ok=True)
    write_json(res, out / "sweet_spot.json")
    (out / "sweet_spot.md").write_text(render_markdown(res), encoding="utf-8")
    (out / "sweet_spot.html").write_text(render_html(res, fit_res["members"]), encoding="utf-8")
    return res


# ------------------------------------------------------------------ rendering

def _lst(x: Any) -> list[str]:
    return [str(v) for v in (x if isinstance(x, list) else [x] if x else [])]


def render_markdown(res: dict[str, Any]) -> str:
    lines = ["# Sweet spot: program officer × study section", "", f"> {res['policy']}", ""]
    if res.get("overlap_status"):
        lines += [f"Overlap screen: **{res['overlap_status']}**. Recommended section on fit alone: "
                  f"**{res.get('recommended_section')}**.", ""]
    lines += ["Pair score = PO fit × section score × (0.5 + 0.5 × section novelty). PO fit = mean of the "
              "Matchmaker share and the embedding percentile in the officer atlas.", ""]
    secs = [s["section"] for s in res["sections"]]
    lines += ["## Matrix", "", "| Program officer | PO fit | " + " | ".join(secs) + " |",
              "|---|---|" + "---|" * len(secs)]
    score = {(p["po"], p["section"]): p["score"] for p in res["pairs"]}
    for o in res["officers"]:
        lines.append(f"| {o['name']} ({o.get('institute') or ''}) | {o['po_fit']:.2f} | "
                     + " | ".join(f"{score[(o['pid'], s)]:.2f}" for s in secs) + " |")
    lines += ["", "| Section | Score | Aims covered | Adjacent share | Novelty | Verdict |", "|---|---|---|---|---|---|"]
    for s in res["sections"]:
        lines.append(f"| {s['section']} | {s['score']:.2f} | {s['coverage_share']:.0%} | {s['sweet_share']:.0%} | "
                     f"{s['novelty']:.2f} | {s.get('verdict') or 'n/a'} |")
    for i, t in enumerate(res["top"], 1):
        a = t.get("advice") or {}
        lines += ["", f"## {i}. {t['po_name']} × {t['section']} (score {t['score']:.2f})", ""]
        if a.get("why_this_pair"):
            lines += [a["why_this_pair"], ""]
        for title, k in (("Lead with", "lead_aim"), ("Portfolio gap the aims fill", "po_angle")):
            if a.get(k):
                lines += [f"**{title}:** {a[k]}", ""]
        for title, k in (("Terms to use", "terms_to_use"), ("Novelty to emphasise", "novelty_to_emphasize"),
                         ("Critiques to pre-empt", "critiques_to_preempt"), ("Risks", "risks")):
            if a.get(k):
                lines += [f"**{title}:**", ""] + [f"- {x}" for x in _lst(a[k])] + [""]
    return "\n".join(lines).rstrip() + "\n"


def _scatter(members: list[dict[str, Any]], sections: list[str], w: int = 640, h: int = 420) -> str:
    pad = 48
    col = {s: PALETTE[i % len(PALETTE)] for i, s in enumerate(sections)}
    x0, y0, x1, y1 = pad, h - pad, w - 16, 16

    def sx(v):
        return x0 + v * (x1 - x0)

    def sy(v):
        return y0 - v * (y0 - y1)
    parts = [f'<svg viewBox="0 0 {w} {h}" class="scatter" role="img" aria-label="Reviewer fit versus novelty">',
             f'<rect x="{sx(0.6)}" y="{sy(1)}" width="{sx(1) - sx(0.6)}" height="{sy(0.5) - sy(1)}" class="band"/>',
             f'<text x="{sx(0.62)}" y="{sy(0.95)}" class="bandlbl">relevant and new to them</text>',
             f'<line x1="{x0}" y1="{y0}" x2="{x1}" y2="{y0}" class="axis"/>',
             f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y1}" class="axis"/>',
             f'<text x="{(x0 + x1) / 2}" y="{h - 10}" class="axlbl" text-anchor="middle">fit (expertise to judge the aims)</text>',
             f'<text x="14" y="{(y0 + y1) / 2}" class="axlbl" text-anchor="middle" '
             f'transform="rotate(-90 14 {(y0 + y1) / 2})">novelty to them</text>']
    for v in (0, 0.5, 1):
        parts.append(f'<text x="{sx(v)}" y="{y0 + 16}" class="tick" text-anchor="middle">{v:g}</text>')
        parts.append(f'<text x="{x0 - 6}" y="{sy(v) + 4}" class="tick" text-anchor="end">{v:g}</text>')
    for m in members:
        if m.get("fit_score") is None:
            continue
        sec = next((s for s in m["sections"] if s in col), None)
        c = col.get(sec, "#64748b")
        fill = c if m["class"] == "adjacent" else "none"
        tip = html.escape(f"{m['name']} ({', '.join(m['sections'])}): {m['class']}, fit {m['fit_score']:.2f}, "
                          f"novelty {m['novelty_score']:.2f}")
        parts.append(f'<circle cx="{sx(m["fit_score"]):.1f}" cy="{sy(m["novelty_score"]):.1f}" r="6" '
                     f'stroke="{c}" stroke-width="2" fill="{fill}"><title>{tip}</title></circle>')
    parts.append("</svg>")
    legend = " ".join(f'<span class="key"><i style="background:{col[s]}"></i>{html.escape(s)}</span>' for s in sections)
    return "".join(parts) + f'<p class="legend">{legend} · filled = adjacent class (the target)</p>'


def render_html(res: dict[str, Any], members: list[dict[str, Any]]) -> str:
    e = html.escape
    secs = [s["section"] for s in res["sections"]]
    score = {(p["po"], p["section"]): p["score"] for p in res["pairs"]}
    smax = max([p["score"] for p in res["pairs"]] or [1]) or 1
    rows = []
    for o in res["officers"]:
        cells = "".join(f'<td style="background:rgba(13,148,136,{0.08 + 0.6 * score[(o["pid"], s)] / smax:.2f})">'
                        f'{score[(o["pid"], s)]:.2f}</td>' for s in secs)
        rows.append(f"<tr><th>{e(o['name'])} <small>{e(o.get('institute') or '')}</small></th>"
                    f"<td>{o['po_fit']:.2f}</td>{cells}</tr>")
    sec_rows = "".join(f"<tr><th>{e(s['section'])}</th><td>{s['score']:.2f}</td><td>{s['coverage_share']:.0%}</td>"
                       f"<td>{s['sweet_share']:.0%}</td><td>{s['novelty']:.2f}</td><td>{e(s.get('verdict') or 'n/a')}</td></tr>"
                       for s in res["sections"])
    tops = []
    for i, t in enumerate(res["top"], 1):
        a = t.get("advice") or {}
        blocks = "".join(f"<h4>{title}</h4><ul>{''.join(f'<li>{e(x)}</li>' for x in _lst(a.get(k)))}</ul>"
                         for title, k in (("Terms to use", "terms_to_use"), ("Novelty to emphasise", "novelty_to_emphasize"),
                                          ("Critiques to pre-empt", "critiques_to_preempt"), ("Risks", "risks"))
                         if a.get(k))
        tops.append(f'<section class="pair"><h3>{i}. {e(t["po_name"])} × {e(t["section"])} '
                    f'<small>score {t["score"]:.2f}</small></h3>'
                    + (f"<p>{e(a['why_this_pair'])}</p>" if a.get("why_this_pair") else "")
                    + (f"<p><b>Lead with:</b> {e(a['lead_aim'])}</p>" if a.get("lead_aim") else "")
                    + (f"<p><b>Portfolio gap:</b> {e(a['po_angle'])}</p>" if a.get("po_angle") else "")
                    + blocks + "</section>")
    aims = "".join(f"<li><b>{e(a['id'])}</b>: {e(a['title'])}</li>" for a in res["aims"])
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Sweet spot</title><style>
:root{{--bg:#fff;--fg:#0f172a;--mut:#64748b;--line:#e2e8f0;--band:#ccfbf1}}
@media (prefers-color-scheme:dark){{:root{{--bg:#0b1120;--fg:#e2e8f0;--mut:#94a3b8;--line:#1e293b;--band:#134e4a}}}}
body{{background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,sans-serif;margin:0 auto;max-width:1100px;padding:24px 16px}}
h1{{font-size:26px;margin:0 0 4px}} .note{{color:var(--mut);font-size:13px}}
table{{border-collapse:collapse;width:100%;margin:12px 0;font-variant-numeric:tabular-nums}}
th,td{{border-bottom:1px solid var(--line);padding:6px 8px;text-align:left}} th small{{color:var(--mut)}}
.wrap{{overflow-x:auto}} .grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:24px}}
.scatter{{width:100%;height:auto}} .scatter .axis{{stroke:var(--mut)}} .scatter .band{{fill:var(--band);opacity:.6}}
.scatter text{{fill:var(--mut);font-size:12px}} .legend{{color:var(--mut);font-size:13px}}
.key i{{display:inline-block;width:10px;height:10px;border-radius:50%;margin:0 4px 0 10px}}
.pair{{border:1px solid var(--line);border-radius:10px;padding:12px 16px;margin:12px 0}} .pair h3 small{{color:var(--mut);font-weight:400}}
h4{{margin:8px 0 2px;font-size:14px}} ul{{margin:0 0 4px 18px;padding:0}}
</style></head><body>
<h1>Sweet spot: program officer × study section</h1>
<p class="note">{e(res['policy'])}</p>
<h2>Your aims</h2><ul>{aims}</ul>
<div class="grid"><div><h2>Reviewers: fit vs novelty</h2>{_scatter(members, secs)}</div>
<div><h2>Sections</h2><div class="wrap"><table><tr><th>Section</th><th>Score</th><th>Aims covered</th><th>Adjacent</th><th>Novelty</th><th>Verdict</th></tr>{sec_rows}</table></div>
<p class="note">Recommended on fit alone: <b>{e(str(res.get('recommended_section')))}</b>. Overlap screen: {e(str(res.get('overlap_status') or 'not run'))}.</p></div></div>
<h2>Program officer × section</h2><div class="wrap"><table><tr><th>Program officer</th><th>PO fit</th>{''.join(f'<th>{e(s)}</th>' for s in secs)}</tr>{''.join(rows)}</table></div>
<p class="note">Pair score = PO fit × section score × (0.5 + 0.5 × section novelty).</p>
<h2>Top pairs: framing advice</h2>{''.join(tops) or '<p class="note">No advice (no LLM).</p>'}
</body></html>
"""
