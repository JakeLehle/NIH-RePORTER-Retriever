"""`nih-reporter refresh`: re-pull everything and report what changed.

1. Snapshot the current outputs (portfolios and their grants, the Matchmaker selection,
   atlas modules).
2. Run the pipeline with Matchmaker and the RePORTER fetches forced to re-run. Unchanged
   portfolios cost almost nothing: grant digests, syntheses and card text come from their
   caches, and the atlas doesn't add versions for unchanged summaries.
3. Snapshot again and write a "what changed" report:
     {output_dir}/refresh_report.md                    (latest)
     {output_dir}/refresh_reports/{timestamp}.md/.json (history)
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

log = logging.getLogger(__name__)


def _read(path: Path) -> Any:
    with path.open(encoding="utf-8") as fh:
        return json.load(fh)


def snapshot(out_dir: str | Path, atlas_path: str | Path | None = None,
             ss_dir: str | Path | None = None) -> dict[str, Any]:
    """The state of a results folder (and atlas, and study-section folder) worth comparing
    between refreshes."""
    out = Path(out_dir)
    snap: dict[str, Any] = {"taken_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                            "portfolios": {}, "selected_officers": [], "modules": {}, "summaries": {}}
    manifest = out / "grants" / "manifest.json"
    if manifest.exists():
        for f in _read(manifest).get("files") or []:
            path = Path(f["file"])
            if not path.is_absolute() and not path.exists():
                path = out / "grants" / path.name
            if not path.exists():
                continue
            doc = _read(path)
            pid = doc["search"].get("portfolio_id") or path.stem
            snap["portfolios"][pid] = {
                "label": doc["search"].get("label") or doc["search"].get("searched_for"),
                "query_type": doc["search"].get("query_type"),
                "retrieved_at": doc["search"].get("retrieved_at"),
                "n_grants": doc["overview"]["n_grants"],
                "total_award": doc["overview"].get("total_award_latest_fy"),
                "grants": {g["core_project_num"]: g.get("title") for g in doc["grants"]},
            }
    sel = out / "matchmaker" / "program_officers.tsv"
    if sel.exists():
        df = pd.read_csv(sel, sep="\t", dtype=str).fillna("")
        snap["selected_officers"] = sorted(f"{r.first_name} {r.last_name}".strip() for r in df.itertuples())
    for f in sorted((out / "summaries").glob("*.json")) if (out / "summaries").exists() else []:
        try:
            meta = _read(f).get("summary") or {}
        except (ValueError, OSError):
            continue
        snap["summaries"][f.stem] = {"generated_at": meta.get("generated_at"), "timing": meta.get("timing") or {}}
    if atlas_path:
        build = Path(atlas_path) / "build" / "build.json"
        if build.exists():
            b = _read(build)
            for mid, m in (b.get("modules") or {}).items():
                for k in m.get("members") or []:
                    snap["modules"][k] = {"module": int(mid), "name": m.get("name") or f"Module {mid}"}
            snap["atlas_built_at"] = b.get("built_at")
    if ss_dir:
        ss = Path(ss_dir)
        roster = ss / "rosters" / "members.json"
        if roster.exists():
            r = _read(roster)
            snap["ss_sections"] = [s["key"] for s in r.get("sections") or []]
            snap["reviewers"] = {m["key"]: {"name": m.get("name"),
                                            "sections": {x["section"]: x.get("role") for x in m.get("sections") or []}}
                                 for m in r.get("members") or []}
        fit = ss / "fit" / "section_fit.json"
        if fit.exists():
            f = _read(fit)
            snap["ss_recommended"] = f.get("recommended")
            snap["ss_scores"] = {x["section"]: x["score"] for x in f.get("sections") or []}
    return snap


def roster_changes(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any] | None:
    """Who joined or left each study section's roster (standing or temporary) between snapshots."""
    if "reviewers" not in after:
        return None
    br, ar = before.get("reviewers") or {}, after["reviewers"]
    sections = []
    for sec in after.get("ss_sections") or []:
        b = {k: v["sections"][sec] for k, v in br.items() if sec in v["sections"]}
        a = {k: v["sections"][sec] for k, v in ar.items() if sec in v["sections"]}
        if sec not in (before.get("ss_sections") or []):
            sections.append({"section": sec, "new_section": True, "n": len(a), "joined": [], "left": [], "role": []})
            continue
        sections.append({
            "section": sec, "new_section": False, "n": len(a),
            "joined": sorted((ar[k]["name"], a[k]) for k in set(a) - set(b)),
            "left": sorted((br[k]["name"], b[k]) for k in set(b) - set(a)),
            "role": sorted((ar[k]["name"], b[k], a[k]) for k in set(a) & set(b) if a[k] != b[k])})
    dropped = sorted(set(before.get("ss_sections") or []) - set(after.get("ss_sections") or []))
    return {"sections": sections, "sections_dropped": dropped,
            "recommended_before": before.get("ss_recommended"), "recommended_after": after.get("ss_recommended"),
            "scores_before": before.get("ss_scores") or {}, "scores_after": after.get("ss_scores") or {}}


def diff(before: dict[str, Any], after: dict[str, Any], started_at: str | None = None) -> dict[str, Any]:
    """Compare two snapshots."""
    bp, ap = before.get("portfolios") or {}, after.get("portfolios") or {}
    portfolios = []
    for pid in sorted(set(bp) | set(ap)):
        b, a = bp.get(pid), ap.get(pid)
        if b and not a:
            portfolios.append({"id": pid, "label": b["label"], "status": "dropped",
                               "n_before": b["n_grants"], "n_after": None})
            continue
        if a and not b:
            portfolios.append({"id": pid, "label": a["label"], "status": "new", "n_before": None,
                               "n_after": a["n_grants"], "new_grants": sorted(a["grants"].items())})
            continue
        new = sorted((k, a["grants"][k]) for k in set(a["grants"]) - set(b["grants"]))
        gone = sorted((k, b["grants"][k]) for k in set(b["grants"]) - set(a["grants"]))
        d_award = (a.get("total_award") or 0) - (b.get("total_award") or 0)
        portfolios.append({
            "id": pid, "label": a["label"], "status": "changed" if (new or gone or abs(d_award) >= 1) else "unchanged",
            "n_before": b["n_grants"], "n_after": a["n_grants"], "new_grants": new, "gone_grants": gone,
            "award_before": b.get("total_award"), "award_after": a.get("total_award"),
        })
    bs, as_ = set(before.get("selected_officers") or []), set(after.get("selected_officers") or [])
    bm, am = before.get("modules") or {}, after.get("modules") or {}
    moves = [{"po_key": k, "from": bm[k]["name"], "to": am[k]["name"]}
             for k in sorted(set(bm) & set(am)) if bm[k]["module"] != am[k]["module"]]
    work = {"summaries_redone": 0, "digests_run": 0, "digests_cached": 0, "syntheses_run": 0, "syntheses_cached": 0}
    for pid, s in (after.get("summaries") or {}).items():
        if started_at and (s.get("generated_at") or "") < started_at:
            continue  # not re-summarised in this refresh
        t = s.get("timing") or {}
        work["summaries_redone"] += 1
        work["digests_run"] += t.get("digests_run") or 0
        work["digests_cached"] += t.get("digests_from_cache") or 0
        work["syntheses_cached" if t.get("synthesis_from_cache") else "syntheses_run"] += 1
    return {
        "before_taken_at": before.get("taken_at"), "after_taken_at": after.get("taken_at"),
        "first_run": not bp, "portfolios": portfolios,
        "officers_added": sorted(as_ - bs), "officers_removed": sorted(bs - as_),
        "atlas_new_officers": sorted(set(am) - set(bm)), "module_moves": moves,
        "module_names_before": sorted({v["name"] for v in bm.values()}),
        "module_names_after": sorted({v["name"] for v in am.values()}),
        "llm_work": work,
        "study_section": roster_changes(before, after),
    }


def _money(x) -> str:
    return "n/a" if x is None else f"${x / 1e6:,.1f}M"


def render_markdown(report: dict[str, Any], meta: dict[str, Any]) -> str:
    ps = report["portfolios"]
    changed = [p for p in ps if p["status"] != "unchanged"]
    w = report["llm_work"]
    lines = [
        "# Refresh report", "",
        f"- **Config:** `{meta.get('config')}` · **started** {meta.get('started_at')} · "
        f"**finished** {meta.get('finished_at')} · **status:** {meta.get('status')}",
        f"- **Portfolios:** {len(ps)} ({len(changed)} changed, {len(ps) - len(changed)} unchanged)",
        f"- **Model work:** {w['summaries_redone']} summaries re-run; {w['digests_run']} grant digests run, "
        f"{w['digests_cached']} from cache; {w['syntheses_run']} syntheses run, {w['syntheses_cached']} from cache",
        "",
    ]
    if report["first_run"]:
        lines += ["_First refresh of this results folder: everything below is new._", ""]
    if report["officers_added"] or report["officers_removed"]:
        lines += ["## Matchmaker selection", ""]
        lines += [f"- **Now selected:** {o}" for o in report["officers_added"]]
        lines += [f"- **No longer selected:** {o}" for o in report["officers_removed"]]
        lines.append("")
    lines += ["## Portfolios", "", "| Portfolio | Status | Active grants | Latest-FY award | New | No longer listed |",
              "|---|---|---|---|---|---|"]
    order = {"new": 0, "changed": 1, "dropped": 2, "unchanged": 3}
    for p in sorted(ps, key=lambda p: (order[p["status"]], p["label"] or "")):
        n = (f"{p['n_before']} → {p['n_after']}" if p.get("n_before") is not None and p.get("n_after") is not None
             else str(p.get("n_after") if p.get("n_after") is not None else p.get("n_before")))
        aw = (f"{_money(p.get('award_before'))} → {_money(p.get('award_after'))}"
              if p["status"] == "changed" else "")
        lines.append(f"| {p['label']} | {p['status']} | {n} | {aw} | {len(p.get('new_grants') or [])} | "
                     f"{len(p.get('gone_grants') or [])} |")
    for p in changed:
        if not (p.get("new_grants") or p.get("gone_grants")) or p["status"] == "new":
            continue
        lines += ["", f"### {p['label']}", ""]
        lines += [f"- **New:** {k} — {t}" for k, t in p.get("new_grants") or []]
        lines += [f"- **No longer listed** (ended or reassigned): {k} — {t}" for k, t in p.get("gone_grants") or []]
    if report["module_moves"] or report["atlas_new_officers"]:
        lines += ["", "## Officer network", ""]
        lines += [f"- **Moved:** {m['po_key']}: {m['from']} → {m['to']}" for m in report["module_moves"]]
        lines += [f"- **New in the atlas:** {k}" for k in report["atlas_new_officers"]]
    if report["module_names_after"]:
        lines += ["", f"Modules now: {'; '.join(report['module_names_after'])}"]
    ss = report.get("study_section")
    if ss:
        lines += ["", "## Study-section rosters", ""]
        rb, ra = ss.get("recommended_before"), ss.get("recommended_after")
        if ra:
            lines.append(f"- **Recommended section:** {ra}" + (f" (was {rb})" if rb and rb != ra else "")
                         + "".join(f"; {k} score {ss['scores_before'].get(k, 0):.2f} → {v:.2f}"
                                   for k, v in ss["scores_after"].items()
                                   if k in ss["scores_before"] and abs(ss["scores_before"][k] - v) >= 0.01))
        for x in ss["sections_dropped"]:
            lines.append(f"- **{x}** is no longer among the selected sections")
        for x in ss["sections"]:
            if x["new_section"]:
                lines.append(f"- **{x['section']}**: newly selected ({x['n']} members)")
                continue
            if not (x["joined"] or x["left"] or x["role"]):
                lines.append(f"- **{x['section']}**: no roster changes ({x['n']} members)")
                continue
            lines.append(f"- **{x['section']}** ({x['n']} members):")
            lines += [f"  - joined: {n} ({r})" for n, r in x["joined"]]
            lines += [f"  - left: {n} (was {r})" for n, r in x["left"]]
            lines += [f"  - {n}: {r0} → {r1}" for n, r0, r1 in x["role"]]
    return "\n".join(lines) + "\n"


def write_report(out_dir: str | Path, report: dict[str, Any], meta: dict[str, Any]) -> Path:
    out = Path(out_dir)
    hist = out / "refresh_reports"
    hist.mkdir(parents=True, exist_ok=True)
    stamp = (meta.get("started_at") or datetime.now(timezone.utc).isoformat()).replace(":", "").replace("+0000", "")[:15]
    md = render_markdown(report, meta)
    (out / "refresh_report.md").write_text(md, encoding="utf-8")
    (hist / f"{stamp}.md").write_text(md, encoding="utf-8")
    (hist / f"{stamp}.json").write_text(json.dumps({"meta": meta, "report": report}, indent=2), encoding="utf-8")
    return out / "refresh_report.md"
