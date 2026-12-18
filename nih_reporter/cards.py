"""Study flashcards for program officer (and other) portfolios, and for study-section
reviewers (``kind == "reviewer"``: front with roster role, grants and recent papers; back with
expertise, methods, recent directions, gaps and what they are likely to ask).

Each card has two sides, rendered from one HTML template at a fixed size
(default 1920x1080 px = a 16:9 PowerPoint slide):
  front  name, institute, contact, facts and charts (from data only) and the cue
         "What does this officer fund?"
  back   focus, core questions, models & approaches, themes, example grants, quiz

Facts (counts, dollars, years, organisations, email) come only from the data.
The text content is written by the local LLM from the existing portfolio summary,
then validated (list lengths trimmed, grant IDs checked against the portfolio).

The same HTML fragment (``card_fragment``) is reused by the officer network viewer.
"""

from __future__ import annotations

import html
import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from .landscape import _sha256
from .llm import LLMError, OllamaClient
from .pipeline import read_json, write_json
from .queries import slugify
from .summarize import GRANT_ID_RE, REPO_ROOT, Prompt

log = logging.getLogger(__name__)

SCHEMA_VERSION = 1
DEFAULT_PROMPT = REPO_ROOT / "workflow" / "prompts" / "flashcard.txt"
DEFAULT_SIZE = (1920, 1080)
KINDS = {"po": "program_officer", "opp": "opportunity", "txt": "text", "group": "group", "rv": "reviewer"}
REVIEWER_PROMPT = REPO_ROOT / "workflow" / "prompts" / "reviewer_flashcard.txt"
REVIEWER_LIMITS = {"core_questions": (3, 5), "models_approaches": (5, 8), "themes": (3, 5),
                   "recent_directions": (2, 4), "gaps": (2, 4), "will_ask": (3, 5)}
LIMITS = {"core_questions": (3, 5), "models_approaches": (5, 8), "themes": (3, 5),
          "example_grants": (2, 3), "quiz": (3, 5)}
MAX_SYNTHESIS_CHARS = 12000
MAX_DIGEST_CHARS = 14000


class CardError(RuntimeError):
    pass


# ------------------------------------------------------------------ helpers

def portfolio_kind(portfolio_id: str) -> str:
    return KINDS.get(portfolio_id.split("_", 1)[0], "other")


def po_key(portfolio_id: str) -> str | None:
    """'po_pazin_michael' -> 'pazin_michael' (the atlas key); None for non-officers."""
    return portfolio_id[3:] if portfolio_id.startswith("po_") else None


def load_emails(matchmaker_dir: str | Path | None) -> dict[str, str]:
    """{po_key: email} from matchmaker/program_officers_all.tsv, if present."""
    if not matchmaker_dir:
        return {}
    path = Path(matchmaker_dir) / "program_officers_all.tsv"
    if not path.exists():
        return {}
    df = pd.read_csv(path, sep="\t", dtype=str).fillna("")
    out = {}
    for r in df.itertuples():
        if getattr(r, "email", "") and r.last_name:
            out[slugify(f"{r.last_name} {r.first_name}")] = r.email
    return out


def _money(x: float | None) -> str:
    if x is None:
        return "n/a"
    if x >= 1e6:
        return f"${x / 1e6:,.1f}M"
    if x >= 1e3:
        return f"${x / 1e3:,.0f}K"
    return f"${x:,.0f}"


def _esc(x: Any) -> str:
    return html.escape("" if x is None else str(x))


# ------------------------------------------------------------------ content

def card_facts(summary: dict[str, Any], emails: dict[str, str] | None = None) -> tuple[dict, dict]:
    """(officer, facts) from the summary's overview - never from the LLM."""
    ov, s = summary["overview"], summary["portfolio"]
    pid = s.get("portfolio_id") or ""
    retrieved = s.get("retrieved_at") or ""
    ref_year = int(retrieved[:4]) if retrieved[:4].isdigit() else datetime.now(timezone.utc).year
    years = {y: n for y, n in (ov.get("project_end_years") or {}).items() if str(y).isdigit()}
    institutes = list((ov.get("institutes") or {}).keys())
    officer = {
        "name": s.get("label") or s.get("searched_for"),
        "institute": institutes[0] if institutes else None,
        "email": (emails or {}).get(po_key(pid) or "", None),
    }
    facts = {
        "n_grants": ov.get("n_grants", 0),
        "total_award_latest_fy": ov.get("total_award_latest_fy"),
        "activity_codes": ov.get("activity_codes") or {},
        "project_end_years": dict(sorted(years.items())),
        "ending_by_year": ref_year + 1,
        "ending_within_2y": sum(n for y, n in years.items() if int(y) <= ref_year + 1),
        "top_organizations": list((ov.get("organizations") or {}).keys())[:3],
        "institutes": ov.get("institutes") or {},
        "retrieved_at": retrieved or None,
    }
    return officer, facts


def _facts_text(officer: dict, facts: dict) -> str:
    codes = "; ".join(f"{k} ({v})" for k, v in list(facts["activity_codes"].items())[:8])
    return "\n".join([
        f"- Officer/portfolio: {officer['name']} ({officer.get('institute') or 'n/a'})",
        f"- Active grants: {facts['n_grants']}; latest-FY award {_money(facts['total_award_latest_fy'])}",
        f"- Grant types: {codes or 'n/a'}",
        f"- Top organizations: {'; '.join(facts['top_organizations']) or 'n/a'}",
    ])


def _digests_text(summary: dict[str, Any], limit: int = MAX_DIGEST_CHARS) -> str:
    blocks, size = [], 0
    for d in summary.get("grant_digests") or []:
        parts = [f"[{d['core_project_num']}] {d.get('title') or ''}"]
        if d.get("research_question"):
            parts.append(f"  Q: {d['research_question']}")
        if d.get("approach"):
            parts.append(f"  Approach: {d['approach']}")
        models = d.get("model_systems") or []
        if models:
            parts.append(f"  Models: {'; '.join(map(str, models))}")
        block = "\n".join(parts)
        if size + len(block) > limit:
            blocks.append(f"... ({len(summary['grant_digests']) - len(blocks)} more grants not shown)")
            break
        blocks.append(block)
        size += len(block)
    return "\n".join(blocks)


def _synthesis_text(summary: dict[str, Any], limit: int = MAX_SYNTHESIS_CHARS) -> str:
    text = summary.get("synthesis_markdown") or ""
    return text if len(text) <= limit else text[:limit] + "\n..."


def _words(text: str, n: int) -> str:
    w = str(text).split()
    return " ".join(w[:n]) + ("…" if len(w) > n else "")


def _str_list(v: Any) -> list[str]:
    if isinstance(v, str):
        v = [v]
    return [" ".join(str(x).split()) for x in (v or []) if str(x).strip()]


def validate_content(raw: dict[str, Any], known_ids: set[str]) -> tuple[dict[str, Any], list[str]]:
    """Coerce the model's reply into the card schema; trim over-long lists.
    Returns (content, grant IDs cited that are not in the portfolio)."""
    content: dict[str, Any] = {"focus": _words(" ".join(str(raw.get("focus") or "").split()), 45)}
    for key in ("core_questions", "models_approaches", "themes"):
        content[key] = _str_list(raw.get(key))[:LIMITS[key][1]]
    examples = []
    for e in raw.get("example_grants") or []:
        if isinstance(e, dict) and e.get("id"):
            examples.append({"id": str(e["id"]).strip(), "title": _words(e.get("title") or "", 20),
                             "why": _words(e.get("why") or "", 25)})
    quiz = []
    for q in raw.get("quiz") or []:
        if isinstance(q, dict) and q.get("q") and q.get("a"):
            quiz.append({"q": " ".join(str(q["q"]).split()), "a": _words(q["a"], 30)})
    content["quiz"] = quiz[:LIMITS["quiz"][1]]

    cited = set(GRANT_ID_RE.findall(json.dumps(raw)))
    unknown = sorted(cited - known_ids)
    # keep only real portfolio grants as examples
    content["example_grants"] = [e for e in examples if e["id"] in known_ids][:LIMITS["example_grants"][1]]
    for key, (lo, _) in LIMITS.items():
        if len(content[key]) < lo:
            log.warning("Card: only %d %s (expected at least %d)", len(content[key]), key, lo)
    return content, unknown


def reviewer_facts(summary: dict[str, Any]) -> tuple[dict, dict]:
    """(person, facts) for a reviewer card, from the reviewer summary - never from the LLM."""
    r, ov = summary["reviewer"], summary["overview"]
    papers = summary.get("papers") or []
    senior = [p for p in papers if p.get("role") in ("first", "last")]
    recent = (senior + [p for p in papers if p not in senior])[:4]
    recent.sort(key=lambda p: (p.get("date") or "", p.get("pmid") or ""), reverse=True)
    person = {"name": r.get("name"), "institute": r.get("institution"), "email": None,
              "role_line": r.get("role_line"), "sections": [x["section"] for x in r.get("sections") or []]}
    facts = {
        "n_grants": ov.get("n_grants", 0), "total_award_latest_fy": ov.get("total_award_latest_fy"),
        "activity_codes": ov.get("activity_codes") or {}, "n_papers": ov.get("n_papers", len(papers)),
        "n_first_or_senior": ov.get("n_first_or_senior", len(senior)),
        "papers_by_year": ov.get("papers_by_year") or {},
        "recent_papers": [{k: p.get(k) for k in ("pmid", "title", "journal", "year", "role")} for p in recent],
        "match": r.get("match") or {}, "profile_id": r.get("profile_id"),
        "retrieved_at": summary["portfolio"].get("retrieved_at"),
    }
    return person, facts


def validate_reviewer_content(raw: dict[str, Any]) -> dict[str, Any]:
    content: dict[str, Any] = {"focus": _words(" ".join(str(raw.get("focus") or "").split()), 45)}
    for key, (lo, hi) in REVIEWER_LIMITS.items():
        content[key] = _str_list(raw.get(key))[:hi]
        if len(content[key]) < lo:
            log.warning("Reviewer card: only %d %s (expected at least %d)", len(content[key]), key, lo)
    return content


def build_reviewer_card(summary_path: str | Path, cfg: dict[str, Any], client: OllamaClient | None = None,
                        cache_dir: str | Path | None = None) -> dict[str, Any]:
    """Card JSON for one reviewer summary (reviewers.summarize_reviewer).
    cfg: {"ollama": {...}, "reviewer_prompt": path}."""
    import hashlib

    summary_path = Path(summary_path)
    summary = read_json(summary_path)
    pid = summary["portfolio"].get("portfolio_id") or summary_path.stem
    person, facts = reviewer_facts(summary)
    client = client or OllamaClient.from_config(cfg.get("ollama") or {})
    if summary.get("grant_digests") or summary.get("papers"):
        prompt_path = Path(cfg.get("reviewer_prompt") or REVIEWER_PROMPT)
        if not prompt_path.is_absolute() and not prompt_path.exists() and (REPO_ROOT / prompt_path).exists():
            prompt_path = REPO_ROOT / prompt_path
        facts_text = "\n".join([
            f"- Member: {person['name']} ({person.get('institute') or 'n/a'})",
            f"- Study sections: {person.get('role_line') or 'n/a'}",
            f"- NIH grants as PI: {facts['n_grants']}; papers: {facts['n_papers']} "
            f"({facts['n_first_or_senior']} first or senior author)"])
        system, user = Prompt(prompt_path).render(reviewer=person["name"], facts=facts_text,
                                                  synthesis=_synthesis_text(summary))
        key = hashlib.sha256(json.dumps([client.content_key(), system, user]).encode()).hexdigest()
        cfile = Path(cache_dir) / f"{pid}.json" if cache_dir else None
        cached = read_json(cfile) if cfile and cfile.exists() else None
        if cached and cached.get("cache_key") == key:
            raw = cached["reply"]
        else:
            log.info("Card for %s with model %s", pid, client.model)
            try:
                raw = client.chat_json(system, user)
            except (LLMError, ValueError) as err:
                raise CardError(f"Could not get card content for {pid}: {err}") from err
            if cfile:
                write_json({"cache_key": key, "model": client.model, "reply": raw}, cfile)
        content = validate_reviewer_content(raw)
    else:
        content = {"focus": "No NIH grants or recent papers were found for this member.",
                   **{k: [] for k in REVIEWER_LIMITS}}
    return {
        "schema_version": SCHEMA_VERSION, "portfolio_id": pid, "kind": "reviewer", "officer": person,
        "facts": facts, "content": content,
        "cited_ids_not_in_portfolio": summary.get("cited_ids_not_in_portfolio") or [],
        "source": {"summary_file": str(summary_path), "summary_sha256": _sha256(summary_path),
                   "summary_md": str(summary_path.with_suffix(".md")), "model": client.model,
                   "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds")},
    }


def build_card(summary_path: str | Path, cfg: dict[str, Any], client: OllamaClient | None = None,
               emails: dict[str, str] | None = None, cache_dir: str | Path | None = None) -> dict[str, Any]:
    """Make the card JSON for one portfolio summary (or reviewer summary).

    cfg: {"ollama": {...}, "prompt": path} - the summarize.ollama settings are used.
    """
    summary_path = Path(summary_path)
    summary = read_json(summary_path)
    if summary.get("kind") == "reviewer":
        return build_reviewer_card(summary_path, cfg, client, cache_dir)
    s = summary["portfolio"]
    pid = s.get("portfolio_id") or summary_path.stem
    officer, facts = card_facts(summary, emails)
    client = client or OllamaClient.from_config(cfg.get("ollama") or {})

    prompt_path = Path(cfg.get("prompt") or DEFAULT_PROMPT)
    if not prompt_path.is_absolute() and not prompt_path.exists() and (REPO_ROOT / prompt_path).exists():
        prompt_path = REPO_ROOT / prompt_path
    prompt = Prompt(prompt_path)
    system, user = prompt.render(
        portfolio=officer["name"], portfolio_type=s.get("query_type", "").replace("_", " "),
        facts=_facts_text(officer, facts), synthesis=_synthesis_text(summary),
        digests=_digests_text(summary))
    known = {d["core_project_num"] for d in summary.get("grant_digests") or []}

    log.info("Card for %s with model %s", pid, client.model)
    if known:
        # cache the model's reply by everything it depends on (prompt text, model
        # settings), so a refresh with an unchanged summary doesn't call the model again
        import hashlib
        key = hashlib.sha256(json.dumps([client.content_key(), system, user]).encode()).hexdigest()
        cfile = Path(cache_dir) / f"{pid}.json" if cache_dir else None
        cached = read_json(cfile) if cfile and cfile.exists() else None
        if cached and cached.get("cache_key") == key:
            raw = cached["reply"]
            log.info("Card text for %s unchanged: from cache", pid)
        else:
            try:
                raw = client.chat_json(system, user)
            except (LLMError, ValueError) as err:
                raise CardError(f"Could not get card content for {pid}: {err}") from err
            if cfile:
                write_json({"cache_key": key, "model": client.model, "reply": raw}, cfile)
        content, unknown = validate_content(raw, known)
    else:
        content = {"focus": "No active grants matched this search.", "core_questions": [],
                   "models_approaches": [], "themes": [], "example_grants": [], "quiz": []}
        unknown = []
    # titles for example grants come from the data, not the model
    titles = {d["core_project_num"]: d.get("title") for d in summary.get("grant_digests") or []}
    for e in content["example_grants"]:
        e["full_title"] = titles.get(e["id"])

    return {
        "schema_version": SCHEMA_VERSION,
        "portfolio_id": pid,
        "kind": portfolio_kind(pid),
        "officer": officer,
        "facts": facts,
        "content": content,
        "cited_ids_not_in_portfolio": unknown,
        "source": {
            "summary_file": str(summary_path),
            "summary_sha256": _sha256(summary_path),
            "summary_md": str(summary_path.with_suffix(".md")),
            "model": client.model,
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        },
    }


# ------------------------------------------------------------------ charts (inline SVG)

PALETTE = ["#2563eb", "#0d9488", "#7c3aed", "#db2777", "#ea580c", "#65a30d", "#0891b2", "#9333ea"]


def svg_bar(counts: dict[str, int], width: int = 700, height: int = 260, top: int = 6,
            title: str = "") -> str:
    """Horizontal bar chart of the largest counts."""
    items = sorted(counts.items(), key=lambda kv: -kv[1])[:top]
    if not items:
        return f'<svg class="chart" width="{width}" height="{height}"></svg>'
    vmax = max(v for _, v in items)
    label_w, pad = 120, 8
    bar_h = min(44, (height - pad * (len(items) + 1)) / len(items))
    parts = [f'<svg class="chart" width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
             f'role="img" aria-label="{_esc(title)}">']
    for i, (k, v) in enumerate(items):
        y = pad + i * (bar_h + pad)
        w = max(4, (width - label_w - 80) * v / vmax)
        parts.append(f'<text x="{label_w - 12}" y="{y + bar_h * 0.68}" text-anchor="end" '
                     f'class="lbl">{_esc(k)}</text>')
        parts.append(f'<rect x="{label_w}" y="{y}" width="{w}" height="{bar_h}" rx="6" '
                     f'fill="{PALETTE[i % len(PALETTE)]}"/>')
        parts.append(f'<text x="{label_w + w + 12}" y="{y + bar_h * 0.68}" class="val">{v}</text>')
    parts.append("</svg>")
    return "".join(parts)


def svg_timeline(years: dict[str, int], soon_year: int, width: int = 700, height: int = 230,
                 base_color: str = "#94a3b8") -> str:
    """Column chart of grants by project end year; years up to soon_year are highlighted."""
    items = sorted((int(y), n) for y, n in years.items())
    if not items:
        return f'<svg class="chart" width="{width}" height="{height}"></svg>'
    vmax = max(n for _, n in items)
    n = len(items)
    gap = 12
    col_w = min(90, (width - gap * (n + 1)) / n)
    base = height - 40
    parts = [f'<svg class="chart" width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
             f'role="img" aria-label="grants by end year">']
    for i, (y, c) in enumerate(items):
        x = gap + i * (col_w + gap)
        h = max(4, (base - 34) * c / vmax)
        color = "#ea580c" if y <= soon_year else base_color
        parts.append(f'<rect x="{x}" y="{base - h}" width="{col_w}" height="{h}" rx="6" fill="{color}"/>')
        parts.append(f'<text x="{x + col_w / 2}" y="{base - h - 8}" text-anchor="middle" class="val">{c}</text>')
        parts.append(f'<text x="{x + col_w / 2}" y="{base + 28}" text-anchor="middle" class="lbl">{y}</text>')
    parts.append("</svg>")
    return "".join(parts)


# ------------------------------------------------------------------ HTML

ASSETS = Path(__file__).resolve().parent / "assets"


def _font_css() -> str:
    """The card font (Inter, OFL) embedded as base64 so every machine measures
    and wraps text identically, with no system fonts needed."""
    import base64

    faces = [("inter-latin-wght-normal.woff2",
              "U+0000-00FF,U+0131,U+0152-0153,U+02BB-02BC,U+02C6,U+02DA,U+02DC,U+0304,U+0308,"
              "U+0329,U+2000-206F,U+20AC,U+2122,U+2191,U+2193,U+2212,U+2215,U+FEFF,U+FFFD"),
             ("inter-latin-ext-wght-normal.woff2",
              "U+0100-02BA,U+02BD-02C5,U+02C7-02CC,U+02CE-02D7,U+02DD-02FF,U+0304,U+0308,U+0329,"
              "U+1D00-1DBF,U+1E00-1E9F,U+1EF2-1EFF,U+2020,U+20A0-20AB,U+20AD-20C0,U+2113,"
              "U+2C60-2C7F,U+A720-A7FF")]
    out = []
    for fname, rng in faces:
        path = ASSETS / "fonts" / fname
        if path.exists():
            b64 = base64.b64encode(path.read_bytes()).decode()
            out.append(f"@font-face{{font-family:'NRInter';font-style:normal;font-display:block;"
                       f"font-weight:100 900;src:url(data:font/woff2;base64,{b64}) format('woff2');"
                       f"unicode-range:{rng}}}")
    return "\n".join(out)


FONT_CSS = _font_css()

# Each text area marked .fit gets the largest font size (between data-max and
# data-min px) at which ALL of its text fits its box: the browser measures the
# wrapped lines, so sentences are never cut off. Only if the text still doesn't
# fit at data-min is it marked .clamped (and reported by render_cards).
FIT_JS = r"""
function nrFit(root){
  var els=(root||document).querySelectorAll('.nrcard .fit'), clamped=[];
  els.forEach(function(el){
    var max=+el.dataset.max, min=+el.dataset.min, s=max;
    el.classList.remove('clamped'); el.style.fontSize=s+'px';
    function over(){return el.scrollHeight>el.clientHeight+1||el.scrollWidth>el.clientWidth+1;}
    while(over()&&s>min){s=Math.max(min,s-0.5); el.style.fontSize=s+'px';}
    el.dataset.fitted=s;
    if(over()){el.classList.add('clamped'); clamped.push(el.dataset.field||'?');}
  });
  return clamped;
}
"""

CARD_CSS = """
.nrcard{box-sizing:border-box;width:1920px;height:1080px;overflow:hidden;position:relative;
 font-family:NRInter,Inter,"Helvetica Neue",Arial,"DejaVu Sans",sans-serif;color:#0f172a;background:#ffffff;
 display:flex;flex-direction:column;-webkit-font-smoothing:antialiased}
.nrcard .stat b,.nrcard .chart text{font-feature-settings:"tnum" 1}
.nrcard *{box-sizing:border-box}
.nrcard .fit{overflow:hidden;min-height:0;min-width:0}
.nrcard .band{background:linear-gradient(90deg,#1e3a8a,#2563eb);color:#fff;padding:40px 72px 30px;
 height:244px;flex:none;display:flex;flex-direction:column}
.nrcard .kind{font-size:24px;letter-spacing:.14em;text-transform:uppercase;opacity:.8;margin:0 0 4px;flex:none}
.nrcard .name{font-weight:800;line-height:1.08;margin:0}
.nrcard .band .name.fit{height:96px;flex:none}
.nrcard .sub{font-size:30px;margin:10px 0 0;opacity:.92;flex:none;white-space:nowrap;overflow:hidden;
 text-overflow:ellipsis}
.nrcard .body{flex:1;display:flex;gap:56px;padding:40px 72px 0;min-height:0}
.nrcard .col{flex:1;min-width:0;display:flex;flex-direction:column;min-height:0}
.nrcard .col > .fit{flex:1 1 auto}
.nrcard h3{font-size:24px;letter-spacing:.12em;text-transform:uppercase;color:#2563eb;margin:0 0 14px;flex:none}
.nrcard .stats{display:flex;gap:24px;margin-bottom:30px;flex:none}
.nrcard .stat{flex:1;background:#f1f5f9;border-radius:20px;padding:20px 26px}
.nrcard .stat b{display:block;font-size:54px;font-weight:800;line-height:1.1}
.nrcard .stat span{font-size:24px;color:#475569}
.nrcard .chart{flex:none}
.nrcard .chart .lbl{font-size:24px;fill:#334155}
.nrcard .chart .val{font-size:24px;font-weight:700;fill:#0f172a}
.nrcard .orgs{color:#334155;line-height:1.4;margin:0;padding-left:1.1em}
.nrcard .cue{margin:auto 72px 56px;border:4px dashed #93c5fd;border-radius:28px;padding:30px 44px;
 font-size:52px;font-weight:700;color:#1e3a8a;text-align:center;background:#eff6ff;flex:none}
.nrcard .cue small{display:block;font-size:28px;font-weight:500;color:#475569;margin-top:10px}
.nrcard.back .band{padding:24px 72px 20px;height:196px}
.nrcard.back .name{font-size:46px;flex:none;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.nrcard .focus{line-height:1.3;margin:8px 0 0;font-weight:500;flex:1 1 auto}
.nrcard.back .body{padding-top:26px;gap:48px}
.nrcard ol{margin:0;padding-left:1.4em;line-height:1.3}
.nrcard ol li{margin-bottom:.45em}
.nrcard .chips{display:flex;flex-wrap:wrap;gap:.42em;align-content:flex-start}
.nrcard .chip{font-size:1em;line-height:1.25;padding:.28em .72em;border-radius:1em;background:#ccfbf1;
 color:#115e59;font-weight:600;max-width:100%}
.nrcard .chip.theme{background:#ede9fe;color:#5b21b6}
.nrcard .lower{display:flex;gap:48px;padding:18px 72px 0;height:372px;flex:none;
 border-top:2px solid #e2e8f0;margin:0 0 50px}
.nrcard .lower .col.q{flex:1.3}
.nrcard .ex{line-height:1.3;margin:0 0 .55em}
.nrcard .ex .id{font-weight:700;background:#f1f5f9;padding:.05em .35em;border-radius:.3em;color:#1e3a8a}
.nrcard .qa{line-height:1.28;margin:0 0 .5em}
.nrcard .qa b{color:#7c3aed}
.nrcard .foot{position:absolute;left:72px;right:72px;bottom:18px;font-size:18px;color:#94a3b8;
 display:flex;justify-content:space-between;gap:24px}
.nrcard .warn{color:#b45309}
.nrcard .body.withimg{padding-top:30px;gap:48px}
.nrcard .body.withimg .stats{margin-bottom:14px}
.nrcard .col > .orgline.fit{height:60px;flex:none;color:#334155;line-height:1.3;margin-bottom:8px}
.nrcard .orgline b{color:#2563eb;letter-spacing:.06em;text-transform:uppercase;font-size:.85em;margin-right:.4em}
.nrcard .body.withimg h3{margin:4px 0 8px}
.nrcard .col.illus{position:relative;border-radius:28px;overflow:hidden;background:#e2e8f0;flex:0 0 46%}
.nrcard .col.illus img{width:100%;height:100%;object-fit:cover;display:block}
.nrcard .illus-cap{position:absolute;right:14px;bottom:12px;font-size:16px;color:#fff;
 background:rgba(15,23,42,.55);padding:3px 10px;border-radius:999px}
.nrcard .cue.slim{margin:22px 72px 50px;padding:20px 40px;font-size:46px}
.nrcard .cue.slim small{font-size:24px;margin-top:6px}
.nrcard .clamped{box-shadow:inset 0 -14px 10px -10px rgba(180,83,9,.6)}
.nrcard.reviewer .band{background:linear-gradient(90deg,#134e4a,#0f766e)}
.nrcard.reviewer h3{color:#0f766e}
.nrcard.reviewer .cue{border-color:#5eead4;color:#134e4a;background:#f0fdfa}
.nrcard .paper{line-height:1.25;margin:0 0 .55em}
.nrcard .paper .yr{font-weight:700;color:#134e4a;margin-right:.35em}
.nrcard .paper .role{font-size:.8em;color:#64748b;margin-left:.35em}
.nrcard .lower.three .col{flex:1}
.nrcard .codes{font-size:26px;margin:.2em 0 0;color:#0f172a}
.nrcard h3.gap{margin-top:26px}
.nrcard ul.plain{margin:0;padding-left:1.1em;line-height:1.28}
.nrcard ul.plain li{margin-bottom:.4em}
"""


def _front_with_image(card: dict[str, Any]) -> str:
    """Front layout when the card has an AI illustration: facts and charts on the left,
    the picture filling the right column."""
    o, f, ill = card["officer"], card["facts"], card["illustration"]
    kind = card.get("kind", "program_officer").replace("_", " ")
    sub = " · ".join(x for x in [o.get("institute"), o.get("email")] if x)
    orgs = " · ".join(_esc(x) for x in f.get("top_organizations") or [])
    who = "this officer" if card.get("kind") == "program_officer" else "this portfolio"
    model = (ill.get("model") or "").split("/")[-1]
    return f"""
<div class="band"><p class="kind">{_esc(kind)}</p>
<div class="name fit" data-max="76" data-min="44" data-field="name">{_esc(o.get('name'))}</div>
<p class="sub">{_esc(sub)}</p></div>
<div class="body withimg">
 <div class="col">
  <div class="stats">
   <div class="stat"><b>{f.get('n_grants', 0)}</b><span>active grants</span></div>
   <div class="stat"><b>{_money(f.get('total_award_latest_fy'))}</b><span>latest fiscal year</span></div>
   <div class="stat"><b>{f.get('ending_within_2y', 0)}</b><span>ending by {f.get('ending_by_year')}</span></div>
  </div>
  <div class="orgline fit" data-max="22" data-min="15" data-field="organizations"><b>Top organizations</b> {orgs}</div>
  <h3>Grant types</h3>{svg_bar(f.get('activity_codes') or {}, width=840, height=158, title='grant types')}
  <h3>Project end years</h3>{svg_timeline(f.get('project_end_years') or {}, f.get('ending_by_year') or 0, width=840, height=150)}
 </div>
 <div class="col illus"><img src="{ill['data_uri']}" alt="illustration">
  <span class="illus-cap">AI illustration{(' · ' + _esc(model)) if model else ''}</span></div>
</div>
<div class="cue slim">What does {who} fund?<small>Core questions · models &amp; approaches · themes</small></div>
<div class="foot"><span>Data retrieved {_esc((f.get('retrieved_at') or '')[:10])}</span><span>NIH RePORTER Retriever</span></div>
"""


def _papers_html(f: dict[str, Any]) -> str:
    role = {"first": "first author", "last": "senior author", "middle": ""}
    return "".join(f'<p class="paper"><span class="yr">{_esc(p.get("year"))}</span>{_esc(p.get("title"))} '
                   f'<i>{_esc(p.get("journal"))}</i><span class="role">{_esc(role.get(p.get("role"), ""))}</span></p>'
                   for p in f.get("recent_papers") or []) or "<p>No papers found in the last years.</p>"


def _codes_text(codes: dict[str, int], top: int = 6) -> str:
    items = sorted(codes.items(), key=lambda kv: (-kv[1], kv[0]))
    txt = " · ".join(f"{_esc(k)} ({v})" for k, v in items[:top])
    if len(items) > top:
        txt += f" · +{len(items) - top} more"
    return txt or "No NIH grants as PI in this period"


def _front_reviewer(card: dict[str, Any]) -> str:
    o, f, ill = card["officer"], card["facts"], card.get("illustration") or {}
    match = f.get("match") or {}
    conf = "" if match.get("confidence") in (None, "high") else f" · RePORTER match: {match.get('confidence')} confidence"
    stats = f"""<div class="stats">
   <div class="stat"><b>{f.get('n_grants', 0)}</b><span>NIH grants as PI</span></div>
   <div class="stat"><b>{f.get('n_papers', 0)}</b><span>papers, last years</span></div>
   <div class="stat"><b>{f.get('n_first_or_senior', 0)}</b><span>as first or senior author</span></div>
  </div>"""
    years = f.get("papers_by_year") or {}
    head = f"""
<div class="band"><p class="kind">study-section reviewer</p>
<div class="name fit" data-max="76" data-min="44" data-field="name">{_esc(o.get('name'))}</div>
<p class="sub">{_esc(' · '.join(x for x in [o.get('institute'), o.get('role_line')] if x))}{_esc(conf)}</p></div>"""
    cue = ('<div class="cue{slim}">What will this reviewer look for?<small>Expertise · methods · recent directions '
           '· what they will ask</small></div>')
    foot = (f'<div class="foot"><span>Roster, NIH RePORTER and PubMed, retrieved {_esc((f.get("retrieved_at") or "")[:10])}'
            f'</span><span>NIH RePORTER Retriever</span></div>')
    if ill.get("data_uri"):
        model = (ill.get("model") or "").split("/")[-1]
        return head + f"""
<div class="body withimg">
 <div class="col">{stats}
  <h3>Papers by year</h3>{svg_timeline(years, 0, width=840, height=150, base_color='#0d9488')}
  <h3>Recent papers</h3><div class="fit" data-max="20" data-min="14" data-field="papers">{_papers_html(f)}</div>
 </div>
 <div class="col illus"><img src="{ill['data_uri']}" alt="illustration">
  <span class="illus-cap">AI illustration{(' · ' + _esc(model)) if model else ''}</span></div>
</div>""" + cue.format(slim=" slim") + foot
    return head + f"""
<div class="body">
 <div class="col">{stats}
  <h3>Papers by year</h3>{svg_timeline(years, 0, width=820, height=200, base_color='#0d9488')}
  <h3 class="gap">Grant types</h3><p class="codes">{_codes_text(f.get('activity_codes') or {})}</p>
 </div>
 <div class="col"><h3>Recent first / senior-author papers</h3>
  <div class="fit" data-max="26" data-min="16" data-field="papers">{_papers_html(f)}</div></div>
</div>""" + cue.format(slim="") + foot


def _back_reviewer(card: dict[str, Any]) -> str:
    o, c = card["officer"], card["content"]

    def ol(key):
        return "<ol>" + "".join(f"<li>{_esc(x)}</li>" for x in c.get(key) or []) + "</ol>"

    def ul(key):
        return '<ul class="plain">' + "".join(f"<li>{_esc(x)}</li>" for x in c.get(key) or []) + "</ul>"
    models = "".join(f'<span class="chip">{_esc(m)}</span>' for m in c.get("models_approaches") or [])
    themes = "".join(f'<span class="chip theme">{_esc(t)}</span>' for t in c.get("themes") or [])
    src = card.get("source") or {}
    warn = ""
    if card.get("cited_ids_not_in_portfolio"):
        warn = (f'<span class="warn">⚠ summary cited IDs not in this member\'s material: '
                f'{_esc(", ".join(card["cited_ids_not_in_portfolio"]))}</span>')
    return f"""
<div class="band"><p class="name">{_esc(o.get('name'))}</p>
<div class="focus fit" data-max="30" data-min="20" data-field="focus">{_esc(c.get('focus'))}</div></div>
<div class="body">
 <div class="col" style="flex:1.25"><h3>Questions their work asks</h3>
  <div class="fit" data-max="28" data-min="17" data-field="core_questions">{ol('core_questions')}</div></div>
 <div class="col"><h3>Methods &amp; models</h3>
  <div class="fit" data-max="25" data-min="16" data-field="models_approaches"><div class="chips">{models}</div></div></div>
 <div class="col" style="flex:.8"><h3>Expertise</h3>
  <div class="fit" data-max="25" data-min="16" data-field="themes"><div class="chips">{themes}</div></div></div>
</div>
<div class="lower three">
 <div class="col"><h3>Recent directions</h3>
  <div class="fit" data-max="24" data-min="15" data-field="recent_directions">{ul('recent_directions')}</div></div>
 <div class="col"><h3>Gaps in their work</h3>
  <div class="fit" data-max="24" data-min="15" data-field="gaps">{ul('gaps')}</div></div>
 <div class="col" style="flex:1.3"><h3>Likely to ask</h3>
  <div class="fit" data-max="24" data-min="15" data-field="will_ask">{ol('will_ask')}</div></div>
</div>
<div class="foot"><span>{warn or 'Generated by ' + _esc(src.get('model')) + ' from grant and paper abstracts. Do not contact reviewers about an application.'}</span>
<span>{_esc((src.get('generated_at') or '')[:10])}</span></div>
"""


def _front(card: dict[str, Any]) -> str:
    if card.get("kind") == "reviewer":
        return _front_reviewer(card)
    if (card.get("illustration") or {}).get("data_uri"):
        return _front_with_image(card)
    o, f = card["officer"], card["facts"]
    kind = card.get("kind", "program_officer").replace("_", " ")
    sub = " · ".join(x for x in [o.get("institute"), o.get("email")] if x)
    orgs = "".join(f"<li>{_esc(x)}</li>" for x in f.get("top_organizations") or [])
    who = "this officer" if card.get("kind") == "program_officer" else "this portfolio"
    return f"""
<div class="band"><p class="kind">{_esc(kind)}</p>
<div class="name fit" data-max="76" data-min="44" data-field="name">{_esc(o.get('name'))}</div>
<p class="sub">{_esc(sub)}</p></div>
<div class="body">
 <div class="col">
  <div class="stats">
   <div class="stat"><b>{f.get('n_grants', 0)}</b><span>active grants</span></div>
   <div class="stat"><b>{_money(f.get('total_award_latest_fy'))}</b><span>latest fiscal year</span></div>
   <div class="stat"><b>{f.get('ending_within_2y', 0)}</b><span>ending by {f.get('ending_by_year')}</span></div>
  </div>
  <h3>Grant types</h3>{svg_bar(f.get('activity_codes') or {}, width=820, height=250, title='grant types')}
 </div>
 <div class="col">
  <h3>Project end years</h3>{svg_timeline(f.get('project_end_years') or {}, f.get('ending_by_year') or 0, width=820, height=230)}
  <h3 style="margin-top:20px">Top organizations</h3>
  <div class="fit" data-max="26" data-min="17" data-field="organizations"><ul class="orgs">{orgs}</ul></div>
 </div>
</div>
<div class="cue">What does {who} fund?<small>Core questions · models &amp; approaches · themes</small></div>
<div class="foot"><span>Data retrieved {_esc((f.get('retrieved_at') or '')[:10])}</span><span>NIH RePORTER Retriever</span></div>
"""


def _back(card: dict[str, Any]) -> str:
    if card.get("kind") == "reviewer":
        return _back_reviewer(card)
    o, c = card["officer"], card["content"]
    qs = "".join(f"<li>{_esc(q)}</li>" for q in c.get("core_questions") or [])
    models = "".join(f'<span class="chip">{_esc(m)}</span>' for m in c.get("models_approaches") or [])
    themes = "".join(f'<span class="chip theme">{_esc(t)}</span>' for t in c.get("themes") or [])
    ex = "".join(f'<p class="ex"><span class="id">{_esc(e["id"])}</span> {_esc(e.get("full_title") or e.get("title"))}'
                 f'{" — <i>" + _esc(e.get("why")) + "</i>" if e.get("why") else ""}</p>'
                 for e in c.get("example_grants") or [])
    quiz = "".join(f'<p class="qa"><b>Q</b> {_esc(q["q"])} &nbsp;<b>A</b> {_esc(q["a"])}</p>'
                   for q in c.get("quiz") or [])
    src = card.get("source") or {}
    warn = ""
    if card.get("cited_ids_not_in_portfolio"):
        warn = (f'<span class="warn">⚠ model cited IDs not in this portfolio: '
                f'{_esc(", ".join(card["cited_ids_not_in_portfolio"]))}</span>')
    return f"""
<div class="band"><p class="name">{_esc(o.get('name'))}</p>
<div class="focus fit" data-max="30" data-min="20" data-field="focus">{_esc(c.get('focus'))}</div></div>
<div class="body">
 <div class="col" style="flex:1.25"><h3>Core questions</h3>
  <div class="fit" data-max="28" data-min="17" data-field="core_questions"><ol>{qs}</ol></div></div>
 <div class="col"><h3>Models &amp; approaches</h3>
  <div class="fit" data-max="25" data-min="16" data-field="models_approaches"><div class="chips">{models}</div></div></div>
 <div class="col" style="flex:.8"><h3>Themes</h3>
  <div class="fit" data-max="25" data-min="16" data-field="themes"><div class="chips">{themes}</div></div></div>
</div>
<div class="lower">
 <div class="col"><h3>Example grants</h3>
  <div class="fit" data-max="24" data-min="15" data-field="example_grants">{ex}</div></div>
 <div class="col q"><h3>Quiz yourself</h3>
  <div class="fit" data-max="24" data-min="15" data-field="quiz">{quiz}</div></div>
</div>
<div class="foot"><span>{warn or 'Generated by ' + _esc(src.get('model')) + ' from the portfolio summary; check against the grants.'}</span>
<span>{_esc((src.get('generated_at') or '')[:10])}</span></div>
"""


def card_fragment(card: dict[str, Any], side: str) -> str:
    """One side of the card as a self-contained <div> (needs CARD_CSS, FONT_CSS and
    FIT_JS's nrFit() to size the text)."""
    inner = _front(card) if side == "front" else _back(card)
    extra = " reviewer" if card.get("kind") == "reviewer" else ""
    return f'<div class="nrcard {side}{extra}">{inner}</div>'


def _page(body: str, size: tuple[int, int]) -> str:
    w, h = size
    scale = min(w / 1920, h / 1080)
    return f"""<!doctype html><html><head><meta charset="utf-8"><style>
{FONT_CSS}
html,body{{margin:0;padding:0;background:#fff}}
@page{{size:{w}px {h}px;margin:0}}
.pg{{width:{w}px;height:{h}px;overflow:hidden;page-break-after:always}}
.pg .nrcard{{transform:scale({scale});transform-origin:0 0}}
{CARD_CSS}</style><script>{FIT_JS}</script></head><body>{body}
<script>document.fonts.ready.then(function(){{nrFit();}});</script></body></html>"""


def card_page(card: dict[str, Any], side: str, size: tuple[int, int] = DEFAULT_SIZE) -> str:
    return _page(f'<div class="pg">{card_fragment(card, side)}</div>', size)


def card_document(card: dict[str, Any], size: tuple[int, int] = DEFAULT_SIZE) -> str:
    """Both sides as two pages (for the per-card PDF)."""
    return _page("".join(f'<div class="pg">{card_fragment(card, s)}</div>' for s in ("front", "back")), size)


# ------------------------------------------------------------------ rendering

FIT_NOW = "async () => { await document.fonts.ready; return nrFit(); }"


def render_cards(cards: Iterable[tuple[dict[str, Any], str | Path]],
                 size: tuple[int, int] = DEFAULT_SIZE) -> list[dict[str, Any]]:
    """Render each (card, output stem) to {stem}_front.png, {stem}_back.png, {stem}.pdf.

    Text is fitted to its box before each capture (see FIT_JS). Returns one dict per
    card with the file paths and ``clamped`` (fields that still didn't fit at the
    minimum font size; normally empty).

    Playwright's sync API refuses to run inside an asyncio event loop (Snakemake runs
    `run:` blocks inside one), so in that case the rendering happens on a worker thread.
    """
    import asyncio

    items = list(cards)
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return _render_cards(items, size)
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(_render_cards, items, size).result()


def _render_cards(cards: list[tuple[dict[str, Any], str | Path]],
                  size: tuple[int, int]) -> list[dict[str, Any]]:
    from . import browser as nrbrowser

    # Point Playwright at the env's browser folder before the Node driver spawns
    # (see browser.check). The driver is created at sync_playwright() entry and
    # inherits os.environ then; without this it defaults to ~/.cache and misses
    # the binary that `nih-reporter setup` installs into the env. Idempotent.
    nrbrowser.configure()
    try:
        from playwright.sync_api import sync_playwright
    except ImportError as err:
        raise CardError("Rendering cards needs Playwright: conda install -c conda-forge playwright "
                        "(it is in environment.yml)") from err
    w, h = size
    out = []
    with sync_playwright() as p:
        try:
            br = nrbrowser.launch(p)
        except nrbrowser.BrowserError as err:
            raise CardError(str(err)) from err
        page = br.new_page(viewport={"width": w, "height": h})
        for card, stem in cards:
            stem = Path(stem)
            stem.parent.mkdir(parents=True, exist_ok=True)
            files: dict[str, Any] = {"clamped": []}
            for side in ("front", "back"):
                page.set_content(card_page(card, side, size), wait_until="load")
                files["clamped"] += [f"{side}:{f}" for f in page.evaluate(FIT_NOW)]
                files[side] = stem.parent / f"{stem.name}_{side}.png"
                page.screenshot(path=str(files[side]), clip={"x": 0, "y": 0, "width": w, "height": h})
            page.set_content(card_document(card, size), wait_until="load")
            page.evaluate(FIT_NOW)
            files["pdf"] = stem.parent / f"{stem.name}.pdf"
            page.pdf(path=str(files["pdf"]), width=f"{w}px", height=f"{h}px", print_background=True)
            if files["clamped"]:
                log.warning("Card %s: text still too long at the smallest font size in %s",
                            card.get("portfolio_id"), ", ".join(files["clamped"]))
            out.append(files)
        br.close()
    return out


def _sort_key(card: dict[str, Any]) -> tuple:
    name = card["officer"].get("name") or card["portfolio_id"]
    if card.get("kind") == "reviewer":  # by study section, then last name
        secs = card["officer"].get("sections") or ["~"]
        return (False, secs[0], name.split()[-1].lower(), name.lower())
    return (card.get("kind") != "program_officer", "", name.split()[-1].lower(), name.lower())


def build_deck(cards_and_files: list[tuple[dict[str, Any], dict[str, Path]]],
               pptx_path: str | Path, pdf_path: str | Path) -> int:
    """deck.pptx (one full-bleed image per slide: front, back, front, back ...) and
    deck.pdf (the per-card PDFs merged). Sorted by officer last name."""
    try:
        from pptx import Presentation
        from pptx.util import Emu
    except ImportError as err:
        raise CardError("Building the deck needs python-pptx: pip install python-pptx") from err
    from pypdf import PdfWriter

    items = sorted(cards_and_files, key=lambda cf: _sort_key(cf[0]))
    prs = Presentation()
    prs.slide_width, prs.slide_height = Emu(12192000), Emu(6858000)  # 13.333 x 7.5 in
    blank = prs.slide_layouts[6]
    writer = PdfWriter()
    n = 0
    for card, files in items:
        for side in ("front", "back"):
            slide = prs.slides.add_slide(blank)
            slide.shapes.add_picture(str(files[side]), 0, 0, prs.slide_width, prs.slide_height)
            slide.notes_slide.notes_text_frame.text = (
                f"{card['officer'].get('name')} - {side}. Source: {card['source'].get('summary_md')}")
            n += 1
        writer.append(str(files["pdf"]))
    Path(pptx_path).parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(pptx_path))
    with open(pdf_path, "wb") as fh:
        writer.write(fh)
    return n


# ------------------------------------------------------------------ one-call helpers

def make_cards(summary_paths: list[str | Path], out_dir: str | Path, cfg: dict[str, Any],
               emails: dict[str, str] | None = None, deck: bool = True,
               client: OllamaClient | None = None, images: bool | None = None) -> dict[str, Any]:
    """Build card JSON, (optionally) draw illustrations, render PNG/PDF and the deck.
    ``images`` defaults to whether cfg["image"]["backend"] is set."""
    from . import illustrate

    out = Path(out_dir)
    client = client or OllamaClient.from_config(cfg.get("ollama") or {})
    cards = []
    for sp in summary_paths:
        card = build_card(sp, cfg, client=client, emails=emails, cache_dir=out / "cache")
        write_json(card, out / f"{card['portfolio_id']}.json")
        cards.append(card)
    if images is None:
        images = illustrate.enabled(cfg.get("image"))
    if images:
        manifest = illustrate.illustrate_safely([out / f"{c['portfolio_id']}.json" for c in cards], out,
                                                cfg.get("image"), client)
        cards = [illustrate.merge_illustration(c, manifest, out) for c in cards]
    size = tuple(cfg.get("size") or DEFAULT_SIZE)
    files = render_cards([(c, out / c["portfolio_id"]) for c in cards], size)
    result: dict[str, Any] = {"cards": len(cards), "files": files}
    if deck and cards:
        result["slides"] = build_deck(list(zip(cards, files)), out / "deck.pptx", out / "deck.pdf")
    return result
