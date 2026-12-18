"""Self-contained interactive viewer for the officer (or reviewer) network (``{atlas}/network.html``).

One HTML file with everything inlined (vis-network, the card font and styles, the data),
so it opens offline in any browser. Clicking an officer shows their flashcard (the same
HTML fragment the PNG cards are rendered from), their closest officers and module.
"""

from __future__ import annotations

import html
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from .cards import CARD_CSS, FIT_JS, FONT_CSS, card_fragment

ASSETS = Path(__file__).resolve().parent / "assets"
TEMPLATE = Path(__file__).resolve().parent / "templates" / "network.html"


def _vis_js() -> str:
    js = (ASSETS / "js" / "vis-network.min.js").read_text(encoding="utf-8")
    # drop the source-map reference (the .map file is not shipped)
    return "\n".join(line for line in js.splitlines() if not line.startswith("//# sourceMappingURL"))


LABELS = {
    "program_officer": {"title": "Program officer network", "noun": "officer", "nouns": "officers",
                        "find": "Find an officer…"},
    "reviewer": {"title": "Study-section reviewer network", "noun": "reviewer", "nouns": "reviewers",
                 "find": "Find a reviewer…"},
}


def _money(x: Any) -> str:
    if x is None:
        return "n/a"
    return f"${x / 1e6:.1f}M" if x >= 1e6 else f"${round(x / 1e3)}K"


def _facts(m: dict[str, Any], kind: str) -> list[dict[str, Any]]:
    if kind == "reviewer":
        info = m.get("info") or {}
        return [{"v": m.get("n_grants") or 0, "label": "NIH grants as PI"},
                {"v": info.get("n_papers") or 0, "label": "papers, last years"},
                {"v": ", ".join(info.get("sections") or []) or "n/a", "label": "study sections"}]
    return [{"v": m.get("n_grants") or 0, "label": "active grants"},
            {"v": _money(m.get("total_award")), "label": "latest fiscal year"},
            {"v": (m.get("retrieved_at") or "")[:10], "label": "data retrieved"}]


def _placeholder(name: str, side: str) -> str:
    msg = ("No flashcard yet. Run <code>nih-reporter cards</code> on the summary, "
           "then <code>nih-reporter atlas add</code> again.")
    return (f'<div class="nrcard {side}"><div class="band"><div class="name fit" data-max="76" '
            f'data-min="44">{html.escape(name)}</div></div><div class="body"><div class="col">'
            f'<p style="font-size:40px;color:#64748b">{msg}</p></div></div></div>')


def _rel(target: str | None, start: Path) -> str | None:
    if not target:
        return None
    try:
        return os.path.relpath(target, start).replace(os.sep, "/")
    except ValueError:
        return target


def render_viewer(out_path: str | Path, meta: list[dict[str, Any]], keys: list[str], sim_s: np.ndarray,
                  sim_c: np.ndarray, edge_list: list[tuple[int, int, float]], assignment: dict[str, int],
                  summary: dict[str, Any], module_names: dict[int, dict[str, str]] | None = None,
                  kind: str = "program_officer", anchor: dict[str, Any] | None = None) -> Path:
    """``kind`` sets the wording ("officer"/"reviewer"); reviewers can also be coloured by
    study section. ``anchor`` (see atlas.build) adds a fixed node such as your aims."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    labels = LABELS.get(kind, LABELS["program_officer"])
    nodes = []
    for m in meta:
        card = json.loads(m["card_json"]) if m.get("card_json") else None
        info = m.get("info") or {}
        nodes.append({
            "id": m["po_key"], "name": m["name"], "institute": m.get("institute"), "email": m.get("email"),
            "n_grants": m.get("n_grants"), "total_award": m.get("total_award"),
            "retrieved_at": m.get("retrieved_at"), "module": assignment[m["po_key"]],
            "group": (info.get("sections") or [None])[0], "groups": info.get("sections") or [],
            "role_line": info.get("role_line"), "facts": _facts(m, kind),
            "summary_md": _rel(m.get("summary_md"), out_path.parent),
            "front_html": card_fragment(card, "front") if card else _placeholder(m["name"], "front"),
            "back_html": card_fragment(card, "back") if card else _placeholder(m["name"], "back"),
        })
    members: dict[int, list[str]] = {}
    for k in keys:
        members.setdefault(assignment[k], []).append(k)
    name_of = {m["po_key"]: m["name"] for m in meta}
    module_names = module_names or {}
    modules = [{"id": mid, "name": (module_names.get(mid) or {}).get("name") or f"Module {mid}",
                "description": (module_names.get(mid) or {}).get("description") or "",
                "members": sorted(ks, key=lambda k: name_of[k])}
               for mid, ks in sorted(members.items())]
    note = ""
    if len(keys) < 15 and kind != "reviewer":
        note = (f"Only {len(keys)} officers so far: modules become informative with roughly 20 or more. "
                "Add officers from other aims pages or searches with `nih-reporter atlas add`.")
    elif kind == "reviewer":
        note = ("Rosters are public and shown here only to understand the reviewers' science. NIH policy: "
                "do not contact study-section members about an application.")
    groups = sorted({g for n in nodes for g in n["groups"]})
    data = {
        "nodes": nodes,
        "edges": [{"a": keys[i], "b": keys[j], "rho": round(float(sim_s[i, j]), 4),
                   "cosine": round(float(sim_c[i, j]), 4)} for i, j, _ in edge_list],
        "order": keys,
        "matrix_rho": np.round(sim_s, 4).tolist(),
        "matrix_cos": np.round(sim_c, 4).tolist(),
        "modules": modules,
        "params": summary["params"],
        "similarity": summary["params"].get("similarity", "spearman"),
        "built_at": summary["built_at"],
        "note": note,
        "kind": kind,
        "labels": labels,
        "groups": groups,
        "anchor": anchor,
    }
    page = TEMPLATE.read_text(encoding="utf-8")
    # json for a <script> block: keep "</" out of the HTML parser's way
    data_json = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    page = page.replace("__TITLE__", html.escape(labels["title"]))  # <title> and <h1>
    for key, value in [("__FONT_CSS__", FONT_CSS),
                       ("__CARD_CSS__", CARD_CSS), ("__FIT_JS__", FIT_JS), ("__VIS_JS__", _vis_js()),
                       ("__DATA_JSON__", data_json)]:
        page = page.replace(key, value, 1)
    out_path.write_text(page, encoding="utf-8")
    return out_path
