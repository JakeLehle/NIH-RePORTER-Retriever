"""Self-contained interactive viewer for the officer network (``{atlas}/network.html``).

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


def _placeholder(name: str, side: str) -> str:
    msg = ("No flashcard yet for this officer. Run <code>nih-reporter cards</code> on their summary, "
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
                  summary: dict[str, Any], module_names: dict[int, dict[str, str]] | None = None) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    nodes = []
    for m in meta:
        card = json.loads(m["card_json"]) if m.get("card_json") else None
        nodes.append({
            "id": m["po_key"], "name": m["name"], "institute": m.get("institute"), "email": m.get("email"),
            "n_grants": m.get("n_grants"), "total_award": m.get("total_award"),
            "retrieved_at": m.get("retrieved_at"), "module": assignment[m["po_key"]],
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
    if len(keys) < 15:
        note = (f"Only {len(keys)} officers so far: modules become informative with roughly 20 or more. "
                "Add officers from other aims pages or searches with `nih-reporter atlas add`.")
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
    }
    page = TEMPLATE.read_text(encoding="utf-8")
    # json for a <script> block: keep "</" out of the HTML parser's way
    data_json = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    for key, value in [("__TITLE__", "Program officer network"), ("__FONT_CSS__", FONT_CSS),
                       ("__CARD_CSS__", CARD_CSS), ("__FIT_JS__", FIT_JS), ("__VIS_JS__", _vis_js()),
                       ("__DATA_JSON__", data_json)]:
        page = page.replace(key, value, 1)
    out_path.write_text(page, encoding="utf-8")
    return out_path
