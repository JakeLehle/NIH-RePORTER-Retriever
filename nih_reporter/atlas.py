"""Officer atlas: a persistent store of program-officer portfolios, their embeddings,
and the similarity network built from them.

Store (SQLite, ``{atlas}/atlas.sqlite``), shared by every run of a project:
  officers        one row per officer (po_key = "last_first", as in the po_ query ids)
  versions        one row per distinct summary of an officer (new row when the summary changes)
  grants          grant texts per version (title, question, aims, approach, ...), PIs, org
  grant_vectors   embedding per (text hash, model): unchanged grants are never re-embedded
  officer_vectors officer vector per (version, model, synthesis weight)
  builds          each network build (params, module assignment), used to keep module ids stable

Officer vector = normalize((1 - w) * mean(normalized grant vectors) + w * synthesis vector).

Network (``build``): officer vectors are mean-centred across officers (so the component every
embedding shares doesn't make all officers look alike), then compared with Spearman (default)
and cosine. Each officer keeps its top-k neighbours (plus any pair above min_rho); modules are
Louvain communities (networkx, fixed seed), relabelled to match the previous build.
Outputs go to ``{atlas}/build/`` and ``{atlas}/network.html``.

The same store holds study-section reviewers instead (``kind="reviewer"``, rv_ summaries,
a separate atlas folder; one store never mixes the two). A reviewer's texts are their grant
digests plus their recent papers (title + abstract), and ``entity_info`` keeps their study
sections for colouring. ``build(..., anchor=...)`` adds a fixed node, e.g. your aims, linked
to the people most similar to it; it is not part of the modules.

Reviewer stores keep everyone seen across runs, with dates (``roster_seen``): ``officers.first_seen``
is when a person was added, and each roster run (``record_roster``) notes who is on the latest
roster and when they were last seen (standing members: the day the roster was read; temporary
members: their latest meeting). People no longer on a roster stay in the network as "former"
members until ``retire`` drops them (temporary members after ``temporary_days`` unseen, 365 by
default; standing members after ``standing_days``, kept by default). Retired people stay in the
store (``retired``) and come back if they reappear on a roster.
"""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .llm import OllamaClient
from .pipeline import read_json

log = logging.getLogger(__name__)

SCHEMA = """
CREATE TABLE IF NOT EXISTS officers(
  po_key TEXT PRIMARY KEY, name TEXT, institute TEXT, email TEXT,
  first_seen TEXT, last_updated TEXT, latest_version INTEGER);
CREATE TABLE IF NOT EXISTS versions(
  version_id INTEGER PRIMARY KEY AUTOINCREMENT, po_key TEXT, portfolio_id TEXT, kind TEXT,
  summary_path TEXT, summary_md TEXT, summary_sha256 TEXT, retrieved_at TEXT, summarized_at TEXT,
  added_at TEXT, n_grants INTEGER, total_award REAL, card_json TEXT, synthesis_text TEXT);
CREATE INDEX IF NOT EXISTS idx_versions_po ON versions(po_key);
CREATE TABLE IF NOT EXISTS grants(
  version_id INTEGER, core_project_num TEXT, title TEXT, pis_json TEXT, org TEXT,
  text TEXT, text_sha256 TEXT, PRIMARY KEY(version_id, core_project_num));
CREATE TABLE IF NOT EXISTS grant_vectors(
  text_sha256 TEXT, model TEXT, dim INTEGER, vector BLOB, PRIMARY KEY(text_sha256, model));
CREATE TABLE IF NOT EXISTS officer_vectors(
  version_id INTEGER, model TEXT, synthesis_weight REAL, dim INTEGER, vector BLOB,
  PRIMARY KEY(version_id, model, synthesis_weight));
CREATE TABLE IF NOT EXISTS module_names(
  key TEXT PRIMARY KEY, name TEXT, description TEXT, model TEXT, created_at TEXT);
CREATE TABLE IF NOT EXISTS entity_info(
  po_key TEXT PRIMARY KEY, info_json TEXT);
CREATE TABLE IF NOT EXISTS builds(
  build_id INTEGER PRIMARY KEY AUTOINCREMENT, built_at TEXT, params_json TEXT, modules_json TEXT);
CREATE TABLE IF NOT EXISTS roster_seen(
  po_key TEXT, section TEXT, role TEXT, first_seen TEXT, last_seen TEXT, last_meeting TEXT,
  term_end INTEGER, current INTEGER, PRIMARY KEY(po_key, section));
CREATE TABLE IF NOT EXISTS retired(
  po_key TEXT PRIMARY KEY, retired_at TEXT, last_seen TEXT, role TEXT, reason TEXT);
"""

DEFAULTS = {"path": "atlas", "embed_model": "nomic-embed-text", "synthesis_weight": 0.25,
            "similarity": "spearman", "top_k": 3, "min_rho": None, "resolution": 1.0, "seed": 42,
            "center": True, "name_modules": True}
MAX_SYNTHESIS_CHARS = 6000
MAX_PAPER_CHARS = 1500
PREFIX = {"program_officer": "po_", "reviewer": "rv_"}
RETIRE_DEFAULTS = {"temporary_days": 365, "standing_days": None}
STANDING_ROLES = ("standing", "chair")
MODULE_PROMPTS = {"program_officer": "module_name.txt", "reviewer": "reviewer_module_name.txt"}


class AtlasError(RuntimeError):
    pass


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _to_blob(v: np.ndarray) -> bytes:
    return np.asarray(v, dtype=np.float32).tobytes()


def _from_blob(b: bytes) -> np.ndarray:
    return np.frombuffer(b, dtype=np.float32).astype(np.float64)


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


def digest_text(d: dict[str, Any]) -> str:
    """The text embedded for one grant: title + question + aims + approach + methods +
    models + area (from the summary's grant digest)."""
    def j(v):
        return "; ".join(map(str, v)) if isinstance(v, list) else str(v or "")
    parts = [d.get("title"), d.get("research_question"), j(d.get("specific_aims")), d.get("approach"),
             j(d.get("methods_and_technologies")), j(d.get("model_systems")), j(d.get("research_area"))]
    return "\n".join(p for p in parts if p and str(p).strip())


def config(cfg: dict[str, Any] | None) -> dict[str, Any]:
    return {**DEFAULTS, **{k: v for k, v in (cfg or {}).items() if v is not None or k == "min_rho"}}


def update_reviewer_history(atlas_path: str | Path, members: dict[str, Any],
                            retire_cfg: dict[str, Any] | None = None, today: str | None = None) -> dict[str, Any]:
    """Record the latest roster in a reviewer store, then retire people unseen for too long
    (``study_section.atlas.retire``). Call before ``build``."""
    r = {**RETIRE_DEFAULTS, **(retire_cfg or {})}
    with Atlas(atlas_path) as store:
        n = store.record_roster(members)
        gone = store.retire(r["temporary_days"], r["standing_days"], today=today)
    return {"on_roster": n, "retired_now": gone}


# ------------------------------------------------------------------ store

class Atlas:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        self.db = self.path / "atlas.sqlite"
        self.con = sqlite3.connect(self.db, timeout=60)
        self.con.row_factory = sqlite3.Row
        self.con.execute("PRAGMA journal_mode=WAL")
        self.con.executescript(SCHEMA)

    def close(self) -> None:
        self.con.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # ---- adding

    def kind(self) -> str | None:
        row = self.con.execute("SELECT kind FROM versions LIMIT 1").fetchone()
        return row["kind"] if row else None

    def add_summary(self, summary_path: str | Path, cfg: dict[str, Any], client: OllamaClient,
                    grant_path: str | Path | None = None, card_path: str | Path | None = None,
                    image_manifest: str | Path | None = None, pubs_path: str | Path | None = None) -> dict[str, Any]:
        """Add (or update) one officer (or reviewer) from its summary JSON. Embeds only texts
        not already embedded with this model. Returns {po_key, version_id, new_version, embedded}."""
        cfg = config(cfg)
        summary_path = Path(summary_path).resolve()
        summary = read_json(summary_path)
        s = summary["portfolio"]
        pid = s.get("portfolio_id") or summary_path.stem
        kind = summary.get("kind") or "program_officer"
        prefix = PREFIX.get(kind)
        if not prefix or not pid.startswith(prefix):
            raise AtlasError(f"{summary_path.name}: only program-officer (po_*) or reviewer (rv_*) summaries "
                             "go in an atlas")
        have = self.kind()
        if have and have != kind:
            raise AtlasError(f"{self.path} holds {have.replace('_', ' ')}s; put {kind.replace('_', ' ')}s in "
                             "their own atlas folder")
        po_key = pid[len(prefix):]
        if card_path is None:
            guess = summary_path.parent.parent / "cards" / f"{pid}.json"
            card_path = guess if guess.exists() else None
        card = read_json(card_path) if card_path and Path(card_path).exists() else None
        if card:  # add the card's AI illustration (if any) so network.html shows it
            from .illustrate import merge_illustration
            cards_dir = Path(card_path).parent
            mpath = Path(image_manifest) if image_manifest else cards_dir / "images" / "manifest.json"
            if mpath.exists():
                card = merge_illustration(card, read_json(mpath), cards_dir)
        if grant_path is None:
            src = (summary.get("summary") or {}).get("source_file")
            for cand in [summary_path.parent.parent / "grants" / f"{pid}.json", Path(src) if src else None]:
                if cand and cand.exists():
                    grant_path = cand
                    break
        grants_doc = read_json(grant_path) if grant_path and Path(grant_path).exists() else None

        ov = summary["overview"]
        officer = (card or {}).get("officer") or {}
        rv = summary.get("reviewer") or {}
        name = officer.get("name") or rv.get("name") or s.get("label") or s.get("searched_for")
        institute = (officer.get("institute") or rv.get("institution")
                     or (None if rv else next(iter(ov.get("institutes") or {}), None)))
        texts = []  # (id, title, pis, org, text)
        if kind == "reviewer":
            src = pubs_path or (summary.get("summary") or {}).get("pubs_file")
            pubs = read_json(src) if src and Path(src).exists() else {}
            for p in pubs.get("papers") or []:
                ab = " ".join((p.get("abstract") or "").split())[:MAX_PAPER_CHARS]
                texts.append((f"PMID{p['pmid']}", p.get("title"), [], p.get("journal"),
                              "\n".join(x for x in [p.get("title"), ab] if x)))
        # versions are keyed on the summary's content, not the file: a refresh that rewrites
        # the summary with new timestamps but the same grants and text is not a new version
        from .summarize import content_sha
        sha = content_sha(summary)
        if texts:
            sha = _sha(sha + json.dumps([t[0] for t in texts]))
        now = _now()
        cur = self.con.cursor()
        row = cur.execute("SELECT version_id, summary_sha256 FROM versions WHERE po_key=? "
                          "ORDER BY version_id DESC LIMIT 1", (po_key,)).fetchone()
        new_version = row is None or row["summary_sha256"] != sha
        synthesis = (summary.get("synthesis_markdown") or "")[:MAX_SYNTHESIS_CHARS]
        if new_version:
            cur.execute(
                "INSERT INTO versions(po_key, portfolio_id, kind, summary_path, summary_md, summary_sha256, "
                "retrieved_at, summarized_at, added_at, n_grants, total_award, card_json, synthesis_text) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (po_key, pid, kind, str(summary_path), str(summary_path.with_suffix(".md")), sha,
                 s.get("retrieved_at"), (summary.get("summary") or {}).get("generated_at"), now,
                 ov.get("n_grants"), ov.get("total_award_latest_fy"),
                 json.dumps(card) if card else None, synthesis))
            version_id = cur.lastrowid
            by_id = {g["core_project_num"]: g for g in (grants_doc or {}).get("grants") or []}
            for d in summary.get("grant_digests") or []:
                text = digest_text(d)
                g = by_id.get(d["core_project_num"], {})
                cur.execute("INSERT OR REPLACE INTO grants VALUES(?,?,?,?,?,?,?)", (
                    version_id, d["core_project_num"], d.get("title"),
                    json.dumps([p.get("name") for p in g.get("principal_investigators") or []]),
                    (g.get("organization") or {}).get("name"), text, _sha(text)))
            for tid, title, pis, org, text in texts:
                cur.execute("INSERT OR REPLACE INTO grants VALUES(?,?,?,?,?,?,?)",
                            (version_id, tid, title, json.dumps(pis), org, text, _sha(text)))
        else:
            version_id = row["version_id"]
            # same content: refresh the paths, retrieval date and card for this version
            cur.execute("UPDATE versions SET summary_path=?, summary_md=?, retrieved_at=?, "
                        "card_json=COALESCE(?, card_json) WHERE version_id=?",
                        (str(summary_path), str(summary_path.with_suffix(".md")), s.get("retrieved_at"),
                         json.dumps(card) if card else None, version_id))
        cur.execute(
            "INSERT INTO officers(po_key, name, institute, email, first_seen, last_updated, latest_version) "
            "VALUES(?,?,?,?,?,?,?) ON CONFLICT(po_key) DO UPDATE SET name=excluded.name, "
            "institute=excluded.institute, email=COALESCE(excluded.email, officers.email), "
            "last_updated=excluded.last_updated, latest_version=excluded.latest_version",
            (po_key, name, institute, officer.get("email"), now, now, version_id))
        if rv:
            info = {"sections": [x.get("section") for x in rv.get("sections") or []],
                    "roles": {x.get("section"): x.get("role") for x in rv.get("sections") or []},
                    "role_line": rv.get("role_line"), "n_papers": ov.get("n_papers"),
                    "match": (rv.get("match") or {}).get("confidence")}
            cur.execute("INSERT OR REPLACE INTO entity_info VALUES(?,?)", (po_key, json.dumps(info)))
        self.con.commit()
        embedded = self.ensure_vectors(cfg, client, version_ids=[version_id])
        return {"po_key": po_key, "version_id": version_id, "new_version": new_version, "embedded": embedded}

    def ensure_vectors(self, cfg: dict[str, Any], client: OllamaClient | None,
                       version_ids: list[int] | None = None) -> int:
        """Make sure each (latest or given) version has grant vectors and an officer vector
        for the configured model and weight. Returns the number of texts embedded."""
        cfg = config(cfg)
        model, w = cfg["embed_model"], float(cfg["synthesis_weight"])
        if version_ids is None:
            version_ids = [r["latest_version"] for r in self.con.execute("SELECT latest_version FROM officers")]
        todo, n_embedded = [], 0
        for vid in version_ids:
            have = self.con.execute("SELECT 1 FROM officer_vectors WHERE version_id=? AND model=? AND "
                                    "synthesis_weight=?", (vid, model, w)).fetchone()
            if not have:
                todo.append(vid)
        if not todo:
            return 0
        if client is None:
            raise AtlasError(f"{len(todo)} officer(s) need embeddings with {model}; an Ollama client is required")
        client.check_model(model)
        for vid in todo:
            rows = self.con.execute("SELECT text, text_sha256 FROM grants WHERE version_id=?", (vid,)).fetchall()
            missing = {}
            for r in rows:
                if not self.con.execute("SELECT 1 FROM grant_vectors WHERE text_sha256=? AND model=?",
                                        (r["text_sha256"], model)).fetchone():
                    missing[r["text_sha256"]] = r["text"]
            if missing:
                vecs = client.embed(list(missing.values()), model)
                for (tsha, _), v in zip(missing.items(), vecs):
                    self.con.execute("INSERT OR REPLACE INTO grant_vectors VALUES(?,?,?,?)",
                                     (tsha, model, len(v), _to_blob(np.array(v))))
                n_embedded += len(missing)
            gvecs = [_unit(_from_blob(r["vector"])) for r in self.con.execute(
                "SELECT gv.vector FROM grants g JOIN grant_vectors gv ON gv.text_sha256=g.text_sha256 "
                "AND gv.model=? WHERE g.version_id=?", (model, vid))]
            synth = self.con.execute("SELECT synthesis_text FROM versions WHERE version_id=?", (vid,)).fetchone()[0]
            parts, weights = [], []
            if gvecs:
                parts.append(_unit(np.mean(gvecs, axis=0)))
                weights.append(1 - w if synth else 1.0)
            if synth and (w > 0 or not gvecs):
                sv = _unit(np.array(client.embed([synth], model)[0]))
                n_embedded += 1
                parts.append(sv)
                weights.append(w if gvecs else 1.0)
            if not parts:
                log.warning("Version %s has no text to embed; skipped", vid)
                continue
            vec = _unit(sum(wt * p for wt, p in zip(weights, parts)))
            self.con.execute("INSERT OR REPLACE INTO officer_vectors VALUES(?,?,?,?,?)",
                             (vid, model, w, len(vec), _to_blob(vec)))
            self.con.commit()
        return n_embedded

    # ---- reading / pruning

    def list_officers(self) -> pd.DataFrame:
        df = pd.read_sql_query(
            "SELECT o.po_key, o.name, o.institute, o.email, o.first_seen, o.last_updated, "
            "v.n_grants, v.total_award, v.retrieved_at, v.summary_md, "
            "(SELECT COUNT(*) FROM versions x WHERE x.po_key=o.po_key) AS n_versions "
            "FROM officers o JOIN versions v ON v.version_id=o.latest_version ORDER BY o.name", self.con)
        last = self.last_build()
        if last:
            mods = json.loads(last["modules_json"])
            df["module"] = df["po_key"].map(lambda k: mods.get(k))
        return df

    def remove(self, po_key: str) -> bool:
        vids = [r[0] for r in self.con.execute("SELECT version_id FROM versions WHERE po_key=?", (po_key,))]
        if not vids:
            return False
        q = ",".join("?" * len(vids))
        self.con.execute(f"DELETE FROM officer_vectors WHERE version_id IN ({q})", vids)
        self.con.execute(f"DELETE FROM grants WHERE version_id IN ({q})", vids)
        self.con.execute("DELETE FROM entity_info WHERE po_key=?", (po_key,))
        self.con.execute("DELETE FROM roster_seen WHERE po_key=?", (po_key,))
        self.con.execute("DELETE FROM retired WHERE po_key=?", (po_key,))
        self.con.execute("DELETE FROM versions WHERE po_key=?", (po_key,))
        self.con.execute("DELETE FROM officers WHERE po_key=?", (po_key,))
        self.con.commit()
        return True

    def last_build(self) -> sqlite3.Row | None:
        return self.con.execute("SELECT * FROM builds ORDER BY build_id DESC LIMIT 1").fetchone()

    def officer_table(self, cfg: dict[str, Any], include_retired: bool = False
                      ) -> tuple[list[dict[str, Any]], np.ndarray]:
        """Latest version of every officer that has a vector for the configured model/weight
        (retired reviewers left out). ``m["roster"]`` holds a reviewer's roster dates."""
        cfg = config(cfg)
        rows = self.con.execute(
            "SELECT o.*, v.n_grants, v.total_award, v.card_json, v.summary_md, v.retrieved_at, "
            "v.portfolio_id, v.version_id, v.synthesis_text, v.kind, ei.info_json, ov.vector FROM officers o "
            "JOIN versions v ON v.version_id=o.latest_version "
            "JOIN officer_vectors ov ON ov.version_id=v.version_id AND ov.model=? AND ov.synthesis_weight=? "
            "LEFT JOIN entity_info ei ON ei.po_key=o.po_key "
            + ("" if include_retired else "WHERE o.po_key NOT IN (SELECT po_key FROM retired) ") +
            "ORDER BY o.name", (cfg["embed_model"], float(cfg["synthesis_weight"]))).fetchall()
        meta = [dict(r) for r in rows]
        vecs = np.array([_from_blob(r["vector"]) for r in rows]) if rows else np.zeros((0, 0))
        seen = self.roster_summary()
        for m in meta:
            m.pop("vector", None)
            m["info"] = json.loads(m.pop("info_json") or "null") or {}
            m["roster"] = seen.get(m["po_key"])
        return meta, vecs

    # ---- reviewer roster history

    def record_roster(self, members: dict[str, Any], seen_at: str | None = None) -> int:
        """Note who is on the latest roster (``rosters/members.json``) and when they were seen:
        standing members on the day the roster was read, temporary members on their latest
        meeting. Anyone back on a roster is no longer retired. Returns the number of people."""
        seen_at = (seen_at or members.get("generated_at") or _now())[:10]
        cur = self.con.cursor()
        cur.execute("UPDATE roster_seen SET current=0")
        keys = []
        for p in members.get("members") or []:
            key = str(p["key"]).removeprefix(PREFIX["reviewer"])
            keys.append(key)
            for s in p.get("sections") or [{"section": None, "role": p.get("role")}]:
                dates = sorted(d[:10] for d in s.get("meetings") or [] if d)
                standing = bool(s.get("standing")) or s.get("role") in STANDING_ROLES
                when = seen_at if standing or not dates else dates[-1]
                sec = s.get("section") or ""
                row = cur.execute("SELECT first_seen, last_seen, last_meeting FROM roster_seen "
                                  "WHERE po_key=? AND section=?", (key, sec)).fetchone()
                first = min(x for x in [row and row["first_seen"], dates[0] if dates else None, when] if x)
                last = max(x for x in [row and row["last_seen"], when] if x)
                last_mt = max((x for x in [row and row["last_meeting"], dates[-1] if dates else None] if x),
                              default=None)
                cur.execute("INSERT OR REPLACE INTO roster_seen VALUES(?,?,?,?,?,?,?,1)",
                            (key, sec, s.get("role"), first, last, last_mt, s.get("term_end")))
        if keys:
            q = ",".join("?" * len(keys))
            cur.execute(f"DELETE FROM retired WHERE po_key IN ({q})", keys)
        self.con.commit()
        return len(keys)

    def roster_summary(self) -> dict[str, dict[str, Any]]:
        """po_key -> first/last seen on a roster, roles, sections and whether on the latest roster."""
        out: dict[str, dict[str, Any]] = {}
        for r in self.con.execute("SELECT * FROM roster_seen ORDER BY po_key, section"):
            d = out.setdefault(r["po_key"], {"first_seen": r["first_seen"], "last_seen": r["last_seen"],
                                             "last_meeting": None, "roles": [], "sections": [],
                                             "standing": False, "on_latest_roster": False})
            d["first_seen"] = min(d["first_seen"], r["first_seen"])
            d["last_seen"] = max(d["last_seen"], r["last_seen"])
            if r["last_meeting"]:
                d["last_meeting"] = max(d["last_meeting"] or "", r["last_meeting"])
            if r["role"] and r["role"] not in d["roles"]:
                d["roles"].append(r["role"])
            if r["section"]:
                d["sections"].append(r["section"])
            d["standing"] = d["standing"] or r["role"] in STANDING_ROLES
            d["on_latest_roster"] = d["on_latest_roster"] or bool(r["current"])
        return out

    def retire(self, temporary_days: int | None = 365, standing_days: int | None = None,
               today: str | date | None = None) -> list[dict[str, Any]]:
        """Drop people who have not been on a roster for a while from the network (they stay
        in the store). Temporary members: ``temporary_days`` since their last meeting; members
        who were ever standing: ``standing_days`` since the last roster listing them (None =
        never). People added before roster dates were kept count as temporary, seen when last
        added. Nobody on the latest roster is retired. Returns the people retired now."""
        today = date.fromisoformat(str(today)[:10]) if today else datetime.now(timezone.utc).date()
        seen = self.roster_summary()
        done = {r[0] for r in self.con.execute("SELECT po_key FROM retired")}
        out = []
        for r in self.con.execute("SELECT po_key, name, last_updated FROM officers").fetchall():
            k = r["po_key"]
            s = seen.get(k) or {"last_seen": (r["last_updated"] or "")[:10], "standing": False,
                                "on_latest_roster": False, "roles": []}
            if k in done or s["on_latest_roster"] or not s["last_seen"]:
                continue
            limit = standing_days if s["standing"] else temporary_days
            days = (today - date.fromisoformat(s["last_seen"])).days
            if limit is None or days <= int(limit):
                continue
            role = "standing" if s["standing"] else "temporary"
            reason = f"{role} member, not on a roster for {days} days (limit {int(limit)})"
            self.con.execute("INSERT OR REPLACE INTO retired VALUES(?,?,?,?,?)",
                             (k, today.isoformat(), s["last_seen"], role, reason))
            out.append({"po_key": k, "name": r["name"], "last_seen": s["last_seen"], "role": role,
                        "reason": reason})
        self.con.commit()
        for x in out:
            log.info("Reviewer network: retired %s (%s)", x["name"], x["reason"])
        return out

    def history(self) -> pd.DataFrame:
        """Everyone in a reviewer store: when added, first/last seen on a roster, status."""
        seen = self.roster_summary()
        retired = {r["po_key"]: dict(r) for r in self.con.execute("SELECT * FROM retired")}
        rows = []
        for r in self.con.execute("SELECT po_key, name, institute, first_seen, last_updated FROM officers "
                                  "ORDER BY name"):
            s = seen.get(r["po_key"]) or {}
            rt = retired.get(r["po_key"])
            status = "retired" if rt else "on latest roster" if s.get("on_latest_roster") else "former"
            rows.append({"po_key": r["po_key"], "name": r["name"], "institution": r["institute"],
                         "status": status, "roles": ", ".join(s.get("roles") or []),
                         "sections": ", ".join(s.get("sections") or []),
                         "added": (r["first_seen"] or "")[:10], "updated": (r["last_updated"] or "")[:10],
                         "first_on_roster": s.get("first_seen"), "last_on_roster": s.get("last_seen"),
                         "last_meeting": s.get("last_meeting"),
                         "retired_at": rt["retired_at"] if rt else None, "retired_reason": rt["reason"] if rt else None})
        return pd.DataFrame(rows, columns=["po_key", "name", "institution", "status", "roles", "sections", "added",
                                           "updated", "first_on_roster", "last_on_roster", "last_meeting",
                                           "retired_at", "retired_reason"])


# ------------------------------------------------------------------ analysis

def similarity(vectors: np.ndarray, method: str = "spearman", center: bool = True) -> np.ndarray:
    """Officer x officer similarity. Vectors are mean-centred across officers first (when
    there are at least 3), then compared by Spearman rank correlation or cosine."""
    n = len(vectors)
    if n == 0:
        return np.zeros((0, 0))
    x = np.asarray(vectors, dtype=np.float64)
    if center and n >= 3:
        x = x - x.mean(axis=0, keepdims=True)
    if method == "spearman":
        sim = pd.DataFrame(x.T).corr(method="spearman").to_numpy()
    elif method == "cosine":
        u = np.array([_unit(v) for v in x])
        sim = u @ u.T
    else:
        raise ValueError("similarity must be 'spearman' or 'cosine'")
    sim = np.nan_to_num(sim, nan=0.0)
    np.fill_diagonal(sim, 1.0)
    return sim


def edges(sim: np.ndarray, top_k: int = 3, min_rho: float | None = None) -> list[tuple[int, int, float]]:
    """Undirected edges: each node's top_k most similar others, plus every pair >= min_rho.
    Only positive similarities become edges."""
    n = len(sim)
    keep: dict[tuple[int, int], float] = {}
    for i in range(n):
        order = [j for j in np.argsort(-sim[i]) if j != i]
        for j in order[:max(0, int(top_k))]:
            if sim[i, j] > 0:
                keep[(min(i, j), max(i, j))] = float(sim[i, j])
    if min_rho is not None:
        for i in range(n):
            for j in range(i + 1, n):
                if sim[i, j] >= float(min_rho) and sim[i, j] > 0:
                    keep[(i, j)] = float(sim[i, j])
    return sorted((i, j, w) for (i, j), w in keep.items())


def modules(n: int, edge_list: list[tuple[int, int, float]], resolution: float = 1.0,
            seed: int = 42) -> tuple[list[set[int]], float | None]:
    """Louvain communities (networkx). Isolated nodes are their own module.
    Returns (communities sorted largest first, modularity or None)."""
    import networkx as nx

    g = nx.Graph()
    g.add_nodes_from(range(n))
    g.add_weighted_edges_from(edge_list)
    if n < 3 or g.number_of_edges() == 0:
        return [{i} for i in range(n)] if g.number_of_edges() == 0 else [set(range(n))], None
    comms = nx.community.louvain_communities(g, weight="weight", resolution=resolution, seed=seed)
    comms = sorted((set(c) for c in comms), key=lambda c: (-len(c), min(c)))
    q = nx.community.modularity(g, comms, weight="weight")
    return comms, float(q)


def stabilize(new: list[set[str]], previous: dict[str, int] | None) -> dict[str, int]:
    """Give each new community a module id, reusing the previous build's id for the
    community it overlaps most (greedy by Jaccard), so numbering stays stable as the
    atlas grows. New communities get the next free ids."""
    prev_sets: dict[int, set[str]] = {}
    for k, m in (previous or {}).items():
        prev_sets.setdefault(int(m), set()).add(k)
    pairs = []
    for i, c in enumerate(new):
        for mid, ps in prev_sets.items():
            jac = len(c & ps) / len(c | ps)
            if jac > 0:
                pairs.append((jac, len(c & ps), i, mid))
    assigned: dict[int, int] = {}
    used: set[int] = set()
    for _jac, _overlap, i, mid in sorted(pairs, reverse=True):
        if i not in assigned and mid not in used:
            assigned[i] = mid
            used.add(mid)
    nxt = max(list(prev_sets) + [0]) + 1
    for i in range(len(new)):
        if i not in assigned:
            assigned[i] = nxt
            nxt += 1
    return {k: assigned[i] for i, c in enumerate(new) for k in c}


PROMPT_DIR = Path(__file__).resolve().parent.parent / "workflow" / "prompts"
MODULE_PROMPT = PROMPT_DIR / "module_name.txt"


def _member_text(m: dict[str, Any]) -> str:
    card = json.loads(m["card_json"]) if m.get("card_json") else None
    if card:
        c = card.get("content") or {}
        themes = "; ".join(c.get("themes") or [])
        return f"- {m['name']} ({m.get('institute') or 'n/a'}): {c.get('focus') or ''} Themes: {themes}"
    text = " ".join((m.get("synthesis_text") or "").split())[:400]
    return f"- {m['name']} ({m.get('institute') or 'n/a'}): {text}"


def name_modules(atlas: "Atlas", meta: list[dict[str, Any]], assignment: dict[str, int],
                 client: OllamaClient | None, prompt_path: str | Path | None = None) -> dict[int, dict[str, str]]:
    """A short name + description per module, written by the local LLM from its members'
    card focus and themes. Cached by (model, prompt, members and their versions), so a
    module is only renamed when its membership or a member's summary changes.
    Single-officer modules take that officer's top theme (no model call)."""
    from .summarize import Prompt

    by_mod: dict[int, list[dict[str, Any]]] = {}
    for m in meta:
        by_mod.setdefault(assignment[m["po_key"]], []).append(m)
    prompt = Prompt(prompt_path or MODULE_PROMPT)
    out: dict[int, dict[str, str]] = {}
    for mid, members in sorted(by_mod.items()):
        fallback = {"name": f"Module {mid}", "description": ""}
        if len(members) == 1:
            card = json.loads(members[0]["card_json"]) if members[0].get("card_json") else {}
            themes = (card.get("content") or {}).get("themes") or []
            out[mid] = {"name": themes[0] if themes else members[0]["name"],
                        "description": (card.get("content") or {}).get("focus") or ""}
            continue
        if client is None:
            out[mid] = fallback
            continue
        members = sorted(members, key=lambda m: m["po_key"])
        key = _sha(json.dumps([client.content_key(), prompt.digest,
                               [(m["po_key"], m.get("version_id")) for m in members]]))
        row = atlas.con.execute("SELECT name, description FROM module_names WHERE key=?", (key,)).fetchone()
        if row:
            out[mid] = {"name": row["name"], "description": row["description"]}
            continue
        system, user = prompt.render(n=len(members), members="\n".join(_member_text(m) for m in members))
        try:
            reply = client.chat_json(system, user)
            name = " ".join(str(reply.get("name") or "").split()[:8]).strip(" .")
            desc = " ".join(str(reply.get("description") or "").split()[:45])
            if not name:
                raise ValueError("empty name")
        except Exception as err:  # naming is cosmetic: never fail the build over it
            log.warning("Could not name module %s (%s); using 'Module %s'", mid, err, mid)
            out[mid] = fallback
            continue
        atlas.con.execute("INSERT OR REPLACE INTO module_names VALUES(?,?,?,?,?)",
                          (key, name, desc, client.model, _now()))
        atlas.con.commit()
        out[mid] = {"name": name, "description": desc}
    return out


def anchor_similarity(vecs: np.ndarray, anchor: np.ndarray, center: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """(Spearman, cosine) of one extra vector against every node, centred on the nodes' mean
    (the anchor does not shift the centre)."""
    x, a = np.asarray(vecs, dtype=np.float64), np.asarray(anchor, dtype=np.float64)
    if center and len(x) >= 3:
        mu = x.mean(axis=0, keepdims=True)
        x, a = x - mu, a - mu[0]
    # Spearman = Pearson on ranks (pandas' Series.corr(method="spearman") would need scipy)
    ra = pd.Series(a).rank().to_numpy()
    rx = pd.DataFrame(x.T).rank().to_numpy().T
    with np.errstate(invalid="ignore", divide="ignore"):
        rho = np.array([np.corrcoef(ra, r)[0, 1] for r in rx]) if len(rx) else np.zeros(0)
    rho = np.nan_to_num(rho, nan=0.0)
    cos = np.array([float(_unit(a) @ _unit(v)) for v in x])
    return rho, cos


def build(atlas_path: str | Path, cfg: dict[str, Any] | None = None, client: OllamaClient | None = None,
          viewer: bool = True, anchor: dict[str, Any] | None = None) -> dict[str, Any]:
    """Build the network from everything in the atlas and write the outputs.

    ``anchor``: {"label": "Your aims", "text": ...}, embedded and shown as a fixed node linked
    to its ``anchor_top_k`` (5) most similar people; written to build/anchor_similarity.tsv."""
    cfg = config(cfg)
    with Atlas(atlas_path) as atlas:
        atlas.ensure_vectors(cfg, client)  # e.g. after switching embedding model
        meta, vecs = atlas.officer_table(cfg)
        if not meta:
            raise AtlasError(f"The atlas at {atlas.path} has no officers with {cfg['embed_model']} vectors yet")
        keys = [m["po_key"] for m in meta]
        sim_s = similarity(vecs, "spearman", cfg["center"])
        sim_c = similarity(vecs, "cosine", cfg["center"])
        sim = sim_s if cfg["similarity"] == "spearman" else sim_c
        el = edges(sim, cfg["top_k"], cfg["min_rho"])
        comms, q = modules(len(keys), el, float(cfg["resolution"]), int(cfg["seed"]))
        last = atlas.last_build()
        prev = json.loads(last["modules_json"]) if last else None
        assignment = stabilize([{keys[i] for i in c} for c in comms], prev)

        kind = meta[0].get("kind") or "program_officer"
        if cfg.get("name_modules", True):
            mod_names = name_modules(atlas, meta, assignment, client,
                                     cfg.get("module_prompt") or PROMPT_DIR / MODULE_PROMPTS.get(kind, "module_name.txt"))
        else:
            mod_names = {mid: {"name": f"Module {mid}", "description": ""} for mid in set(assignment.values())}

        out = atlas.path / "build"
        out.mkdir(parents=True, exist_ok=True)
        names = [m["name"] for m in meta]
        pd.DataFrame(sim_s, index=keys, columns=keys).to_csv(out / "correlation_spearman.tsv", sep="\t")
        pd.DataFrame(sim_c, index=keys, columns=keys).to_csv(out / "correlation_cosine.tsv", sep="\t")
        pd.DataFrame([{"a": keys[i], "b": keys[j], "a_name": names[i], "b_name": names[j],
                       "rho": round(float(sim_s[i, j]), 4), "cosine": round(float(sim_c[i, j]), 4)}
                      for i, j, _ in el], columns=["a", "b", "a_name", "b_name", "rho", "cosine"]
                     ).to_csv(out / "edges.tsv", sep="\t", index=False)
        pd.DataFrame([{"po_key": k, "name": n, "module": assignment[k],
                       "module_name": mod_names[assignment[k]]["name"],
                       "module_description": mod_names[assignment[k]]["description"]}
                      for k, n in zip(keys, names)]).sort_values(["module", "name"]).to_csv(
            out / "modules.tsv", sep="\t", index=False)
        params = {k: cfg[k] for k in ("embed_model", "synthesis_weight", "similarity", "top_k", "min_rho",
                                      "resolution", "seed", "center", "name_modules")}
        summary = {"built_at": _now(), "params": params, "n_officers": len(keys), "n_edges": len(el),
                   "n_modules": len(set(assignment.values())), "modularity": q,
                   "centered": bool(cfg["center"] and len(keys) >= 3),
                   "modules": {str(mid): {**v, "members": sorted(k for k in keys if assignment[k] == mid)}
                               for mid, v in sorted(mod_names.items())}}
        if kind == "reviewer":
            hist = atlas.history()
            hist.to_csv(out / "reviewer_history.tsv", sep="\t", index=False)
            summary["history"] = {k: int((hist["status"] == k).sum())
                                  for k in ("on latest roster", "former", "retired")}
        (out / "build.json").write_text(json.dumps(summary, indent=2))
        atlas.con.execute("INSERT INTO builds(built_at, params_json, modules_json) VALUES(?,?,?)",
                          (summary["built_at"], json.dumps(params), json.dumps(assignment)))
        atlas.con.commit()
        anchor_data = None
        if anchor and anchor.get("text"):
            if client is None:
                raise AtlasError("An anchor node needs an Ollama client to embed its text")
            avec = np.array(client.embed([anchor["text"].strip()[:20000]], cfg["embed_model"])[0])
            rho, cos = anchor_similarity(vecs, avec, cfg["center"])
            order = list(np.argsort(-(rho if cfg["similarity"] == "spearman" else cos)))
            top = order[:int(cfg.get("anchor_top_k") or 5)]
            anchor_data = {"label": anchor.get("label") or "Your aims",
                           "description": anchor.get("description") or "",
                           "links": [{"key": keys[i], "rho": round(float(rho[i]), 4), "cosine": round(float(cos[i]), 4)}
                                     for i in top],
                           "rho": [round(float(v), 4) for v in rho], "cosine": [round(float(v), 4) for v in cos]}
            pd.DataFrame([{"key": keys[i], "name": names[i], "rho": round(float(rho[i]), 4),
                           "cosine": round(float(cos[i]), 4), "module": assignment[keys[i]]} for i in order]
                         ).to_csv(out / "anchor_similarity.tsv", sep="\t", index=False)
            summary["anchor"] = {"label": anchor_data["label"], "top": [x["key"] for x in anchor_data["links"]]}
            (out / "build.json").write_text(json.dumps(summary, indent=2))
        if viewer:
            from .viewer import render_viewer
            render_viewer(atlas.path / "network.html", meta, keys, sim_s, sim_c, el, assignment, summary,
                          module_names=mod_names, kind=kind, anchor=anchor_data)
            summary["viewer"] = str(atlas.path / "network.html")
        log.info("Atlas build: %d officers, %d edges, %d modules (modularity %s)", len(keys), len(el),
                 summary["n_modules"], None if q is None else round(q, 3))
        return summary


