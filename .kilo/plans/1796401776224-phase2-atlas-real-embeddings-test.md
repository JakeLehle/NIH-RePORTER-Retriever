# Phase 2 Atlas: server-side test with real embeddings

## Goal
Validate the Phase 2 officer atlas (PR #6, merged as `67aaaaf`) on this node with **real
`nomic-embed-text` embeddings**, not the stand-in the other agent used in tests. The 7 existing
officers in `results_mm/summaries/` are the fixture. Confirm embeddings run, the similarity
network + modules are sensible, `network.html` renders and its interactions work, the CLI and
Snakemake paths both work, and the `--retrieve-only` regression fix holds.

## Why this is the gap
PR #6's own note: *"Not run here: real embeddings. No model is available in this container, so the
stand-in gives effectively random vectors for real grant text. Module quality and similarity values
need checking on the server with nomic-embed-text."* All 78 tests passed with a **fake Ollama**.
The only thing left is the real-Ollama path plus a human check that the network makes sense.

## Scope (agreed)
- **7 officers only.** Modules will be mostly trivial (the PR notes ~20+ are needed for meaning).
  We are validating *structure + real-embedding behavior*, not producing a meaningful module map.
- **Both code paths:** `nih-reporter atlas add/build` (CLI) **and** `nih-reporter run` (Snakemake
  `atlas_add`/`atlas_build` rules with cached Phase 1 outputs).
- **Allowed to pull** `nomic-embed-text` (~275 MB) into Ollama on this node.

## Current state (verified)
- Local at `4264625`, **1 behind** origin/main `67aaaaf` (PR #6 merged). Working tree has untracked
  `.kilo/`, `AGENTS.md`, `config/specific_aims.pdf`; **no** `atlas.py`, **no** `test_atlas.py`,
  **no** `templates/network.html` yet. A `git pull` is required first.
- 7 officer summaries at `results_mm/summaries/po_*.json` (chen_zhong, hubbard_leah,
  kotliarova_svetlana, olkhanud_purevdorj, sommers_connie, song_min_kyung, wang_wendy).
- `config/config_matchmaker.yaml` already has the `atlas:` block (enabled:true, path:atlas,
  embed_model:nomic-embed-text, spearman, top_k:3, min_rho:null, resolution:1.0, seed:42, center:true).
  Output dir is `results_mm`.
- Conda env `nih-reporter` at `/work/sdz852/.conda/envs/nih-reporter/`; package installed editable.
  After pull it needs `pip install -e .` again (added `networkx>=3`, new modules).
- Ollama CLI: `/work/sdz852/.conda/envs/agentic-arc/bin/ollama`; server on `localhost:11434`.
  `nomic-embed-text` not yet installed.
- `atlas/` (SQLite + build outputs) is a local artifact, gitignored (verify in `.gitignore` after pull).

## Key API surface to validate (from PR #6 code)
- `nih_reporter.atlas`: `Atlas(path)` (SQLite, WAL), `add_summary`, `ensure_vectors`,
  `list_officers`, `remove`, `officer_table`; functions `similarity` (centers then Spearman or cosine),
  `edges` (top-k + min_rho, positive only), `modules` (Louvain), `stabilize` (stable module ids),
  `build` (writes `build/*.tsv`, `build.json`, `network.html`).
- `OllamaClient.embed(texts, model)` — POSTs `/api/embed`, batches of 32, prefixes `search_document: `
  for nomic models, `check_model` before embedding.
- `atlas.add_summary` reads `summary["grant_digests"]`, the officer summary's `grants/*.json`
  (auto-guessed from `../grants/po_*.json`), and cards from `../cards/po_*.json`. So the
  `results_mm/grants/` and `results_mm/cards/` folders must stay in place for the 7 officers.
- `atlas.add_summary` rejects non-`po_` portfolios; `ensure_vectors` is a no-op when vectors for the
  (model, weight) pair already exist → re-runs are cheap ("nothing to embed").
- `build` re-embeds for a *different* `embed_model` or `synthesis_weight` (the switching-model path).

## Test plan (ordered)

### 0. Prerequisites — verify, do not assume
- Ollama reachable: `ollama list` (env `agentic-arc`) shows a running server and whether
  `nomic-embed-text` is present. If not: `ollama pull nomic-embed-text`.
- A quick real-embed sanity call with env `nih-reporter` python:
  `OllamaClient(model="qwen3.8:27b").embed(["test"], "nomic-embed-text")` returns a non-empty vector.
  (This confirms the server + model + `/api/embed` path before committing ~48 embeddings.)
- If Ollama is down, start it or note it as a blocker. Do not fake it.

### 1. Sync + env
- `git pull` to `67aaaaf`. Confirm `atlas.py`, `viewer.py`, `templates/network.html`,
  `tests/test_atlas.py` now exist, and `atlas/` is in `.gitignore`.
- `pip install -e .` in env `nih-reporter` to pick up `networkx>=3` + new modules.
- Confirm `import nih_reporter.atlas` and `import nih_reporter.viewer` work in the env.

### 2. Unit tests (real server available but tests use their own fixtures)
- `pytest -q` → expect 78 passed (67 existing + 11 new atlas tests). These run against the test
  fake/stand-in, but must still pass now that we have the real code on disk.
- If any test fails, that is a code defect → stop and report with output; do not proceed to
  real-embedding validation until green (unless the failure is clearly the known "needs real server"
  case, which it is not for unit tests).

### 3. CLI path — real embeddings (the main gap)
- From repo root in env `nih-reporter`:
  `nih-reporter atlas add results_mm/summaries/`
- Expected: 7 officers added, **~48+ texts genuinely embedded** (each officer's grant digests +
  synthesis, using real `nomic-embed-text`), a network built, `atlas/network.html` written.
- Check the log line: `Atlas build: 7 officers, N edges, M modules (modularity X)`.
- **Sensibility check against the real embeddings** (the thing the other agent could NOT verify):
  - Open `atlas/build/correlation_spearman.tsv`. Confirm the top pairs are officers you'd *expect*
    to overlap (NCI-heavy group: olkhanud, sommers, song, wang) versus chen (NIDCR) and
    kotliarova (NINDS) being more distinct. A real model should separate NIDCR/NINDS from the NCI
    cluster far better than random.
  - Open `atlas/build/edges.tsv` and `atlas/build/modules.tsv`. With 7 officers expect 1–2 modules
    (trivial is fine); confirm they're not all one blob and not all singletons (that would suggest
    embeddings are degenerate).
  - `build.json` should show the params (embed_model, weights, seed) and a non-null modularity.
  - `atlas.sqlite` should have 7 rows in `officers`, 7 in `versions`, and `officer_vectors` rows for
    every (version_id, model=nomic-embed-text, weight=0.25).
- Idempotence: re-run `nih-reporter atlas add results_mm/summaries/` → expect **0 texts embedded**
  (vectors cached) and same network; this proves "unchanged grants are not re-embedded".
- `nih-reporter atlas list` → 7 officers with name, institute, n_grants, module.
- `nih-reporter atlas build` (rebuild only) → same shape, no errors.
- `nih-reporter atlas remove <a_po_key>` then `nih-reporter atlas build` → 6 officers; then
  **restore** by re-running `atlas add` for that officer (it is still in `results_mm/`, so this just
  re-adds it). Do not leave the atlas missing an officer.

### 4. Viewer (`atlas/network.html`) — headless + interactive check
- File exists and is self-contained (vis-network vendored). `nih-reporter atlas view` prints the
  path (and tries a browser; fine to fail in a headless session).
- Static check: `network.html` contains the 7 officer names, the module assignment, and the embedded
  vis-network JS; no `http://`/`https://` network fetches that would 404 offline.
- If a headless Chromium check is cheap (env already has Playwright), drive it: load the page, assert
  7 nodes render, click an officer → side panel shows card front/back, click a "most similar" link →
  navigates, module filter + heatmap + similarity slider present, **no console errors**. If the
  other agent's `test_atlas.py` already covers the viewer in Chromium, this may be covered by step 2;
  otherwise add a minimal Playwright script.

### 5. Snakemake path (both rules scheduled with cached inputs)
- Run: `nih-reporter run config/config_matchmaker.yaml --cores 1` (Phase 1 is cached; only the
  `atlas_add` + `atlas_build` steps should be scheduled, plus nothing re-running since all Phase 1/2
  cards/summaries exist).
- Confirm Snakemake schedules the 2 atlas rules and they complete, writing the same
  `atlas.sqlite` + `build/` + `network.html` (idempotent with the CLI path — same `path: atlas`).
- Idempotence: run again → "Nothing to do" / no re-embed.
- **`--retrieve-only` regression (PR #6 fix):** `nih-reporter run config/config_matchmaker.yaml
  --retrieve-only -n` (dry-run) → the printed/targeted DAG must be **Phase 1 only** (retrieval +
  grant files), NOT including matchmaker-LLM summarize/cards/atlas. The PR fixed a `--forcerun`
  swallowing bug; verify the target list is right with a dry run, no need to actually re-fetch.

### 6. Model-switch path (optional but cheap, exercises re-embed from stored text)
- `atlas add` with a different `synthesis_weight` (e.g. `--config` variant, or set
  `atlas.synthesis_weight: 0.5` in a temp copy of the config) → `ensure_vectors` re-embeds the officer
  vectors (vectors keyed by weight), grants NOT re-embedded. Then `atlas build`. Revert the config.
  (Confirms the store's `officer_vectors` is keyed by (model, weight).)
- Only do this if steps 3–5 pass; it mutates the atlas but only adds rows, and the primary
  weight-0.25 vectors remain.

## Stop / blocker rules
- If `nomic-embed-text` cannot be pulled or the server is unreachable → **stop**, report the exact
  error. Do not substitute a model not in the config.
- If unit tests (step 2) are red → stop and report with output; do not validate against a broken tree.
- If the real Spearman matrix looks random (no NCI-vs-NCI clustering, all near-0) → that is a real
  finding (possibly bad embeddings or a centering bug). Report it with the TSV; do not paper over it.

## Deliverables / evidence to report
- `pytest` count (expect 78 passed).
- The `atlas build:` log line + `build.json` (n_officers, n_edges, n_modules, modularity).
- Top ~5 rows of `correlation_spearman.tsv` and whether the expected NCI cluster surfaces.
- `atlas list` output (7 officers).
- Confirmation that a re-run embedded 0 texts (idempotence).
- Snakemake dry-run of `--retrieve-only` target list.
- `atlas/network.html` path + that it renders 7 nodes with no console errors.

## Out of scope
- Growing the atlas to 20+ officers (separate task; needs another full pipeline run).
- Phase 3 (module naming via local LLM, server profile) — not in PR #6.
- Re-running the whole Phase 1 pipeline (summaries/cards are cached and valid).
- Modifying any code. This is validation only; if defects are found, report them, don't fix in-line.

## Risks
- GPU memory: `qwen3.8:27b` and `nomic-embed-text` on the same GPU — embeddings are tiny inputs,
  fine. Confirm with `nvidia-smi` before the real-embed call if utilization is high.
- `git pull` / `pip install` may be permission-gated in this session; if so, they are the single
  blocking user action and everything else follows from them.
