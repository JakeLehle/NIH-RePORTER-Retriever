# Implementation plan: officer flashcards + officer network atlas

Status: **approved 2026-12-04** (all recommendations accepted). Build in phases; one PR per
phase; the user tests each on the server before the next is tuned.

> **Resume protocol (read first after any context compression).**
> 1. Read this file top to bottom; the "Progress log" at the end says where work stopped.
> 2. `git log --oneline -5` and `git status` on branch `claude/nih-grants-portfolio-scraper-qa9bku`.
> 3. Run the tests (see Conventions). Pick up the first unchecked step of the current phase.
> 4. After each step: tick its box here, add one line to the Progress log, commit.
> 5. Decisions in §1 are locked. Do not re-ask; record any new open question in §8.

---

## 1. Locked decisions

| # | Decision |
|---|---|
| D1 | Cards are rendered from **one HTML template** with Playwright/Chromium → PNG + PDF. The same HTML fragment is reused in the network viewer. |
| D2 | Card images in phase 1 are **data visuals** (inline SVG charts drawn in Python, no extra model). An AI illustration slot comes in phase 4, behind a pluggable backend, off by default. |
| D3 | Embeddings come from **Ollama `/api/embed`**, default model **`nomic-embed-text`** (configurable). |
| D4 | An officer's vector is the **mean of its grant-digest embeddings**, blended with the synthesis embedding (`atlas.synthesis_weight`, default 0.25). Grant-level vectors are stored, for the future PI network. |
| D5 | Similarity is **Spearman** (default) on **mean-centered** officer vectors; cosine is computed alongside for comparison. |
| D6 | Edges: each officer keeps its **top-k neighbours (k=3)**, plus any pair with ρ ≥ `atlas.min_rho` (default null = off). Modules come from **Louvain** (networkx, `seed=42`, `resolution=1.0`). |
| D7 | **Two slides per officer**: front (name, institute, charts, prompt "What does this officer fund?") and back (questions, approaches, themes, examples, quiz). 1920×1080 px (13.333×7.5 in, 16:9). |
| D8 | One shared **atlas per project folder**: `atlas/` by default, set by `atlas.path`; SQLite plus build files. Every run adds to it. |
| D9 | Cards are made for **program-officer portfolios by default** (`cards.include: [program_officer]`); opportunity, text and group portfolios can be enabled. |
| D10 | Deliverables also include **`deck.pptx`** (python-pptx, one full-bleed image per slide) and **`deck.pdf`**. |

## 2. Conventions

- Branch `claude/nih-grants-portfolio-scraper-qa9bku`; PR per phase via
  `gh api repos/JakeLehle/NIH-RePORTER-Retriever/pulls` (GraphQL `gh pr` is refused). No PR template.
- Test env: `/tmp/claude-0/venv` (Python 3.12, uv). Install new deps with
  `VIRTUAL_ENV=/tmp/claude-0/venv uv pip install -q <pkgs>`. Run `python -m pytest -q`.
  If the venv is gone, recreate it: `uv venv -p 3.12 /tmp/claude-0/venv` and
  `uv pip install -e ".[test]"`.
- Chromium in this container: `/opt/pw-browsers/chromium*`. Python Playwright needs
  `pip install playwright`, then launch with `executablePath` pointing to the existing
  chromium (tests/conftest.py sets PLAYWRIGHT_CHROMIUM to it). The playwright CDN is blocked
  here. On the server everything comes from environment.yml (conda-forge `playwright-python`
  + Chromium's libraries) and `nih-reporter setup` downloads the browser into the env.
- **User rule: all software goes in the conda env (`environment.yml`)**, so the env can be
  removed and rebuilt for a clean run. Add every new dependency there (and to pyproject).
- A fake Ollama for tests lives in `tests/test_summarize.py` (`FakeOllama`). Extend it, or
  copy it into a shared `tests/conftest.py` (step P1.1), for card JSON and `/api/embed`.
- Live network allowed: `api.reporter.nih.gov`, `reporter.nih.gov`, package registries
  (npm/PyPI). No GPU or model here, so LLM, embedding and image steps are tested only
  against fakes. Say so in every PR.
- Commit trailer:
  `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>` and
  `Claude-Session: https://claude.ai/code/session_01FxKMDUhE6n5p49PSbX16oP`.
  PR body ends with the Claude Code line and the session link.
- Never edit `results/` content in git. `results*/` and `atlas/` are gitignored (add `atlas/` in P2).
- Facts on cards (counts, dollars, dates, emails) come **only from data**, never from the LLM.

## 3. Existing inputs (contracts already in the code)

- `{out}/summaries/{pid}.json` (from `summarize.summarize_portfolio`): keys `portfolio`
  (search block: `query_type`, `searched_for`, `label`, `group`, `retrieved_at`, `portfolio_id`),
  `overview` (`n_grants`, `total_award_latest_fy`, `activity_codes`{code:n}, `institutes`,
  `program_officers`, `funding_opportunities`, `organizations`, `project_end_years`{yyyy:n},
  `spending_categories`), `summary` (meta incl. `model`, `generated_at`, `source_sha256`,
  `timing`), `cited_ids_not_in_portfolio`, `synthesis_markdown`, `grant_digests`
  [{`core_project_num`, `title`, `research_question`, `specific_aims`, `approach`,
  `methods_and_technologies`, `model_systems`, `research_area`, `outputs`, `keywords`}].
- `{out}/grants/{pid}.json`: full grant entries (PIs, org, dates, funding, abstract, url).
- `{out}/matchmaker/program_officers_all.tsv`: `name`, `first_name`, `last_name`,
  `institute`, `email`, counts. Emails come from here when present.
- Portfolio id prefixes: `po_` officer, `opp_` opportunity, `txt_` text, `group_` group.
- `summarize.py` helpers to reuse: `Prompt`, `load_prompts`, `GRANT_ID_RE`, `_sha256`
  (from landscape), `OllamaClient.chat_json`.

## 4. New config (add to `config/config.yaml`)

```yaml
cards:
  enabled: true
  include: [program_officer]        # also: opportunity, text, group
  size: [1920, 1080]                # px, 16:9 (PowerPoint default)
  deck: true                        # cards/deck.pptx + cards/deck.pdf
  prompt: workflow/prompts/flashcard.txt
  image:                            # phase 4
    backend: none                   # none | diffusers | comfyui
atlas:
  enabled: true
  path: atlas                       # shared across runs of this project
  embed_model: nomic-embed-text
  synthesis_weight: 0.25            # share of the synthesis embedding in an officer's vector
  similarity: spearman              # spearman | cosine
  top_k: 3
  min_rho: null
  resolution: 1.0
  seed: 42
  name_modules: true                # local LLM names each module (phase 3)
```

## 5. Data contracts (new)

**Card JSON** `{out}/cards/{pid}.json`, `schema_version: 1`:
```
portfolio_id, kind (program_officer|opportunity|text|group),
officer {name, institute, email|null},
facts {n_grants, total_award_latest_fy, activity_codes{}, project_end_years{},
       ending_within_2y, top_organizations[≤3], retrieved_at},
content {focus (≤25 words), core_questions[3-5], models_approaches[5-8],
         themes[3-5], example_grants[{id,title,why}] (2-3), quiz[{q,a}] (3-5)},
cited_ids_not_in_portfolio[], source {summary_file, summary_sha256, model, generated_at}
```
**Card files**: `{pid}_front.png`, `{pid}_back.png`, `{pid}.pdf` (2 pages);
`deck.pptx`, `deck.pdf` (fronts and backs interleaved, sorted by officer name).

**Atlas SQLite** `{atlas}/atlas.sqlite`:
- `officers(po_key PK, name, institute, email, first_seen, last_updated, latest_version)`.
  `po_key` = `slugify(last first)`, the same as the `po_` query id without its prefix.
- `versions(version_id PK, po_key, portfolio_id, kind, summary_path, summary_sha256,
  retrieved_at, summarized_at, added_at, n_grants, total_award, card_json, synthesis_text)`
  (a new row only when `summary_sha256` changes).
- `grants(core_project_num, version_id, title, pis_json, org, text_sha256)`: kept for the PI work.
- `grant_vectors(text_sha256, model, dim, vector BLOB float32, PK(text_sha256, model))`:
  re-embed only on new text or a new model.
- `officer_vectors(version_id, model, synthesis_weight, vector BLOB)`.
- `builds(build_id PK, built_at, params_json, modules_json)`; the previous build is used
  to keep module numbers stable.

**Atlas build outputs** `{atlas}/build/`: `correlation_spearman.tsv`,
`correlation_cosine.tsv`, `edges.tsv` (a, b, rho, cosine), `modules.tsv` (po_key, module,
module_name), `build.json` (params, counts, modularity), and **`{atlas}/network.html`**
(self-contained).

---

## 6. Phases and steps

### Phase 1: Flashcards (PR "Officer flashcards: cards, PNG/PDF, deck")
- [x] **P1.1** Shared test fixtures: move `FakeOllama` to `tests/conftest.py`. Add card-JSON
      replies (when the system prompt contains "flashcard") and `/api/embed` (deterministic
      vectors from a hash of the text). Add `tests/data/summary_po.json`, a real summary
      made with the fake from `raw_po.json`; commit it.
- [x] **P1.2** `workflow/prompts/flashcard.txt` (=== SYSTEM === / === USER ===). Input:
      synthesis + compact digests + facts. Output: the JSON `content` block exactly. The
      prompt says: cite only the provided grant IDs, no generic filler, ≤25-word focus.
- [x] **P1.3** `nih_reporter/cards.py`, content step:
      `card_facts(summary, grant_doc, emails)` (pure data);
      `build_card(summary_path, cfg, client, emails=None) -> dict` (facts come from the
      summary's overview, so the grant file isn't needed)
      (LLM via `chat_json` with `think` from config; validate lengths, trim lists;
      citation check with `GRANT_ID_RE` against the portfolio; one retry on bad JSON);
      `load_emails(matchmaker_dir) -> {po_key: email}`.
- [x] **P1.4** `cards.py`, visuals and HTML: `svg_bar(dict)`, `svg_timeline(years)`
      (inline SVG, no deps); `CARD_CSS`; `card_fragment(card, side) -> str` (div only,
      reused by the viewer); `card_page(card, side, size) -> str` (full HTML page).
      Layout: front = name, institute, focus, grant-type bar, end-year timeline,
      $ + n grants, email, big "What does this officer fund?"; back = 3 columns
      (Core questions | Models & approaches | Themes) + example grants + quiz strip.
      Long text is clamped with CSS so nothing overflows the fixed size.
- [x] **P1.5** `cards.py`, rendering: `render_cards(cards, out_dir, size)`. One Playwright
      browser for all cards: `set_content`, `screenshot` → PNG, `page.pdf(width, height)`
      → per-card PDF (front + back pages). `chromium_path()` picks
      `PLAYWRIGHT_CHROMIUM` / `/opt/pw-browsers` if present, else the default. Clear error
      if Playwright or Chromium is missing (superseded: see browser.py and `nih-reporter setup`).
- [x] **P1.6** `cards.py`, deck: `build_deck(png_pairs, pptx_path, pdf_path)` (python-pptx,
      13.333×7.5 in, picture full-bleed; PDF by merging the per-card PDFs with `pypdf`).
- [x] **P1.7** Snakefile: `CARDS_CFG`; `card_portfolios()` = portfolios filtered by
      `include`. Rules `card_content` (in: summary + grant file; out: `cards/{pid}.json`;
      `resources: ollama=1`; params = content-only cfg), `card_render` (out: front/back
      PNG + PDF), `card_deck` (all → `deck.pptx`, `deck.pdf`). Add to `rule all` when
      `cards.enabled and summarize.enabled`.
- [x] **P1.8** CLI `nih-reporter cards SUMMARY_JSON_OR_DIR... [--config] [--out-dir]
      [--no-deck]` (finds the grant file next to it: `../grants/{pid}.json`).
- [x] **P1.9** Deps: `python-pptx`, `playwright` in `pyproject.toml` and `environment.yml`.
      Config block `cards:` (§4).
- [x] **P1.10** Tests: content validation and trimming, citation flag, facts from data,
      SVG output, fragment and page HTML contain the key fields, render (skipped if Chromium
      is unavailable; checks the PNG is 1920×1080 and the PDF has 2 pages), deck has 2×N
      slides, Snakemake e2e with fake Ollama. Visually inspect 2 rendered cards (Read the PNG).
- [x] **P1.11** README "Flashcards" section; CHECKLIST; PR.
- Acceptance: for each officer, front/back PNG at exactly 1920×1080 with no text overflow,
  a 2-page PDF, and a deck with 2×N slides; facts match the summary; all tests pass.

### Phase 2: Atlas and network viewer (PR "Officer atlas: embeddings, Spearman network, modules, viewer")
- [x] **P2.1** `OllamaClient.embed(texts: list[str], model) -> list[list[float]]`
      (`POST /api/embed {"model", "input": [...]}` → `embeddings`; batches of 32; same
      retry policy; nomic models get the `search_document: ` prefix).
- [x] **P2.2** `nih_reporter/atlas.py`, store: `Atlas(path)` (creates the schema in §5),
      `add_summary(summary_path, grant_path, card_path|None, cfg, client) -> po_key`
      (officer portfolios only; upsert officer; new version only if the sha changed; embed
      grant digest texts not yet in `grant_vectors`; embed the synthesis (first ~6000
      chars, without the appendix); store the officer vector =
      normalize((1-w)·mean(grant vecs) + w·synth vec)), `list_officers()`, `remove(po_key)`.
      Digest text = title + question + aims + approach + methods + models + area.
- [x] **P2.3** `atlas.py`, analysis: `similarity(vectors, method)` (center by the column
      mean across officers, then pandas `.corr(method="spearman")` on the transposed
      matrix; cosine on the centered vectors); `edges(sim, top_k, min_rho)` (undirected,
      dedup, keep weight > 0); `modules(G, resolution, seed)` (networkx
      `louvain_communities`, isolated nodes become their own modules);
      `stabilize(new, previous)` (greedy max-Jaccard relabel); `build(cfg)` writes §5
      outputs and a `builds` row. Handles n < 3 (no modules; viewer still works).
- [x] **P2.4** Vendor `vis-network` 9.1.9 standalone UMD
      (`npm pack vis-network@9.1.9`, take `standalone/umd/vis-network.min.js`) into
      `nih_reporter/assets/` with its LICENSE; add to package data.
- [x] **P2.5** `nih_reporter/templates/network.html` + `atlas.render_viewer(build, out)`.
      Inline the JS + CSS + JSON data (nodes: id, label, module, size=n_grants, title
      tooltip, card fragments front and back; edges: rho, cosine). UI: physics layout,
      colour = module, edge width = rho, rho slider (hides weaker edges), search box,
      module filter and legend, side panel on click with the front/back card toggle,
      neighbours list (rho), link to the summary .md (relative path recorded in the
      version row). Heatmap tab (an SVG or HTML table of the matrix, ordered by module).
      Single file, works offline.
- [x] **P2.6** Snakefile: rule `atlas_add` (per officer pid; in: summary, grant file, card
      json if cards are on; out: `{out}/atlas_added/{pid}.json` marker;
      `resources: atlas=1, ollama=1`); rule `atlas_build` (in: all markers; out:
      `{out}/atlas_added/build.json`, also writing to the atlas dir). `run` passes
      `--resources ollama=1 atlas=1`. Add `atlas/` to .gitignore.
- [x] **P2.7** CLI group `nih-reporter atlas`: `add SUMMARIES_DIR [--config]`, `build`,
      `list`, `remove PO_KEY`, `view` (prints the path and tries `webbrowser.open`). All
      take `--atlas PATH`, defaulting from the config, else `atlas/`.
- [x] **P2.8** Deps: `networkx`. Config block `atlas:` (§4).
- [x] **P2.9** Tests: embed client (fake `/api/embed`), store upsert/versioning/re-embed
      only on change, similarity on synthetic vectors (two planted clusters → two
      modules; centering removes the shared component), top-k edges, stable relabel, n<3,
      viewer HTML contains the data plus inlined vis-network and loads in Chromium without
      console errors (Playwright; click a node and the panel shows the card), e2e via
      Snakemake with the fake.
- [x] **P2.10** README "Officer network" section; CHECKLIST; PR.
- Acceptance: `network.html` opens offline; clicking a node shows its card; adding a new
  summary later updates the atlas without re-embedding unchanged grants; modules keep their
  numbers when an unrelated officer is added.

### Phase 3: CLI, refresh, scheduling, module names (PR "Refresh, scheduling, module names")
- [x] **P3.1** Synthesis cache in `summarize.py`, keyed on (content_key, prompt digests,
      digest-block hash), so a re-run with unchanged grants skips the LLM synthesis
      (Snakemake deletes outputs before rerunning, so a cache is needed).
- [x] **P3.2** `nih-reporter refresh CONFIG`: run with `--forcerun fetch_query matchmaker`
      then everything downstream; unchanged portfolios hit the digest and synthesis caches.
      Ends with a short "what changed" report (new or ended grants per officer, module
      moves) written to `{out}/refresh_report.md`.
- [x] **P3.3** Module naming: `atlas.name_modules` → one local-LLM call per module, given
      its members' themes and focus (cached by member set). Shown in the legend and modules.tsv.
- [x] **P3.4** `profiles/server/config.yaml` (cores, resources ollama=1 atlas=1,
      rerun-triggers) and `docs/scheduling.md` (cron line + systemd timer example for
      `nih-reporter refresh`).
- [x] **P3.5** Tests, README, CHECKLIST, PR.

### Phase 4: AI illustrations (PR, after the user names an image model)
- [ ] **P4.1** `cards.image.backend`: `diffusers` (local FLUX.1-schnell / SDXL-Turbo) or
      `comfyui` (HTTP API). Prompt built from themes and models (no text in the image).
      Unload Ollama first (`keep_alive: 0` request). Run after all text steps, with
      `resources: gpu=1`. Cache by prompt hash. Image placed in the card front's image slot.
- [ ] **P4.2** Tests with a fake backend; README; PR.

### Phase 5 (later): PI network
- Reuse `grants`/`grant_vectors`: PI ↔ officer bipartite counts, PIs repeatedly funded per
  module, a PI similarity network; reading list per module.

## 7. Server test notes (hand to the server agents per phase)
- P1: rebuild env from environment.yml; `nih-reporter setup`; `nih-reporter cards results_mm/summaries/`;
  open `results_mm/cards/deck.pptx`; check text fits, facts are correct, and quiz quality.
- P2: `ollama pull nomic-embed-text`; `nih-reporter atlas add results_mm/summaries/ && nih-reporter atlas build`;
  open `atlas/network.html`; click nodes; run Matchmaker on a second aims page and add it
  to grow the atlas.

## 8. Open questions / risks
- With 7 officers, modules are trivial; this needs ~20+ to be informative (grow it via several aims pages).
- Spearman on embedding dimensions is unusual; keep cosine alongside and compare once n is larger.
- Chromium is downloaded into the conda env by `nih-reporter setup` (needs internet once).
- Card text length vs fixed size: clamp in CSS; tune the prompt limits after the first server look.

## 9. Progress log
- 2026-12-04: plan written and approved; no code yet. Next: P1.1.
- 2026-12-04: P1.1 (tests/conftest.py FakeOllama with flashcard + /api/embed; tests/data/summary_po.json) and P1.2 (prompt) done. Next: P1.3.
- 2026-12-04: P1.3–P1.6 done in nih_reporter/cards.py (build_card, svg charts, card_fragment/page/document, render_cards via Playwright, build_deck). Worst-case content checked visually at 1920x1080: fits. Next: P1.7 Snakefile.
- 2026-12-04: P1.7–P1.11 done: Snakefile card_content/card_render/card_deck (card rules constrained to po_/opp_/txt_/group_ ids to avoid deck.pdf ambiguity); render_cards runs on a worker thread when an asyncio loop is running (Snakemake 9 run: blocks); `nih-reporter cards`; tests/test_cards.py (10); README Flashcards. Phase 1 complete -> PR. Next: Phase 2 (P2.1) after the user's server test.
- 2026-12-04: Phase 1 revisions (user feedback): all software in environment.yml (conda-forge `playwright-python` — NOT `playwright`, which is the Node CLI — plus Chromium's libs; networkx added for P2); nih_reporter/browser.py installs Chromium into $CONDA_PREFIX/share/playwright-browsers on demand, falls back to env libs; `nih-reporter setup`; `run` pre-flight check. Text fitting: FIT_JS measures each .fit area and shrinks font until all lines fit (no mid-sentence clamps); Inter font embedded (assets/fonts, OFL). 66 tests pass; full e2e (matchmaker→cards) 37/37.
- 2026-12-05: pulled main (PR #5: browser configure() before driver spawn, _digest_cell placeholder, config_matchmaker.yaml). P2.1–P2.8 done: llm.embed/check_model; atlas.py (store, ensure_vectors, similarity/edges/modules/stabilize, build); viewer.py + templates/network.html (vis-network 9.1.9 vendored in assets/js); Snakefile atlas_add/atlas_build; `nih-reporter atlas add|build|list|remove|view`; config atlas block; also fixed `run` arg order (targets before --forcerun/--resources). Smoke test: 9 synthetic officers in 3 planted topics -> 3 modules, viewer loads with no console errors, nrSelect opens card. Next: P2.9 tests.
- 2026-12-05: P2.9 tests/test_atlas.py (11) + browser regression test; P2.10 README 'Officer network'. 78 tests pass. Snakemake e2e: atlas_add/atlas_build added onto a cached run (4 steps), rerun = nothing to do. Phase 2 complete -> PR. Next: user's server test, then Phase 3.
- 2026-12-05: Phase 3 started (user validated phase 2 on the server: 7 officers, 3 modules, NCI immunotherapy cluster coheres, NIDCR separate). P3.1 done: synthesis cache (summaries/cache/synthesis/{pid}.json, key excludes retrieval date), card-text cache (cards/cache/{pid}.json), atlas versions keyed on summarize.content_sha (content, not file timestamps). 81 tests. Next: P3.3 module names, then P3.2 refresh.
- 2026-12-05: P3.2 nih_reporter/refresh.py + `nih-reporter refresh` (snapshot -> forced run -> diff -> refresh_report.md + refresh_reports/); P3.3 module names (prompts/module_name.txt, module_names table cached by members+versions, singletons = top theme; modules.tsv, build.json, viewer); P3.4 profiles/server/config.yaml, workflow/slurm/refresh.sbatch, docs/scheduling.md; P3.5 tests (88) + README. E2E: two refreshes on live data, second = 0 digests/0 syntheses run, atlas no new versions. Phase 3 complete -> PR. Next: user's server test; Phase 4 (AI illustrations) needs the user's image model.
- 2026-12-05: Phase 3 validated on the cluster (gpu2v100): refresh ×3 (2 in-session + 1 sbatch on gpu031), 467 digests and 7 syntheses from cache by the 2nd/3rd runs, 0 new atlas versions from the 2nd run on, 3 model-named modules rendered in network.html, sbatch started+killed its own Ollama (start+stop logic verified), scheduled monthly via login-node cron (scrontab disabled here). 88/88 tests.
