# Study-section mode: status and handoff (S1–S4)

Written 2026-12-18 before Phase S4; updated when S4 was built. Read this first when resuming; the full design
is in `docs/PLAN_study_section.md` (decisions §2, phases §6, progress log §10).

## Where things stand

| Phase | What | PR | State |
|---|---|---|---|
| S1 | similar funded grants → overlap screen → ranked study sections | #11 | merged |
| S2 | rosters → reviewers matched to RePORTER profiles → their grants + papers | #12 | merged |
| S3 | reviewer summaries → reviewer flashcards → reviewer network with the aims node | #13 | merged |
| S4 | aims split → member fit + novelty → section fit → PO × section sweet spot; refresh roster changes | #14 | merged |

- Repo `JakeLehle/NIH-RePORTER-Retriever`. Work branch: `claude/nih-grants-portfolio-scraper-qa9bku`.
  The user merges PRs into `main` himself. After a merge, fast-forward the branch to
  `origin/main` before the next phase.
- Tests: 163 pass (`test_study_section.py` 14, `_s2.py` 20, `_s3.py` 12, `_s4.py` 12,
  `test_networks.py` 5, plus the earlier PO-mode suites).

## Pipeline, end to end

```
aims (.txt/.docx/.pdf)
 S1  similar.find_similar      Matchmaker top 500 → API records → latest competing review per core grant
     overlap.screen            embed aims (+ paragraphs) and abstracts; top 10 (+ cos ≥ 0.85) → LLM verdict
     sections.rank_sections    Σ 1/log2(rank+1) × recency, one vote per core grant; CSR index labels kinds
 S2  rosters.fetch_rosters     CSR section page → standing roster + last N meeting rosters (* = temporary)
     members.process_member    name → PI profile (org similarity, confidence), grants (last 5 FY), papers
     pubmed.member_papers      RePORTER grant-linked PMIDs + PubMed author search with affiliation check
 S3  reviewers.summarize_reviewer   grant digests + papers → one synthesis per reviewer
     cards.build_card (kind=reviewer) → render → deck
     atlas.Atlas.add_summary / atlas.build(anchor=aims) → network.html
 S4  fit.split_aims             "Aim N" headings → else LLM (aims_split.txt) → else the whole page; + aims embedding
     fit.member_fit             per reviewer: LLM class + per-aim level + novelty_to_them; anchor rho; closest item
     fit.section_fit            score members, coverage per aim, section score, LLM verdict → recommended section
     sweetspot.build            PO fit (Matchmaker share + officer-atlas percentile) × section → pairs + advice
```

Orchestration lives in `nih_reporter/studysection.py`, which both the CLI and Snakemake use:
`settings`, `out_dir`, `atlas_settings`, `reviewers_enabled`, `card_settings`, `run_similar`,
`run_overlap`, `run_sections`, `run_rosters`, `run_member(s)`, `members_report`,
`run_reviewer_summary`, `run_reviewer_card`, `run_reviewer_atlas`, `run_reviewers`,
`fit_enabled`, `fit_sections`, `run_aims`, `run_member_fit`, `run_section_fit`, `run_fit`, and
`run(text, cfg, out, overlap, members, reviewers, fit)`. The sweet spot is `sweetspot.build`
(it reads both a PO run and a study-section run).

## Output layout (`<output_dir>/study_section/`)

```
similar/similar_grants.json, aims_extracted.txt, matchmaker_projects.json
overlap/overlap.json, overlap_report.md                  (S1; skipped with --no-overlap)
sections/sections.json, section_ranking.md|csv           (S1)
rosters/<SECTION>.json, members.json, rosters.md         (S2; members.json = merged people, keys rv_<last>_<first>)
members/<rv_key>/member.json, pubs.json, query.json      (S2; pubs have abstracts)
members/members.md, members.tsv, unresolved.csv          (S2)
grants/rv_<key>.json                                     (S2; standard grant-file format, query_type "reviewer")
summaries/rv_<key>.json|md, summaries/cache/             (S3)
cards/rv_<key>.json|_front.png|_back.png|.pdf, deck.pptx|pdf, cards/cache/   (S3)
atlas/atlas.sqlite, network.html, build/*.tsv|build.json (S3; build/anchor_similarity.tsv = aims vs each reviewer,
                                                          build/reviewer_history.tsv = added / roster dates / status)
atlas_added/rv_<key>.json, build.json                    (S3, Snakemake markers)
fit/aims.json                                            (S4; method, aims[{id,title,summary}], text, embedding)
fit/members/rv_<key>.json, fit/cache/                    (S4; one fit per reviewer, LLM replies cached)
fit/section_fit.json|md, member_fit.json|csv             (S4; recommended section, coverage, verdicts)
sweet_spot.json|md|html, sweet_spot_cache/               (S4; PO × section matrix, scatter, advice)
../networks.html                                         (<output_dir>/networks.html: officer | reviewer tabs)
```

## Entry points

- CLI `nih-reporter studysection AIMS` (alias `ss`): `--no-overlap`, `--sections-only`,
  `--members-only`, `--no-fit`, `--meetings N`, `--activity-code`, `--n-sections`, `--include-sep`,
  `--pin`, `--exclude`, `--stop-on`, `--model`, `--port`, `--out-dir`, `-c CONFIG`.
  It needs an Ollama model when the overlap screen or the reviewer steps run.
- CLI `nih-reporter sweetspot`: `-c` (default `config/config_matchmaker.yaml`), `--po-run`
  (default `output_dir`), `--ss-run` (default the study-section dir), `--out`, `--top-pairs`,
  `--no-llm` (matrix only), `--model`, `--port`. Needs `summaries/po_*.json` in the PO run and
  `fit/section_fit.json` in the study-section run.
- Snakemake: `workflow/rules/study_section.smk` is included when `study_section.enabled`.
  `nih-reporter run CONFIG --target study_section`. The rules are:
  - S1: `ss_similar → ss_overlap → ss_sections`.
  - S2: `ss_rosters` (checkpoint) `→ ss_member` (one per rvid) `→ ss_members`.
  - S3: `ss_summary → ss_summaries` (marker `summaries/reviewers.done`),
    `ss_card_content → [ss_card_images] → ss_card_render → ss_card_deck`, and
    `ss_atlas_add → ss_atlas_build`.
  - S4: `ss_aims → ss_fit` (one per rvid) `→ ss_section_fit`, then `ss_sweetspot` when
    Matchmaker and summarize are on (it needs `summaries/po_*.json`). Flags in the .smk:
    `SS_FIT`, `SS_SWEET`.
  - `ss_targets()` adds the deck and the atlas build when they are enabled. The wildcard
    `rvid = rv_...` is constrained, so it never collides with the officer rules (`po_|opp_|txt_|group_`).
- `nih-reporter doctor` checks that every host is reachable and that Ollama models are available.

## Config (`study_section:` block in both configs; defaults in `studysection.DEFAULTS`)

```
aims (null → matchmaker.aims_file), embed_model (null → atlas.embed_model)
similar: limit 500, recent_fy 5, activity_codes []
overlap: enabled, check_top 10, cosine_flag 0.85, stop_on null|partial|substantial
sections: n_sections 3, include_sep false, pin [], exclude [], old_review_weight 0.5, cache_days 30
roster: enabled, meetings 3, cache_days 30
members: fiscal_years 5, resolve_fiscal_years 10, pub_years 5, max_pubs 40, cache_days 30, overrides {}
reviewers: enabled null (→ summarize.enabled), cards, atlas, max_paper_chars 18000, prompt, card_prompt
atlas: path null (→ <study_section>/atlas), anchor true, anchor_top_k 5   (other keys come from top-level atlas:)
fit: enabled null (→ reviewers on), embed_weight 0.4, prompt, section_prompt, aims_prompt
sweet_spot: enabled true, top_pairs 3, po_top 10, prompt
ncbi (top level): email null, api_key_env NCBI_API_KEY (the key is read only from the env var)
```

## Key implementation facts (the non-obvious ones)

**S1**
- Matchmaker "all projects" times out, so the search uses active projects only.
- Each core grant votes once, with the section of its latest type-1/2 record.
- "NSS" counts as no section.
- Bracketed codes that are not in CSR's index are retired sections ("not current CSR").

**S2**
- Rosters: parsing keys on eRA URLs (`roster.era?CID=`, `preRosIndex.era?AGENDA=`), not on page layout.
  NIH staff (SRO etc.) are dropped.
- Matching:
  - `members.org_similarity` ignores the GENERIC words (UNIVERSITY, MEDICINE…) when the
    distinctive words disagree.
  - Surname variants: `compound_parts` ("DAVIS ARMSTRONG" → both parts) and a middle name
    used as the surname (Fonseca → Carvalho). Standalone parts must be more than 2 letters.
    A compound match caps confidence at medium.
  - `LOGIC_VERSION = 2` is in the member cache digest. Bump it when the matching logic changes.
- PubMed:
  - Query form: unquoted `Last, First[FAU] OR "Last FM"[au]` with a date range.
  - Common names (more than ~300 hits) are narrowed with `[ad]` institution words and get
    no name-only papers.
  - 3 requests/s, or 10 with a key. The email is never sent unless the user sets one.
- Display names: middle words of 2 letters or fewer stay upper case ("Stephen CJ Parker").

**S3**
- No per-paper digests (a deviation from the plan). Papers go straight into the synthesis.
  `reviewers.paper_blocks` shortens abstracts evenly (250–900 chars) and drops
  middle-author papers first. A reviewer with no grants and no papers gets a stub note
  and no LLM call.
- Summary JSON:
  - `kind: "reviewer"`;
  - `portfolio.portfolio_id = rv_key`;
  - `reviewer{name, institution, sections, role_line, match, profile_id}`;
  - `overview` holds the grant overview plus `n_papers`, `papers_by_year`, `n_first_or_senior`, `n_grant_linked`;
  - `papers` (no abstracts), `synthesis_markdown`, `grant_digests`;
  - `cited_ids_not_in_portfolio` (grant IDs and `PMID n`);
  - `summary.pubs_file`.
- Caches:
  - Grant digests are cached under `summaries/cache/<model>/`. The key includes the
    content only, so digests are shared with officer runs on the same model.
  - The synthesis is cached under `summaries/cache/synthesis/<key>.json`.
- Cards (`cards.py`):
  - `build_card` dispatches on `kind`, and `KINDS["rv"] = "reviewer"`.
  - The person block stays under the key `officer`, so the existing deck/sort code works.
  - The front is all data. Grant types are a text line (`_codes_text`), because the bar
    chart overflowed.
  - The back is the LLM's JSON: `focus`, `core_questions`, `models_approaches`, `themes`,
    `recent_directions`, `gaps`, `will_ask` (limits in `REVIEWER_LIMITS`).
  - `_sort_key` sorts by first section, then last name.
- Atlas (`atlas.py`):
  - One store per kind (`Atlas.kind()`). Mixing kinds raises `AtlasError`.
  - Atlas keys drop the prefix (`rv_cy_three` → `cy_three`).
  - Papers are stored as rows in the `grants` table with id `PMID<n>`, text = title +
    abstract (1500 chars).
  - Table `entity_info(po_key, info_json)` holds sections, roles, role_line, n_papers and match.
  - `build(path, cfg, client, anchor={"label","text"})` embeds the anchor (stripped,
    20k chars) and centres it with the nodes' mean. It computes Spearman as Pearson on
    ranks with numpy, because pandas' Spearman needs scipy, which is not in the env. It
    writes `build/anchor_similarity.tsv` and `summary["anchor"]`.
  - Module names come from `MODULE_PROMPTS[kind]`.
- Viewer (`viewer.py`, `templates/network.html`):
  - Labels per kind, `__TITLE__` replaced everywhere, and per-node `group`/`role_line`/`facts`.
  - Colour by module or by group. Reviewers default to colouring by section when there
    is more than one section.
  - The anchor is drawn as a star node with dashed edges and has its own panel.
- Policy: every reviewer output carries "NIH policy: do not contact study-section members
  about an application." No contact details are stored (the card `email` is always None).

**S4** (`fit.py`, `sweetspot.py`; prompts `aims_split.txt`, `member_fit.txt`, `section_fit.txt`,
`sweet_spot.txt`)
- Aims split: `fit.aims_from_headings` needs at least 2 distinct numbered "Aim N" /
  "Specific Aim N" headings (Arabic or Roman). Otherwise the LLM splits; otherwise one aim.
- Member fit = 0.4 × percentile(anchor rho) + 0.6 × class score (core 1, adjacent 0.8,
  peripheral 0.35, outside 0). Novelty = 0.5 × LLM novelty_to_them (high 1 / medium 0.5 /
  low 0) + 0.5 × percentile(1 − max cosine of the aims to any of the reviewer's items).
  A reviewer with no grants and no papers is class "unknown", no LLM call, no score.
- Section score = 0.4 × share of aims covered (≥ 2 core/adjacent members) + 0.35 × mean of
  the top-3 member fits + 0.25 × adjacent share. The LLM adds the verdict and the text for
  the PHS Assignment Request Form (never member names, never "contact").
- Settings stamps (`studysection.settings_stamp`, `STAMPED`): `run_similar`,
  `run_sections`, `run_rosters` and `run_member` write `<out>/.settings/{similar,sections,roster,members}.json`
  (the stage's settings; for similar also the sha256 of the aims text), only when the
  content changes. The matching rules take them as inputs (`ss_stamp()` in the .smk). A
  new stamp is dated 1970 (existing outputs adopted); a changed one gets the current time.
  So CLI-then-Snakemake runs with different settings rerun the stage.
- The S4 prompts are rule inputs (`ss_prompt()` in the .smk), so an edited prompt reruns
  only `ss_aims` / `ss_fit` / `ss_section_fit` / `ss_sweetspot`.
- `fit._norm_reply` maps per-aim labels with `_aim_key` ("Aim 1: …", "1", "Specific Aim
  II"), falls back to order when the counts match, and logs invalid classes.
- The overlap status is reported only when `overlap/overlap.json` is newer than
  `similar/similar_grants.json` (so a `--no-overlap` run does not show an old result).
- PO fit = mean of the Matchmaker share (count ÷ top officer's count, column from
  matchmaker.json `count_source`) and the percentile of the aims' rho in the officer atlas
  (`atlas.anchor_similarity`; the aims vector is reused when the model matches). Pair score
  = PO fit × section score × (0.5 + 0.5 × section novelty). Only the top `top_pairs` get advice.
- Refresh: `refresh.snapshot(..., ss_dir=)` stores reviewers per section and the section
  scores; `roster_changes` reports joined / left / role changes and a changed recommendation.

- Reviewer history (2026-12-28): the reviewer store keeps everyone across runs. Tables
  `roster_seen` (per person × section: role, first/last seen, last meeting, `current`) and
  `retired`. `atlas.update_reviewer_history(path, members.json, retire)` runs before every
  reviewer build (Snakemake `ss_atlas_build` takes `rosters/members.json` as input; the CLI
  `run_reviewer_atlas` too): `record_roster` marks the latest roster (standing = roster
  read date, temporary = latest meeting date) and un-retires returning people; `retire`
  drops people not on the latest roster after `study_section.atlas.retire.temporary_days`
  (365) / `standing_days` (null = keep). People with no roster rows (added before this)
  count as temporary, last seen = `officers.last_updated`. `officer_table` leaves retired
  people out (`include_retired=True` to keep them), so builds, the anchor table and fit
  never see them. Former members (not on the latest roster, not retired) are faded nodes
  with a "Former" toggle. The fit percentiles are over the current members' fits, so
  former members don't move them.
- `<output_dir>/networks.html` (rule `networks_page`, `viewer.render_combined`, CLI
  `nih-reporter atlas networks`): each network page is embedded whole as a JSON string
  (`<` as `\u003c`) and opened in an `iframe` via `srcdoc` the first time its tab is
  clicked, with `<base href>` set to the page's own folder so links resolve. `#officers` /
  `#reviewers` in the URL picks the tab.

## Live results so far (real data; fake LLM for the LLM steps)

- S1: 500 similar → 437 in the FY2023–27 pool → 412 with a section. Top sections: GHD 10%,
  GCAT 6%, MNG 4%.
- S2 (GHD only, `--meetings 1`): 24 standing + 13 temporary = 37 people; all matched
  (35 high, 2 medium); 130 grants, 968 papers.
- S3: 37 summaries; 37 cards (a 74-slide deck); a network of 37 nodes, 69 links and
  6 modules with the aims star. CLI took 46 s; Snakemake ran 152/152 jobs; a rerun does nothing.
- S4 CLI (37 GHD reviewers, real aims → 3 aims by headings): 8 core, 6 adjacent, 10
  peripheral, 13 outside; GHD 0.76, 3/3 aims covered; 50 s.
- S4 full Snakemake (PO mode + study section, `max_officers 4`, 2 sections, 1 meeting):
  318/318 jobs. 3 officer summaries, 71 reviewers (GCAT + GHD). GCAT 0.80 / GHD 0.77 (good
  fit), recommended GCAT, overlap PASS. PO fit: Gilchrist 1.00, Chadwick 0.43, Pazin 0.32.
  Top pair Gilchrist × GCAT 0.64.
- **First server run (2026-12-18, Arc, qwen3.8:27b, `config/specific_aims.pdf` = the
  HPV-HNSCC APOBEC3A neoantigen aims, 2 aims).** Preflight: env rebuilt (bs4/lxml were
  missing), pytest 147 passed / 9 skipped, `doctor` all OK.
  - Smoke test (CLI, 1 section, 1 meeting, 40 reviewers): 1 h 25 min.
  - Full Snakemake run (CONC, CNBT, CIC; 3 meetings; 220 reviewers): 1,329 jobs, 7 h 32 min.
    Matches 156 high / 40 medium / 2 low / 22 not found. Rerun: no-op.
  - Fit: 177 outside / 34 peripheral / 8 adjacent / 0 core / 1 unknown. Top sweet-spot pair:
    Zhong Chen × CIC.
  - Findings and fixes (2026-12-19):
    (B1) after the CLI smoke test, Snakemake kept the 1-section outputs, because CLI-made
    files have no Snakemake metadata, so `params` changes are not seen. Fixed with settings
    stamps.
    The fit classes were too harsh; the member-fit prompt was revised and per-aim matching
    made tolerant. Round 2 of the server check is in `docs/AGENT_BRIEF_server_run.md` §9.
  - Per section (core/adjacent/peripheral/outside):
    - CIC 0/4/19/30, score 0.52;
    - CONC 0/4/13/76, score 0.51;
    - CNBT 0/0/3/71, score 0.15.

    All three verdicts were "poor fit". Most similar grants were reviewed in NCI-J, SEPs or
    DSR rather than in standing sections, so part of the skew is the section choice, not
    only the prompt. CNBT (brain tumours) is the control for over-generosity in round 2.
  - Also from the report:
    - 11 of 220 syntheses cited invented PMIDs (flagged by the checker).
    - network.html is 40 MB with 220 reviewers; deck.pdf is 79 MB.
    - CLIP cut the image style off long prompts; the style now comes first.
    - The monthly refresh now includes study sections and could exceed the 4 h sbatch;
      `refresh.sbatch` asks for 72 h since PR #18.

- **Full test (Arc job 914223, `results_fulltest/`, from scratch).** 1,412/1,412
  steps in 11:59:49 (11 s under 12 h); rerun a no-op. 9 officer portfolios (round 1
  had 7). Classes 143 peripheral / 70 outside / 6 adjacent / 0 core / 1 unknown;
  `compare_fit`: 109 of 220 changed (107 outside → peripheral, 2 adjacent → peripheral).
  Recommended CIC 0.523 (possible fit); CONC 0.481, CNBT 0.21 (poor). Not reported: the
  per-section CNBT control, the spot checks, the `Member fit:` warning count and the timed
  refresh. The user noticed the officer network was "lost": it was still in
  `atlas_fulltest/network.html`, apart from the reviewer one, which led to `networks.html`.

## Testing and e2e setup (this cloud container; paths are lost when it is reclaimed)

- Tests: `source /tmp/claude-0/venv/bin/activate && python -m pytest -q tests/`.
- Fake LLM (`tests/conftest.py`, class `FakeOllama`, fixture `ollama` = port). It picks a
  reply by checking the system prompt, in this order:
  1. image prompt
  2. "scientific overlap"
  3. "reviewer flashcard"
  4. "name groups of nih study-section reviewers"
  5. "member of the study section" (non-JSON)
  6. "name groups of nih program officers"
  7. "flashcard"
  8. format=json → digest
  9. "ANALYST NOTES"/"GRANT DIGESTS" → markdown

  Fake embeddings are hash-based; texts that share a `topic:<x>` tag cluster together.
  S4 branches sit before "reviewer flashcard": "(aims split)", "(member fit)" (class from a
  `topic:<x>` / `'<x> project N'` tag in the reviewer text: eqtl → adjacent, neuro →
  peripheral, other → core; else a hash of the name), "(section fit)", "(sweet spot)".
- Standalone fake server: `python /tmp/claude-0/e2e/fake_ollama.py` (port 11555). Stop it
  with `pkill -f /tmp/claude-0/e2e/fake_ollama.py`.
- e2e configs:
  - `/tmp/claude-0/e2e/ss/config.yaml` for the CLI. Output: `/tmp/claude-0/e2e/s2cli`.
    Command: `nih-reporter ss config/specific_aims.txt -c /tmp/claude-0/e2e/ss/config.yaml --out-dir /tmp/claude-0/e2e/s2cli --n-sections 1 --meetings 1 --no-overlap`.
  - `/tmp/claude-0/e2e/s2smk/config.yaml` for Snakemake. Output:
    `/tmp/claude-0/e2e/s2smk/out/study_section`.
  - Both set `summarize.enabled: false` and `study_section.reviewers.enabled: true`.
  - `/tmp/claude-0/e2e/s4full/config.yaml` for the full S4 pipeline (Matchmaker + summarize
    + study section + sweet spot). Output: `/tmp/claude-0/e2e/s4full/out`. Run with
    `nih-reporter run /tmp/claude-0/e2e/s4full/config.yaml`.
- Screenshots: the system Python has no Playwright; use Node (`NODE_PATH=$(npm root -g)`).
- Chromium: the card renderer first tries to download Chromium (blocked here). Each
  render job then falls back to the preinstalled browser, which makes Snakemake slow in
  this sandbox. This is harmless.
- The tests' fake roster/PubMed fixtures (`FakeMemberAPI`, `FakeEUtils`, `FakeFetcher`,
  `section_pages`, `VANCE_M`) live in `tests/test_study_section_s2.py`. The S3 fixture
  builder `make_member(root, key, name, topic, section, role, n_grants, n_papers)` is in
  `tests/test_study_section_s3.py`.

## Conventions and rules (from the user)

- All software goes in the conda env (`environment.yml`); the env must rebuild cleanly.
  No new package so far beyond S2's beautifulsoup4 + lxml (S4 added none).
- Python 3.11-compatible: no nested same-quote f-strings. Check with
  `ast.parse(src, feature_version=(3,11))`.
- Never paste secrets in chat. The user's email is never sent to outside services. The
  NCBI key is read only from an env var.
- Push only to the work branch. Open PRs with `gh api repos/JakeLehle/NIH-RePORTER-Retriever/pulls`
  (GraphQL/`gh pr` fail here), with the body from a file.
- Commit trailer:
  ```
  Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
  Claude-Session: https://claude.ai/code/session_01FxKMDUhE6n5p49PSbX16oP
  ```
- The PR body ends with "🤖 Generated with [Claude Code](https://claude.com/claude-code)"
  plus the session link. No model names anywhere else.
- AGENTS.md: wakeups for long tasks must be at most 10 min apart (2–5 min in sensitive phases).
- Per-phase routine:
  1. Implement and test.
  2. Run the live e2e with the CLI and Snakemake.
  3. Update the README, `docs/CHECKLIST.md`, and the plan's ticks and progress log.
  4. Commit, push and open a PR.
  5. Report, and ask whether to watch the PR.

## What is next

- The reviewer history and `networks.html` (2026-12-28) need a server run: check
  `<output_dir>/networks.html` opens with both tabs, and `atlas/build/reviewer_history.tsv`
  after a refresh (the first build with this code records everyone as on the latest roster).

- Full end-to-end test on Arc (`docs/AGENT_BRIEF_full_test.md`): everything from scratch in
  `results_fulltest/` + `atlas_fulltest/` with a private Ollama on port 11435, via
  `refresh.sbatch ACTION=run`. It compares the fit with round 1 using
  `workflow/scripts/compare_fit.py` (CNBT as the control) and times a refresh. Then decide
  on the weights and the refresh `--time`. (The narrower round 2 in
  `AGENT_BRIEF_server_run.md` §9 is covered by it.)
- The weights (`fit.embed_weight`, `SECTION_WEIGHTS`, `CLASS_SCORE`) are first guesses;
  tune them after a real run.
- SEP rosters remain out of scope (no standing roster or CSR page).
