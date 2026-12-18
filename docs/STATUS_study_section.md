# Study-section mode: status and handoff (after S1–S3)

Written 2026-12-18 before starting Phase S4. Read this first when resuming; the full design
is in `docs/PLAN_study_section.md` (decisions §2, phases §6, progress log §10).

## Where things stand

| Phase | What | PR | State |
|---|---|---|---|
| S1 | similar funded grants → overlap screen → ranked study sections | #11 | merged |
| S2 | rosters → reviewers matched to RePORTER profiles → their grants + papers | #12 | merged |
| S3 | reviewer summaries → reviewer flashcards → reviewer network with the aims node | #13 | open (commit `05cace0` + this note) |
| S4 | fit, novelty, sweet spot (P4.1–P4.5) | – | not started |

- Repo `JakeLehle/NIH-RePORTER-Retriever`. Work branch: `claude/nih-grants-portfolio-scraper-qa9bku`.
  The user merges PRs into `main` himself. After a merge, fast-forward the branch to
  `origin/main` before the next phase.
- Tests: 146 pass (`test_study_section.py` 14, `_s2.py` 20, `_s3.py` 12, plus the earlier
  PO-mode suites).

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
```

Orchestration lives in `nih_reporter/studysection.py`, which both the CLI and Snakemake use:
`settings`, `out_dir`, `atlas_settings`, `reviewers_enabled`, `card_settings`, `run_similar`,
`run_overlap`, `run_sections`, `run_rosters`, `run_member(s)`, `members_report`,
`run_reviewer_summary`, `run_reviewer_card`, `run_reviewer_atlas`, `run_reviewers`, and
`run(text, cfg, out, overlap, members, reviewers)`.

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
atlas/atlas.sqlite, network.html, build/*.tsv|build.json (S3; build/anchor_similarity.tsv = aims vs each reviewer)
atlas_added/rv_<key>.json, build.json                    (S3, Snakemake markers)
```

## Entry points

- CLI `nih-reporter studysection AIMS` (alias `ss`): `--no-overlap`, `--sections-only`,
  `--members-only`, `--meetings N`, `--activity-code`, `--n-sections`, `--include-sep`,
  `--pin`, `--exclude`, `--stop-on`, `--model`, `--port`, `--out-dir`, `-c CONFIG`.
  It needs an Ollama model when the overlap screen or the reviewer steps run.
- Snakemake: `workflow/rules/study_section.smk` is included when `study_section.enabled`.
  `nih-reporter run CONFIG --target study_section`. The rules are:
  - S1: `ss_similar → ss_overlap → ss_sections`.
  - S2: `ss_rosters` (checkpoint) `→ ss_member` (one per rvid) `→ ss_members`.
  - S3: `ss_summary → ss_summaries` (marker `summaries/reviewers.done`),
    `ss_card_content → [ss_card_images] → ss_card_render → ss_card_deck`, and
    `ss_atlas_add → ss_atlas_build`.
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

## Live results so far (real data; fake LLM for the LLM steps)

- S1: 500 similar → 437 in the FY2023–27 pool → 412 with a section. Top sections: GHD 10%,
  GCAT 6%, MNG 4%.
- S2 (GHD only, `--meetings 1`): 24 standing + 13 temporary = 37 people; all matched
  (35 high, 2 medium); 130 grants, 968 papers.
- S3: 37 summaries; 37 cards (a 74-slide deck); a network of 37 nodes, 69 links and
  6 modules with the aims star. CLI took 46 s; Snakemake ran 152/152 jobs; a rerun does nothing.
- Not yet run with the real LLM (qwen3.8:27b on Arc). That is the open server item in
  `docs/CHECKLIST.md`.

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
  Add S4 branches before step 7 ("flashcard"), keyed on distinctive phrases in the new
  system prompts.
- Standalone fake server: `python /tmp/claude-0/e2e/fake_ollama.py` (port 11555). Stop it
  with `pkill -f /tmp/claude-0/e2e/fake_ollama.py`.
- e2e configs:
  - `/tmp/claude-0/e2e/ss/config.yaml` for the CLI. Output: `/tmp/claude-0/e2e/s2cli`.
    Command: `nih-reporter ss config/specific_aims.txt -c /tmp/claude-0/e2e/ss/config.yaml --out-dir /tmp/claude-0/e2e/s2cli --n-sections 1 --meetings 1 --no-overlap`.
  - `/tmp/claude-0/e2e/s2smk/config.yaml` for Snakemake. Output:
    `/tmp/claude-0/e2e/s2smk/out/study_section`.
  - Both set `summarize.enabled: false` and `study_section.reviewers.enabled: true`.
- Chromium: the card renderer first tries to download Chromium (blocked here). Each
  render job then falls back to the preinstalled browser, which makes Snakemake slow in
  this sandbox. This is harmless.
- The tests' fake roster/PubMed fixtures (`FakeMemberAPI`, `FakeEUtils`, `FakeFetcher`,
  `section_pages`, `VANCE_M`) live in `tests/test_study_section_s2.py`. The S3 fixture
  builder `make_member(root, key, name, topic, section, role, n_grants, n_papers)` is in
  `tests/test_study_section_s3.py`.

## Conventions and rules (from the user)

- All software goes in the conda env (`environment.yml`); the env must rebuild cleanly.
  No new package so far beyond S2's beautifulsoup4 + lxml.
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

## Phase S4: what is next (plan §6, decisions S9–S11)

- **P4.1** `fit.py` + `workflow/prompts/member_fit.txt`. Per reviewer:
  - an embedding similarity of the aims to the reviewer's atlas vector (reuse
    `build/anchor_similarity.tsv` or `atlas.anchor_similarity`);
  - an LLM class: core expertise / adjacent (novel but relevant) / peripheral / outside;
  - the questions the aims address, likely critiques, and what would excite them.

  Blend: `fit.embed_weight` 0.4 + LLM 0.6. Inputs are the aims text and the reviewer
  summary (`summaries/rv_*.json`).
- **P4.2** Section fit (`section_fit.txt`):
  - an aims × member coverage table (an aim is covered when at least 2 members are core or adjacent);
  - the share of members in the adjacent band, and novelty;
  - a verdict and recommended section, ready for the PHS Assignment Request Form.

  Outputs: `fit/member_fit.csv`, `fit/section_fit.md`.
- **P4.3** `sweetspot.py` + `nih-reporter sweetspot --po-run results_mm --ss-run results_mm/study_section`:
  - a PO × section matrix, plus a fit-vs-novelty scatter in `sweet_spot.html`;
  - the top 3 pairs, with framing advice from the LLM.

  PO fit comes from the PO run: `matchmaker/program_officers.tsv`, `program_officers_all.tsv`,
  `similar_projects.tsv`, `selection.md`, `summaries/po_*.json` (gaps), and `cards/po_*.json`.
- **P4.4** Refresh: rosters change each cycle, so the refresh diff should report members
  who joined or left (`refresh.snapshot` / `diff`).
- **P4.5** README, CHECKLIST, config comments, policy note. The report must say that an
  LLM fit judgment is advice, not a score prediction.
- Open design points to settle when starting S4:
  - how to split the aims into individual aims for the coverage table (LLM, or a heading heuristic);
  - whether the member fit runs inside Snakemake per rvid (like `ss_summary`) or as one job;
  - how PO fit is scored from the PO run's outputs.
