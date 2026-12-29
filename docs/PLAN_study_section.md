# Implementation plan: study-section mode (reviewer atlas + sweet-spot report)

Status: **approved 2026-12-18** (all recommendations accepted; S1–S12 locked). Build in
phases; one PR per phase; the user tests each on the server before the next is tuned.

> **Resume protocol (read first after any context compression).**
> 0. Read `docs/STATUS_study_section.md` first: what S1–S3 built, module/function map,
>    output layout, test/e2e setup, conventions, and the S4 starting points.
> 1. Read this file top to bottom; the "Progress log" at the end says where work stopped.
> 2. `git log --oneline -5` and `git status` on branch `claude/nih-grants-portfolio-scraper-qa9bku`.
> 3. Run the tests (`source /tmp/claude-0/venv/bin/activate && python -m pytest -q`).
> 4. After each step: tick its box here, add one line to the Progress log, commit.
> 5. Decisions in §1 are locked once approved. Record any new open question in §9.

---

## 0. Goal

The PO mode answers "which program officer would want this?". The new mode answers
"which study section will review this, who sits on it, and will they find it exciting?".
It then crosses the two answers to find the **sweet spot**: framing that fits a PO's
portfolio gaps *and* reads as relevant but novel to the study section.

```
specific aims (txt/docx/pdf)
   │
   ├─(A) Matchmaker /Projects ──► 500 similar grants ──► API: abstracts, study sections, PIs
   │                                    │
   │                     (B) overlap screen (embeddings + LLM side-by-side) ──► PASS / WARN / STOP
   │                                    │
   │                     (C) study-section ranking (rank-weighted, one vote per core grant)
   │                                    │
   │                     (D) rosters from CSR/eRA (standing + recent meetings)
   │                                    │
   │                     (E) member → RePORTER PI profile (name + institution)
   │                                    │
   │                     (F) member grants (last 5 FY) + publications (last 5 yr)
   │                                    │
   │                     (G) reviewer summaries, flashcards, reviewer atlas
   │                                    │
   │                     (H) fit / novelty per member and per section
   │                                    │
   └─ PO mode results ──►(I) sweet-spot report: PO × section matrix + framing advice
```

## 1. Feasibility (checked live on 2026-12-18)

| Step | Source | Result |
|---|---|---|
| Similar grants | `POST reporter.nih.gov/services/MatchMaker/Projects` (same payload as the PO mode, `limit: 500`) | 500 projects, ranked, with `match_score` (e.g. 644, 622, 617…), `core_project_num`, `is_active`. No study-section field. |
| Study section of each | `api.reporter.nih.gov/v2/projects/search`, `project_nums` + `include_fields: FullStudySection` | Works. With the example aims, the top 100 similar grants gave GHD (58 records), GCAT (37), GVE (28), GNOM-G (13), plus SEPs (`ZAG1-ZIJ-5`, `ZHG1-HGR-*`, `ZMH1-ERB-C(02)`), and 24 records with no study section. Counts are per record, so they must be collapsed to one vote per core grant. |
| Study-section page | `public.csr.nih.gov/StudySections/StandingStudySections` → redirects to `grants.nih.gov/StudySections/...` | The index lists 224 section pages as `/StudySections/<division>/<branch>/<SRG>`, e.g. `/StudySections/DBIB/MGG/GHD`. The SRG code from RePORTER maps straight to a page. |
| Roster | The section page links `public.era.nih.gov/pubroster/roster.era?CID=<id>` (standing members) and `preRosIndex.era?AGENDA=<id>&CID=<id>` (each recent meeting) | Plain HTML. Standing GHD roster: 25 members, each with last name, first name, degrees, title, department, institution, city/state/ZIP and term end. Meeting rosters add temporary members, marked `*`. |
| Member → PI | API `pi_names: [{last_name, first_name}]` | Matched 12 of 12 GHD members tested, each with active grants. One common name (2 profile IDs) is resolved by institution. Then query by `pi_profile_ids`. |
| Member publications | API `POST /v2/publications/search` with `core_project_nums` | Returns `{coreproject, pmid, applid}` links (e.g. 105 PMIDs for one PI's grants). Titles, abstracts and dates come from PubMed E-utilities (`eutils.ncbi.nlm.nih.gov`). |

The hosts the new mode needs: `api.reporter.nih.gov` and `reporter.nih.gov` (already used),
`grants.nih.gov`, `public.csr.nih.gov` (redirect only), `public.era.nih.gov` and
`eutils.ncbi.nlm.nih.gov`. The cloud environment now allows the first five. Arc
compute nodes need to reach all of them (P1.0 checks this). E-utilities allow 3 requests
per second, or 10 with a free NCBI API key (config `ncbi.api_key_env`, never in the yaml).

**Policy note, shown in the report and the README.** The roster pages state that applicants
must not contact study-section members about an application. This tool only reads public
pages to choose a study section and frame the aims. It never collects emails and never
drafts outreach to reviewers. The overlap screen is a self-check, not NIH's official
duplicate check.

## 2. Locked decisions (approved 2026-12-18; R = was the recommendation)

| # | Decision |
|---|---|
| S1 | CLI: `nih-reporter studysection AIMS` (alias `ss`) runs the whole mode. `nih-reporter sweetspot` builds the combined report from a PO run plus a study-section run. (R) |
| S2 | Similar-grant pool: Matchmaker top 500, keeping only grants awarded in the last `recent_fy` = 5 fiscal years, active or not. Study sections rotate, so recent reviews count most. (R) |
| S3 | Section score = Σ over unique core grants of `w(rank) = 1/log2(rank+1)` × a recency factor. Each core grant votes once, with the study section of its **latest competing review** (type 1 or 2; type 5 records repeat the original review's section). (R) |
| S4 | Section kinds: **standing CSR** (`[XXX]` names with a page in the CSR index), **CSR SEP** (`ZRG1-…`) and **IC review panel** (`ZHG1`, `ZMH1`, `ZAG1`…). All are ranked and reported. Rosters are pulled for the top `n_sections` = **3 standing** sections. SEPs are listed, with their latest meeting roster on request (`include_sep: false` by default), because they reassemble per meeting. (R) |
| S5 | Roster = standing members **plus** temporary members from the last `meetings` = 3 meeting rosters, tagged `standing` or `temporary (n meetings)`. Temporary reviewers often review half the applications. (R) |
| S6 | Publications: RePORTER grant-linked PMIDs **plus** a PubMed author + affiliation search, last 5 years, deduplicated, capped at `max_pubs` = 40 most recent. Abstracts come from E-utilities `efetch`. Fallback when PubMed is unreachable: grant-linked PMIDs only, with titles from `esummary` when possible. (R) |
| S7 | Overlap screen: embed the aims and each similar abstract (nomic-embed-text, as in the atlas). The top `overlap.check_top` = 10 by cosine, plus any above `overlap.cosine_flag` = 0.85, go to an LLM side-by-side judgment: `none` / `partial` / `substantial`. Default action is **warn and continue** (`overlap.stop_on: null`). Set `stop_on: substantial` to halt. (R) |
| S8 | Reviewers reuse the existing machinery as a new portfolio kind **`reviewer`** (`rv_` prefix): grant files → digests → synthesis (new prompt) → cards (template variant) → atlas. They get their **own atlas** (`study_section.atlas_path`, default `atlas_reviewers/`), coloured by study section, with the aims shown as a special node. The PO atlas is untouched. (R) |
| S9 | Fit per member = blend of embedding similarity (aims ↔ member vector) and an LLM judgment in one of four classes: **core expertise**, **adjacent: novel but relevant**, **peripheral**, **outside**. The LLM also gives the questions they care about that the aims address, their likely critiques, and what would excite them. The target the user wants is "adjacent: novel but relevant". (R) |
| S10 | Section fit = how many aims are covered by ≥ 2 members at core/adjacent level (an application gets ~3 assigned reviewers), the share of members in the "adjacent" sweet band, and the section's novelty against its members' recent work. (R) |
| S11 | Sweet spot = PO fit × section fit × novelty, shown as a ranked PO × section matrix and a 2-D scatter (fit vs novelty), with LLM framing advice per top pair. PO fit comes from the PO run's Matchmaker rank and portfolio gaps. (R) |
| S12 | Everything stays in the one conda env. Only new Python dependency: `beautifulsoup4` (+ `lxml`), added to `environment.yml` and `pyproject.toml`. (R) |

## 3. Config (new block, `config/config.yaml` and `config/config_matchmaker.yaml`)

```yaml
study_section:
  enabled: false            # nih-reporter studysection sets it for the run
  aims: config/specific_aims.pdf   # defaults to matchmaker.aims when unset
  output_subdir: study_section     # under output_dir
  similar:
    limit: 500
    recent_fy: 5
  overlap:
    check_top: 10
    cosine_flag: 0.85
    stop_on: null           # null | partial | substantial
  sections:
    n_sections: 3
    include_sep: false
    pin: []                 # e.g. [GHD] to force a section in
    exclude: []
  roster:
    meetings: 3
    cache_days: 30
  members:
    fiscal_years: 5
    max_pubs: 40
    overrides: {}           # "LAST, FIRST": profile_id, to fix a wrong match
  atlas_path: atlas_reviewers
  fit:
    embed_weight: 0.4       # rest is the LLM judgment
ncbi:
  email: null               # E-utilities asks for a contact email; user sets it
  api_key_env: NCBI_API_KEY # name of an env var, value never stored in config
  rate: 3                   # req/s (10 with a key)
```

## 4. Output layout (`<output_dir>/study_section/`)

```
similar/similar_grants.json        # 500 ranked, resolved records (abstract, section, PI, FY, type)
overlap/overlap_report.md|json     # PASS/WARN/STOP, per-hit verdict + shared/different points
sections/section_ranking.csv|md    # score, kind, n grants, top similar grants per section
rosters/<SRG>.json                 # members (standing/temporary), source URLs, fetched date
members/rv_<name>/member.json, pubs.json; grants/rv_<name>.json
summaries/rv_<name>.json|md        # reviewer summary (S3)
cards/rv_<name>.json|_front.png|_back.png|.pdf, cards/deck.pdf|pptx   # all members, by section
fit/member_fit.csv, section_fit.md
atlas/network.html, atlas/build/   # reviewer network with the aims node (per run; atlas.path to share)
sweet_spot.md|html                 # written by `nih-reporter sweetspot`
```

## 5. Code layout

| File | Role |
|---|---|
| `nih_reporter/similar.py` | Matchmaker `/Projects` (refactor the shared POST out of `matchmaker.py`), API resolution, latest-competing-review logic |
| `nih_reporter/overlap.py` | embeddings (reuse the atlas embed client), cosine ranking, LLM side-by-side, gate |
| `nih_reporter/sections.py` | section scoring, kind classification, CSR index lookup |
| `nih_reporter/rosters.py` | CSR/eRA fetch + parse (BeautifulSoup), meeting index, cache, polite rate limit |
| `nih_reporter/members.py` | name → profile_id resolution (name, institution, overrides), member grants |
| `nih_reporter/pubmed.py` | RePORTER publication links, E-utilities esearch/efetch, dedupe, cap |
| `nih_reporter/fit.py` | per-member and per-section fit/novelty, aims coverage |
| `nih_reporter/sweetspot.py` | joins PO-mode and study-section outputs, matrix, scatter, framing advice |
| `workflow/rules/study_section.smk` | included from the Snakefile when enabled; checkpoints for sections and rosters (dynamic member list) |
| `workflow/prompts/` | `overlap_check.txt`, `reviewer_digest.txt` (paper digest), `reviewer_synthesis.txt`, `reviewer_flashcard.txt`, `member_fit.txt`, `section_fit.txt`, `sweet_spot.txt` |
| `nih_reporter/templates/` | card template variant for reviewers; `sweet_spot.html` |

The existing `summarize`, `cards`, `atlas`, `viewer`, `illustrate` and `refresh` modules
get a `kind` parameter instead of being forked.

## 6. Phases and steps

### Phase S1: similar grants, overlap screen, section ranking (PR "Study-section mode: ranking + overlap")
- [x] P1.0 Connectivity check: `nih-reporter doctor [-c CONFIG]` tries each host in §1 (and Ollama models with a config). Run on an Arc compute node first.
- [x] P1.1 `similar.py`: Matchmaker top-N + API resolution in batches of 100 core numbers (1 req/s), latest competing review per core grant, `recent_fy` window, optional `activity_codes` filter. Writes `similar_grants.json`.
- [x] P1.2 `overlap.py` + `overlap_check.txt`: cosine ranking (whole aims + paragraph chunks), LLM verdicts, gate (`stop_on`), `overlap_report.md`; embeddings and verdicts cached.
- [x] P1.3 `sections.py`: rank-weighted scoring, kinds, pin/exclude, CSR index lookup (cached), SEP groups, `section_ranking.md` with the top similar grants behind each section.
- [x] P1.4 CLI `nih-reporter studysection AIMS` (alias `ss`; `--no-overlap`, `--activity-code`, `--pin`, `--exclude`, `--n-sections`, `--include-sep`, `--stop-on`); Snakemake rules `ss_similar → ss_overlap → ss_sections` in `workflow/rules/study_section.smk`; `nih-reporter run CONFIG --target study_section`.
- [x] P1.5 Tests (`tests/test_study_section.py`, 14): fake Matchmaker/API/CSR responses, ranking math, type-5 and supplement handling, gate, caches, CLI, doctor; invented names.

### Phase S2: rosters, member resolution, grants and papers (PR "Study-section mode: rosters + members")
- [x] P2.1 `rosters.py`: section page → roster CID → standing roster + last N meeting rosters; parse to JSON; cache with `cache_days`; source URLs and fetched date kept.
- [x] P2.2 `members.py`: resolution by last + first name, then institution similarity, then most recent activity; confidence score; `unresolved.csv` + `overrides`.
- [x] P2.3 Member grants via `pi_profile_ids` (last `fiscal_years`), written as `rv_` grant files in the existing format.
- [x] P2.4 `pubmed.py`: grant-linked PMIDs + author/affiliation search, efetch abstracts, dedupe, cap, rate limit, `ncbi.email`/API key.
- [x] P2.5 Snakemake checkpoint `ss_rosters` (all selected sections, one job) → `ss_member` per reviewer (dynamic) → `ss_members`; CLI `--sections-only` (no rosters/PubMed) and `--meetings N`.
- [x] P2.6 Tests: roster HTML fixtures (anonymized), name collisions, PubMed XML fixture, offline fallback.

### Phase S3: reviewer summaries, cards, reviewer atlas (PR "Study-section mode: reviewer cards + atlas")
- [x] P3.1 `kind="reviewer"` in summarize: grant digests (existing prompt) + paper digests (`reviewer_digest.txt`), synthesis (`reviewer_synthesis.txt`): expertise, methods/model systems, recent directions (from papers), what their funding covers, open questions and gaps in their own work.
- [x] P3.2 Reviewer card variant: front (name, institution, section, standing/temporary, charts of grants by year and papers by topic), back (core questions, methods, recent directions, gaps, "what they will ask"). Reuses FIT_JS text fitting, and SDXL images when enabled.
- [x] P3.3 Reviewer atlas: separate store, nodes coloured by section, aims node, Louvain modules named by the LLM.
- [x] P3.4 Tests with FakeOllama (new canned replies), e2e on the fake server.

### Phase S4: fit, novelty, sweet spot (PR "Study-section mode: fit + sweet spot")
- [x] P4.1 `fit.py` + `member_fit.txt`: per-member class, score, questions addressed, likely critiques, what would excite them.
- [x] P4.2 Section fit (`section_fit.txt`): aims coverage table (aim × member), sweet-band share, novelty, verdict + recommended section with reasons, ready for the PHS Assignment Request Form.
- [x] P4.3 `sweetspot.py` + `nih-reporter sweetspot --po-run results_mm --ss-run results_mm/study_section`: PO × section matrix, scatter in `sweet_spot.html`, top-3 pairs with framing advice (which aim to lead with, which terms to use, what novelty to emphasize, which critiques to pre-empt).
- [x] P4.4 Refresh support (rosters change each cycle; the diff report shows joined/left members).
- [x] P4.5 README section, `docs/CHECKLIST.md` steps, config comments, policy note.

## 7. Server test notes (per phase)

- S1: run `nih-reporter doctor --hosts` on a gpu2v100 compute node. Then
  `nih-reporter studysection config/specific_aims.pdf --sections-only -c config/config_matchmaker.yaml`.
  Check that `section_ranking.md` agrees with what you know about where similar grants went.
- S2: check `rosters/*.json` against the web page for one section, and `unresolved.csv`.
- S3/S4: one full run on GPU; review three reviewer cards and the sweet-spot report.

## 8. Risks

- Matchmaker is an undocumented service. Same risk as the PO mode, same fallback (`advanced_text_search`).
- CSR's site is mid-migration to grants.nih.gov (the redirects seen today). Parsers key on
  roster URLs (`pubroster/roster.era?CID=`), not page layout. A failed parse stops with a clear error.
- Reviewer names are common: resolution reports a confidence score, and low-confidence matches are excluded until overridden.
- An LLM fit judgment is advice, not a prediction of scores. The report says so.

## 9. Open questions

Answered 2026-12-18: all five went with the recommendation (top 3 standing sections, SEPs
listed; temporary members included; RePORTER links + PubMed; warn and continue; separate
reviewer atlas).

New:
- ~~E-utilities not reachable from this cloud environment~~: allowed 2026-12-18. It still
  needs to be reachable from Arc (check with `nih-reporter doctor`).
- SEP rosters: special emphasis panels have meeting rosters but no standing roster and no
  CSR section page, so S2 skips them (with a note). Worth adding only if `include_sep`
  turns out to matter for your aims.

## 10. Progress log

- 2026-12-18: feasibility spike done (§1); plan drafted.
- 2026-12-18: plan approved. Phase S1 built (P1.0–P1.5), 114 tests pass. Live run with a fake
  LLM on config/specific_aims.txt: 500 similar grants, 437 in the FY2023–27 pool, 412 with a
  section; top GHD 10%, GCAT 6%, MNG 4%; Snakemake path 4/4 jobs. Findings: Matchmaker with
  "all projects" times out, so the active-projects search is used (it already returns
  ~80% ended FY2021–25 grants); "NSS" (no study section, R00 phase) counts as no section;
  many bracketed codes not in CSR's index are sections retired in CSR's 2020–22
  reorganisation (MGA, MGB, CDD…), labelled "not current CSR".
- 2026-12-18: S1 merged (PR #11). Phase S2 built (P2.1–P2.6), 134 tests pass. Live run
  (real RePORTER, CSR, eRA and PubMed; `--n-sections 1 --meetings 1`): GHD = 24 standing +
  13 temporary from the 11/02/2026 meeting = 37 people; 37 matched to a RePORTER profile
  (35 high, 2 medium), 130 grants, 968 papers; ~6 s per reviewer without an NCBI key.
  Snakemake path: 42/42 jobs (37 `ss_member` jobs from the checkpoint). Findings:
  a shared generic word ("UNIVERSITY") made different places look alike, so organisation
  matching now ignores generic words when the distinctive ones disagree; quoted
  `"Last, First"[FAU]` misses "First M" forms, so the unquoted form + `"Last FM"[au]` is
  used; compound surnames ("DAVIS ARMSTRONG", filed in RePORTER as Davis, publishing as
  Armstrong ND) and a middle name used as surname (Fonseca publishing as Carvalho CMB) are
  retried as variants; common names (Li Wei: 11,072 hits) are narrowed with `[ad]` words.
  SEP rosters are not implemented (no standing roster or CSR page).
- 2026-12-18: S2 merged (PR #12). Phase S3 built (P3.1–P3.4), 146 tests pass. Live run on
  the S2 output (37 GHD reviewers) with a fake LLM: 37 summaries, 37 cards (74-slide deck),
  reviewer network of 37 nodes / 69 links / 6 modules with the aims as a star node; CLI in
  46 s, Snakemake path 152/152 jobs, rerun is a no-op. Deviations from the plan: (1) no
  per-paper digests: titles + abstracts go straight into one synthesis call per reviewer,
  shortened evenly to `max_paper_chars` (18,000), middle-author papers dropped first when
  they do not fit (saves ~40 LLM calls per reviewer); (2) the network lives in
  `study_section/atlas/` per run, not a shared `atlas_reviewers/`, because the aims node
  is run-specific (`study_section.atlas.path` shares one); (3) the card front shows papers
  by year and grant types as text, not "papers by topic" (no topic model). Reviewer
  vectors include their papers (title + abstract), not only grants, since many reviewers
  have 1–2 grants. Steps run when `study_section.reviewers.enabled` is true, or when it is
  null and `summarize.enabled` is true; `nih-reporter ss --members-only` stops after S2.
- 2026-12-18: S3 merged (PR #13). Phase S4 built (P4.1–P4.5), 156 tests pass. Design points
  settled: (1) the aims are split on "Aim N" / "Specific Aim N" headings, else by the LLM
  (`aims_split.txt`), else kept whole; (2) member fit runs per rvid in Snakemake (`ss_fit`),
  then one `ss_section_fit`; (3) PO fit = mean of the Matchmaker share (count ÷ top
  officer's count) and the aims' percentile in the officer atlas. Formulas: member fit =
  0.4 × percentile(anchor rho) + 0.6 × class score (core 1 / adjacent 0.8 / peripheral 0.35 /
  outside 0); novelty = 0.5 × LLM novelty_to_them + 0.5 × percentile(1 − max cosine to the
  member's items); section score = 0.4 × aims covered (≥ 2 core/adjacent) + 0.35 × top-3 fit
  + 0.25 × adjacent share; pair = PO fit × section × (0.5 + 0.5 × novelty). `ss_sweetspot`
  runs in Snakemake only when Matchmaker and summarize are on; otherwise use
  `nih-reporter sweetspot`. The refresh report lists reviewers who joined or left and a
  changed recommended section (rosters are re-read after `cache_days`). Live runs with a
  fake LLM: CLI on the 37 GHD reviewers → 3 aims by headings, 8 core / 6 adjacent /
  10 peripheral / 13 outside, GHD 0.76 (50 s); full Snakemake (PO mode + study section,
  2 sections) 318/318 jobs, 3 officers × GCAT/GHD, recommended GCAT (0.80), top pair
  Gilchrist × GCAT (0.64). Real-LLM run on Arc still open.
- 2026-12-19: first server run of S1–S4 (Arc, qwen3.8:27b, HPV-HNSCC aims PDF): CONC/CNBT/CIC,
  220 reviewers, 1,329 jobs in 7 h 32 min; rerun a no-op. Two fixes:
  - Settings stamps (`<study_section>/.settings/`). Snakemake did not see that a CLI run had
    used other settings (no metadata), so the 1-section smoke test blocked the 3-section run.
  - Member fit. The classes were 177 outside / 34 peripheral / 8 adjacent / 0 core. The
    prompt now defines all four levels, puts the per-aim levels first, makes the class the
    best per-aim level, and judges as a reviewer would. Per-aim labels are matched
    tolerantly, and the S4 prompts are rule inputs.

  158 tests pass. Round 2 (rerun the fit only, compare) is in
  `docs/AGENT_BRIEF_server_run.md` §9.
- 2026-12-19: report review. Further details from the first run:
  - Most similar grants were reviewed outside the standing sections (NCI-J, SEPs, DSR).
    All three selected sections got "poor fit"; CNBT (0/0/3/71) is the control for round 2.
  - The image style is now placed before the scene prompt, because CLIP cut it at 77 tokens.
  - The monthly refresh now includes the study-section run, which can exceed the 4 h
    sbatch (documented; the user decides).
- 2026-12-19: PR #16 merged. Added `docs/AGENT_BRIEF_full_test.md` (a full run from scratch
  on the HPV-HNSCC aims in `results_fulltest/`, compared with round 1),
  `workflow/scripts/compare_fit.py`, and `refresh.sbatch` `ACTION=run` + a private Ollama port
  via `OLLAMA_URL`.
- 2026-12-28: full test reviewed (1,412 steps, 11:59:49; CIC 0.523). Added
  `<output_dir>/networks.html` with the officer and reviewer networks as tabs
  (`networks_page` rule, `nih-reporter atlas networks`), and reviewer history in the
  reviewer store: roster dates per person, former members shown faded, temporary members
  retired after `study_section.atlas.retire.temporary_days` (365) unseen,
  `build/reviewer_history.tsv`, `nih-reporter atlas history`. 163 tests pass.
- 2026-12-29: `refresh.sbatch` `--time` 4 h → 72 h, so the monthly refresh with study
  sections on doesn't time out (the user's choice over an officer-only refresh).
