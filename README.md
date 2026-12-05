# NIH RePORTER Retriever

A Snakemake pipeline that pulls every **currently funded** grant in a program officer's
portfolio (or a funding opportunity's, or a consortium's) from the
[NIH RePORTER API](https://api.reporter.nih.gov/), writes it all to readable JSON files,
and then has a **local LLM (via Ollama)** summarise each portfolio: the questions being
addressed, the approaches used, patterns, and where new work could fit.

## Intended workflow

1. Give the pipeline your **Specific Aims** (.txt, .docx or .pdf). It sends the text to
   [RePORTER Matchmaker](https://reporter.nih.gov/matchmaker), finds the program officers
   who manage the most similar *currently funded* grants, and keeps the ones above a
   cutoff (most officers manage only one similar grant, so they are dropped).
   You can also skip this and list the officers yourself.
2. For each selected officer it pulls every active grant in their portfolio:
   `results/grants/po_<name>.json` – all details and full abstracts (pure retrieval, no AI).
3. A local LLM writes `results/summaries/po_<name>.md`: overview, research themes, the
   questions and approaches, patterns, and gaps / opportunities, citing grant numbers.
4. Use the summaries to sharpen your aims and decide whom to contact.

The same works for a funding opportunity (RFA/PAR) or a consortium (its RFAs plus a
text search for its name, rolled up into one combined portfolio).

| Phase | What it does | Needs |
|---|---|---|
| 0. Matchmaker (optional) | Aims (.txt/.docx/.pdf) → similar grants → their current officers → ranked → cutoff → `matchmaker/program_officers.tsv` | Internet access to `reporter.nih.gov` |
| 1. Retrieve | Input tables → RePORTER searches → complete grant records → one JSON grant file per search term (+ per group) → checked, listed in `grants/manifest.json` | Internet access to `api.reporter.nih.gov` |
| 2. Summarise | `manifest.json` + each grant file → local LLM → `summaries/*.md` / `*.json` | [Ollama](https://ollama.com) running locally with a model pulled |

## Install

Everything lives in one conda env (`environment.yml`): Snakemake, the Python packages,
Playwright and the system libraries its headless Chromium needs. To rebuild cleanly:

```bash
conda env remove -n nih-reporter               # if it exists
conda env create -f environment.yml
conda activate nih-reporter
nih-reporter setup     # one-time: downloads headless Chromium INTO this env and checks it starts

# Summaries use Ollama (installed and run separately, https://ollama.com):
ollama pull llama3.1:8b                  # or any model; set summarize.ollama.model in config.yaml
ollama pull nomic-embed-text             # embeddings for the officer network (atlas.embed_model)
nih-reporter models                      # installed models + the one the config will use
ollama serve                             # if not already running as a service
```

The browser goes to `$CONDA_PREFIX/share/playwright-browsers`, so removing the env
removes it too. If you skip `nih-reporter setup`, the first card render does the same
download; `nih-reporter run` also checks the renderer before starting when cards are on.

## Quick start

```bash
nih-reporter create-config my_project/        # starter config + input tables + aims template
nih-reporter list-queries my_project/config.yaml   # preview the searches, no API calls

nih-reporter run my_project/config.yaml                    # everything
nih-reporter run my_project/config.yaml --retrieve-only    # no LLM step
nih-reporter run my_project/config.yaml --refresh          # re-query Matchmaker + the API
nih-reporter refresh my_project/config.yaml                # same, + a "what changed" report
```

`nih-reporter run` is a thin wrapper around
`snakemake -s workflow/Snakefile --configfile <config> --cores 1 --resources ollama=1 [retrieve]`;
anything after the config path that it doesn't recognise is passed to snakemake.

## Feeding in program officers

There are four ways in, from quickest to most automated. All of them produce the same
outputs, and program officers are always searched by **first + last name**, active
grants only unless you say otherwise.

### 1. One officer, no config

```bash
nih-reporter search --po "Pazin, Michael J"
```
Writes `results_search/grants/po_pazin_michael.json` (+ manifest, database, reports).
Names can be "Last, First M" (as RePORTER/Matchmaker show them) or "First M Last";
the middle name is ignored. Add `--include-inactive` for all years.

### 2. A few officers typed out, no config

```bash
nih-reporter search --po "Pazin, Michael J" --po "Lisa Chadwick" --po "Gilchrist, Daniel A"
```
One grant file per officer. `--opportunity RFA-HG-20-043` and `--text IGVF` can be mixed in.
Duplicates (the same person written two ways) are searched once.

### 3. A file of officers

Either one-off:
```bash
nih-reporter search --po-file my_officers.tsv
```
or as part of a project (`inputs.program_officers` in `config.yaml`, which can also be
a list of files). The file is TSV or CSV (by extension), `#` lines are comments, and it
needs **either** a `name` column **or** `first_name` + `last_name` columns. Optional
`label` and `group` columns; any other columns are ignored, so you can keep notes.
```
name	group
Pazin, Michael J	functional genomics
Lisa Chadwick	functional genomics
Daniel A Gilchrist
```

### 4. From your Specific Aims via Matchmaker

Matchmaker has no download button, so the pipeline asks it directly. Your aims can be
a **.txt, .docx or .pdf** file. Preview first:

```bash
nih-reporter matchmaker my_aims.docx                   # default: top 10% (upper_percentile 0.90)
nih-reporter matchmaker my_aims.pdf --method top_n --value 10
```

This writes to `results_matchmaker/`:
- `aims_extracted.txt` – the exact text sent to Matchmaker: check that it read your file
  correctly;
- `selection.md` – the count distribution, where the cutoff fell, and a ranked table:
  **check this first**;
- `program_officers.tsv` – the selected officers, ready to use as input (route 3);
- `program_officers_all.tsv` – every officer with both counts and the grants matched;
- `similar_projects.tsv` – Matchmaker's 500 similar projects and their current officers.

To make it part of a project run, set in `config.yaml`:
```yaml
matchmaker:
  enabled: true
  aims_file: my_aims.docx          # .txt, .docx or .pdf
  selection: {method: upper_percentile, value: 0.90, min_projects: 2, max_officers: null}
```
The selected officers are then added to any `program_officers` table and the rest of the
pipeline runs over all of them (a Snakemake checkpoint). Changing the aims file or the
selection settings reruns Matchmaker; officers already pulled are not pulled again.

**How officers are counted.** Matchmaker returns the ~500 projects most similar to your
text. Its own per-officer counts include grants that have **already ended** (its
"active" filter is not applied to that list) and officers who no longer hold those
grants. So by default (`count_source: current`) each similar project is looked up in
the official API and credited to the program officer on its current record; ended
grants are not counted. In a test with a functional-genomics aims paragraph, 239 of
the 500 similar projects were active, managed by 111 officers, 73 of whom had a single
one; Matchmaker credited 32 officers with 2+ projects who held none of them as active
grants. Use `count_source: matchmaker` to reproduce the website's numbers.

**Choosing the cutoff** (`selection.method`). The default, `upper_percentile` with
`value: 0.90` (the top 10%):

1. drop officers with fewer than `min_projects` actively funded similar grants
   (default 2, i.e. drop officers with a single one);
2. take the median and the 90th percentile of the remaining counts;
3. keep officers at or above that percentile, **rounded down** (6.3 → keep ≥ 6).

`value: 0.75` (or `method: upper_quartile`) gives the top 25%, which proved too broad on
the first real run: for HPV/HNSCC aims (109 officers, 43 with 2+) it kept 22 officers,
while 0.90 keeps the 7 with ≥ 4 matched grants.

The median of the remaining counts is then always above 1 (if you set `min_projects: 1`
and it is not, the threshold is raised to 2). `max_officers` is an optional cap, and
officers tied at the cutoff are kept together. With the test above (111 officers):

| Method | Keeps | Result in the test |
|---|---|---|
| `upper_percentile` (default, 0.90) | top 10% of officers with 2+ grants (rounded down) | 38 considered, median 2, P90 6.3 → ≥ 6 grants → 7 officers |
| `upper_quartile` (= 0.75) | top 25% of officers with 2+ grants | Q3 3.75 → ≥ 3 → 18 |
| `knee` | officers above the elbow of the ranked counts | ≥ 3 → 18 |
| `above_median` | more matched grants than the median | ≥ 2 → 38 |
| `min_projects` + `value: N` | at least N | N = 5 → 9 |
| `top_n` + `value: N` | the N highest-ranked (ties kept) | N = 10 → 10 |
| `coverage` + `value: 0.5` | fewest top officers covering that share of matched grants | → 38 |

**Caveats.** Matchmaker is not part of the documented RePORTER API; the pipeline calls
the same service the website uses (2 requests per run, plus ~5 to the official API).
It accepts up to 15,000 characters of text; longer files stop with a message saying how
much to trim. Old `.doc` files and scanned (image-only) PDFs can't be read: save as .docx,
or export a PDF with a text layer. If NIH changes it or it asks for a captcha, the
step stops with a message and you can fall back to route 3. Officer matching is by
first + last name, so two officers sharing both would be merged.

## Other inputs

**`opportunities.tsv`** – RFA / PAR / PA numbers
```
opportunity_number	group
RFA-HG-20-043	IGVF
RFA-HG-20-047	IGVF
```

**`text_searches.tsv`** – consortium names, acronyms, topics (searched in title, terms
and abstract)
```
search_text	label	group
IGVF	IGVF (text match)	IGVF
```

Searches that share a `group` (2 or more) are also merged into a combined portfolio,
`grants/group_<name>.json`, which gets its own summary — use this for "everything
currently funded by consortium X", or give Matchmaker-selected officers a `group` to get
one combined portfolio of all of them.

## Key settings (`config.yaml`)

```yaml
filters:
  active_only: true        # true = currently funded grants only; false = all years
  complete_grants: true    # see below
  fiscal_years: []         # e.g. [2024, 2025, 2026]
  agencies: []             # e.g. [NHGRI]
  activity_codes: []       # e.g. [R01, U01]

summarize:
  enabled: true
  ollama:
    host: http://localhost
    port: 11434
    model: llama3.1:8b
    think: false              # reasoning output off (qwen3 etc.): ~2x faster digests
    num_ctx: 32768            # context for the portfolio synthesis
    num_ctx_digest: 8192      # smaller context for per-grant digests
    num_predict_digest: 1536  # cap on tokens per grant digest
  max_chars_per_call: 60000   # larger portfolios are read in parts, then combined
  parallel_requests: 1        # grant digests sent to Ollama at once (see "Speed")
```

**`active_only`** applies to every search. **`complete_grants`**: after each search,
every grant it found is looked up again by its core project number (with the same
filters), so all of that grant's records are included even when a renewal, supplement
or continuation year was filed under a different opportunity number, or doesn't
mention the consortium's name. Program officer searches already match on the PO, so
this matters most for opportunity and consortium searches. Each record in the grant
files says whether it came from the search or this lookup (`found_by`).

## Outputs

```
results/
├── matchmaker/                   selection.md, program_officers(_all).tsv, similar_projects.tsv
├── grants/
│   ├── {search}.json             one file per search term: every grant, all fields
│   ├── group_{group}.json        combined portfolio per group (e.g. consortium)
│   └── manifest.json             written only if every grant file passes checks
├── summaries/                    Phase 2 (local LLM)
│   ├── {portfolio}.md            readable landscape summary + grant digest table
│   ├── {portfolio}.json          same, structured: per-grant digests + synthesis
│   └── cache/{model}/            per-grant digests, reused on reruns
├── cards/                        study flashcards (program officers by default)
│   ├── {portfolio}.json          card content + facts
│   ├── {portfolio}_front.png     1920x1080 front: facts, charts, "What does this officer fund?"
│   ├── {portfolio}_back.png      1920x1080 back: focus, questions, approaches, themes, quiz
│   ├── {portfolio}.pdf           both sides
│   └── deck.pptx, deck.pdf       all cards, front then back, sorted by last name
├── atlas_added/                  markers for the officer atlas steps (+ build.json)
├── raw/{search}.json             untouched API records + retrieval timestamp
├── database/                     portfolio.tsv (one row per grant), records.tsv,
│                                 query_hits.tsv, portfolio.jsonl, nih_reporter.sqlite
├── reports/                      program_officer_summary.tsv, portfolios/{search}.md
└── logs/
```

### Grant files (`grants/*.json`)

Pretty-printed JSON built straight from the API records:

```jsonc
{
  "search":   { "query_type": "program_officer", "searched_for": "Michael Pazin",
                "criteria": {...}, "retrieved_at": "...",
                "search_records": 65, "grant_lookup_records": 0 },
  "overview": { "n_grants": 56, "total_award_latest_fy": ..., "activity_codes": {...},
                "program_officers": {...}, "funding_opportunities": {...},
                "organizations": {...}, "project_end_years": {...}, "spending_categories": {...} },
  "grants": [
    { "core_project_num": "UM1HG011966", "title": "...", "activity_code": "UM1",
      "principal_investigators": [...], "program_officers": [...], "organization": {...},
      "dates": {...}, "funding": { "latest_fiscal_year": 2025, "award_amount_latest_fy": ...,
                                   "award_amount_by_fiscal_year": {...} },
      "terms": [...], "abstract": "...", "public_health_relevance": "...",
      "records": [ every RePORTER record for this grant: year, award type, amount, found_by ] }
  ]
}
```

`check_grant_files` then confirms each file exists, parses, has every required field,
and holds exactly the records retrieved from the API. Only if all pass is
`manifest.json` written (with checksums); otherwise the run stops and lists the
problems. The summarise rule takes the manifest as input and also refuses a grant
file that changed after it was checked.

### Summaries (`summaries/*.md`)

For each portfolio the local model:

1. **Digests each grant** – research question, aims, approach, methods, model
   systems, area, outputs (cached per grant, so a refresh only re-digests new or
   changed grants);
2. **Synthesises the portfolio** from the digests plus exact counts from the grant
   file, writing: *Portfolio overview · Research themes · Approaches and technologies ·
   Patterns across the portfolio · Gaps and opportunities*.

Every claim must cite grant numbers; any cited number that isn't in the portfolio is
flagged at the top of the report. The prompts are plain text in `workflow/prompts/` —
edit them, or point `summarize.prompts` at your own.

### Speed

The per-grant digests are where the time goes (one model call per grant). On the
server (2× V100S-32GB, `qwen3.8:27b`), measured on a real grant:

| Setting | Seconds per grant digest |
|---|---|
| thinking on (model default) | 29.0 |
| `think: false` (sent at the top level of the request) | **13.5** |
| `options.chat_template_kwargs.enable_thinking: false` | 29.2 (no effect on that Ollama build) |
| context 128k / 32k / 8k (realistic prompt) | 14.5 / 14.3 / 8.5 |

So the defaults are `think: false`, `num_ctx_digest: 8192` (raised automatically for very
long grants, never above `num_ctx`) and `num_predict_digest: 1536` (stops runaway
replies; the slowest digests on the first run took 166–274 s). If a model rejects the
`think` setting, the pipeline logs it once and carries on without it; `think: null`
never sends it.

`parallel_requests` sends several digests to Ollama at once. Raise it to 2–4 **and**
start Ollama with the same `OLLAMA_NUM_PARALLEL` (e.g.
`OLLAMA_NUM_PARALLEL=3 ollama serve`); each slot needs its own context memory, which is
another reason to keep `num_ctx_digest` small.

Each summary records its timing (seconds per digest: median / p90 / max, how many came
from the cache, synthesis time) in the log, the `.json` (`summary.timing`) and a
**Run:** line at the top of the `.md`, so settings can be compared run to run.

Speed settings (`think`, `num_ctx_digest`, `num_predict_digest`, `parallel_requests`,
host/port/timeout) are not part of the digest cache key and do not make Snakemake redo
finished summaries. After changing them, add `--forcerun summarize_portfolio` to redo
the summaries; cached grant digests are reused. Changing the model, temperature, seed or
a prompt does re-digest.

Model choice matters. The summaries use whatever `summarize.ollama.model` names (the
template's default is `llama3.1:8b`); run `nih-reporter models` to see what is installed.
On the first server run the 8B model invented two grant numbers (`U01HG012076/77` for
the real `UM1HG012076/77`), which the citation check flagged. 14B–70B models (e.g.
`qwen2.5:14b`, `gemma3:27b`, `llama3.3:70b`) should be more reliable if your hardware
allows. Raise `num_ctx` and `max_chars_per_call` together for large-context models.

## Flashcards

For every program-officer summary the pipeline makes a two-sided study card at a fixed
16:9 size (1920×1080 px, a standard PowerPoint slide), as PNGs and a PDF, plus
`cards/deck.pptx` and `cards/deck.pdf` with all cards (front, back, front, back …,
sorted by last name) so you can click through and quiz yourself.

- **Front:** name, institute, email (from Matchmaker when available), active grants,
  latest-year dollars, grants ending by next year, charts of grant types and end years,
  top organizations, and the cue *"What does this officer fund?"*.
- **Back:** a one-line focus, 3–5 core questions, 5–8 models and approaches, 3–5 themes,
  2–3 example grants (real titles from the data) and 3–5 quiz questions with answers.

Facts and charts come only from the data. The text on the back is written by the
local model in `summarize.ollama` from the existing summary (prompt:
`workflow/prompts/flashcard.txt`); list lengths are capped, and any grant number the
model cites that isn't in the portfolio is dropped from the examples and flagged on the
card. Text that is too long ends with "…" rather than overflowing.

```bash
nih-reporter cards results/summaries/              # all program-officer summaries
nih-reporter cards results/summaries/po_pazin_michael.json --no-deck
nih-reporter cards results/summaries/ --include program_officer,opportunity
```

In a pipeline run, cards are made after the summaries when `cards.enabled: true`
(default). Settings: `cards.include` (portfolio kinds), `cards.size`, `cards.deck`,
`cards.prompt`. Rendering uses Playwright's headless Chromium inside the conda env
(`nih-reporter setup`); to use another Chrome/Chromium binary, set `PLAYWRIGHT_CHROMIUM`.

**Text always fits.** Each text area (focus, questions, approaches, themes, examples,
quiz, name) is measured in the browser: it starts at its largest font size and steps down
until every wrapped line fits its box, so sentences are never cut off. The card font
(Inter, bundled) is embedded, so text wraps the same on every machine. If text could not
fit even at the smallest size, the run logs which field.

## Refreshing and scheduling

`nih-reporter refresh <config>` re-pulls everything (Matchmaker and NIH RePORTER) and
re-runs only what changed. It finishes with a **"what changed" report** in
`{output_dir}/refresh_report.md`, with every report also kept in `refresh_reports/`. The
report covers:
- new grants and grants no longer listed, per officer;
- changes in grant counts and latest-year dollars;
- officers who joined or left the Matchmaker selection;
- officers who moved between network modules;
- how much model work was redone.

Unchanged work is cached, so a quiet month costs little more than the download:
- grant digests are kept unless the grant text changes;
- portfolio syntheses are kept unless the digests or facts change;
- card text is kept unless its summary changes;
- the atlas adds versions only for changed summaries.

To run it monthly on the cluster, `workflow/slurm/refresh.sbatch` starts Ollama on the GPU
node, runs the refresh with the server profile (`profiles/server`) and stops Ollama. Submit
it from `scrontab` or `cron`; cron and systemd examples for non-SLURM machines are there
too. See **[docs/scheduling.md](docs/scheduling.md)**.

## Officer network (atlas)

The pipeline keeps a growing **atlas** of program officers (`atlas/` in the project, set by
`atlas.path`), shared by every run, and builds a similarity network from it:

```
atlas/
├── atlas.sqlite                  officers, summary versions, grant texts, embeddings, builds
├── network.html                  interactive network: open in any browser, works offline
└── build/
    ├── correlation_spearman.tsv  officer × officer similarity (and correlation_cosine.tsv)
    ├── edges.tsv                 the links drawn (Spearman ρ and cosine for each)
    ├── modules.tsv               module of each officer
    └── build.json                settings, counts, modularity
```

**How it works.**
1. Each grant digest in an officer's summary (title, question, aims, approach, methods,
   models, area) is embedded with a local Ollama embedding model (`nomic-embed-text` by
   default); so is the summary itself.
2. An officer's vector is the mean of their grant vectors blended with the summary vector
   (`synthesis_weight`, default 0.25).
3. Vectors are mean-centred across officers (otherwise the component every embedding shares
   makes everyone look alike), then compared with **Spearman** rank correlation (cosine is
   computed alongside and shown too).
4. Each officer links to its `top_k` (3) most similar officers (plus any pair above
   `min_rho`), and **Louvain** community detection groups officers into modules. Module
   numbers are kept stable between builds as officers are added.
5. Each module is **named by the local model** from its members' card focus and themes, e.g.
   "Glioblastoma immunotherapy", with a one-line description. Names are cached by
   membership, so a module is renamed only when its members or their summaries change.
   A single-officer module takes that officer's top theme. Turn this off with
   `name_modules: false`.

**The viewer** (`atlas/network.html`): drag and zoom the network; colour = module, size =
number of grants, line width = similarity. Click an officer to see **their flashcard**
(front/back, click to enlarge), email, grant count, and their most similar officers (click
to jump). Also: search, a module filter and legend, a similarity slider that hides weaker
links, a heatmap of the full matrix grouped by module, and a module list.

**Growing it.** The atlas is incremental: a new summary of an officer adds a version and
embeds only grants that weren't embedded before; unchanged officers cost nothing.
Officers from different runs (different aims pages, searches, refreshes) all go into
the same atlas, so modules become more meaningful as it grows. They need roughly 20
officers; with 7 they are mostly trivial.

```bash
nih-reporter atlas add results_mm/summaries/     # add/update officers, then rebuild
nih-reporter atlas build                         # rebuild network + network.html
nih-reporter atlas list                          # who is in it, with modules
nih-reporter atlas remove pazin_michael          # take an officer out (then build)
nih-reporter atlas view                          # open network.html
```

In a pipeline run with `atlas.enabled: true` (default), each officer is added after their
card is made, and the network is rebuilt at the end. Settings: `atlas.path`,
`embed_model`, `synthesis_weight`, `similarity`, `top_k`, `min_rho`, `resolution`
(higher = more, smaller modules), `seed`, `center`. Changing `embed_model` re-embeds from
the texts stored in the atlas; no re-summarising needed.

## Notes on the data

* RePORTER returns one record per *application* (each fiscal year, supplement and
  subproject). Grant files and `portfolio.tsv` collapse these to one entry per grant:
  the newest main award (not a supplement, not a subproject) supplies the title,
  abstract and latest fiscal year; supplements still appear in
  `award_amount_by_fiscal_year` and `records`.
* `active_only: true` uses RePORTER's *include active projects* flag.
* The API allows at most 15,000 records per search; larger searches stop with a
  message asking you to narrow them.
* Requests are throttled to ~1 per second as NIH asks.

## Layout

```
config/                 example config.yaml + input tables
workflow/Snakefile      [matchmaker checkpoint] → query_spec → fetch_query → grant_file / group_grant_file
                        → check_grant_files → summarize_portfolio
                        → card_content → card_render → card_deck
                        → atlas_add (per officer) → atlas_build
                        (+ flatten_query, build_database, reports)
workflow/prompts/       LLM prompt templates
nih_reporter/
  api.py                RePORTER client (paging, retries, throttle)
  queries.py            input tables + filters → searches
  pipeline.py           fetch (search + grant lookup), flatten
  landscape.py          grant files + checks + manifest
  llm.py                Ollama client
  summarize.py          per-grant digests + portfolio synthesis
  database.py, reports.py   TSV / SQLite database, PO summary, Markdown reports
  documents.py          read aims text from .txt / .docx / .pdf
  matchmaker.py         Matchmaker query, current-officer counts, cutoff selection
  cards.py              flashcard content, SVG charts, HTML template, PNG/PDF rendering, deck
  browser.py            headless Chromium inside the conda env (install on demand, checks)
  atlas.py              officer atlas: SQLite store, embeddings, similarity, modules, build
  viewer.py             self-contained network.html (templates/network.html, assets/js/vis-network)
  cli.py                nih-reporter command
tests/                  offline tests (fake RePORTER / Matchmaker responses + fake Ollama server)
```
