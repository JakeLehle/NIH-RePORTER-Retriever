# NIH RePORTER Retriever

A Snakemake pipeline that finds the NIH program officers who fund work like yours, and
then helps you learn their portfolios and pick the study section that will review your
application. It does seven things:
- pulls every **currently funded** grant in each officer's portfolio (or a funding
  opportunity's, or a consortium's) from the [NIH RePORTER API](https://api.reporter.nih.gov/)
  into readable JSON files;
- has a **local LLM (via Ollama)** summarise each portfolio: the questions being addressed,
  the approaches used, patterns, and where new work could fit;
- turns each summary into a two-sided **study flashcard**, optionally with an
  **AI illustration**, collected into a click-through PowerPoint deck;
- links officers in a **similarity network** with named modules, in an interactive
  `network.html` where clicking an officer opens their card;
- finds the **study sections** that reviewed the funded grants most similar to your aims,
  and screens your aims for **overlap** with those grants;
- keeps everything current with **scheduled refreshes**;
- writes a "what changed" report after each refresh.

Everything runs on your own machine or cluster: data from NIH RePORTER, text from your own
Ollama models, and images from a local image model.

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
4. Each summary becomes a **flashcard** (front: facts, charts and an optional AI
   illustration; back: focus, core questions, approaches, themes and a quiz), and all cards go
   into `cards/deck.pptx` for click-through review.
5. Every officer is added to the **officer atlas**, which links officers with similar
   portfolios and groups them into named modules: open `atlas/network.html` and click
   around. `results/networks.html` holds the same network on one tab and, with
   study-section mode on, the reviewer network on a second tab.
6. A monthly **refresh** keeps it all current and tells you what changed.
7. **Study-section mode** takes the same aims, checks them for overlap with similar funded
   grants, ranks the study sections that reviewed those grants
   (`study_section/sections/section_ranking.md`), then pulls the rosters of the top sections
   and each reviewer's grants and recent papers (`study_section/members/members.md`),
   summarises each reviewer, makes reviewer flashcards (`study_section/cards/deck.pptx`)
   and a reviewer network with your aims as a node (`study_section/atlas/network.html`),
   judges how well the aims fit each reviewer and each section
   (`study_section/fit/section_fit.md`), and crosses that with the PO results in a
   sweet-spot report (`study_section/sweet_spot.html`). See [Study sections](#study-sections).

Use the summaries and cards to sharpen your aims and decide whom to contact.

The same works for a funding opportunity (RFA/PAR) or a consortium (its RFAs plus a
text search for its name, rolled up into one combined portfolio).

| Phase | What it does | Needs |
|---|---|---|
| 0. Matchmaker (optional) | Aims (.txt/.docx/.pdf) → similar grants → their current officers → ranked → cutoff → `matchmaker/program_officers.tsv` | Internet access to `reporter.nih.gov` |
| 1. Retrieve | Input tables → RePORTER searches → complete grant records → one JSON grant file per search term (+ per group) → checked, listed in `grants/manifest.json` | Internet access to `api.reporter.nih.gov` |
| 2. Summarise | `manifest.json` + each grant file → local LLM → `summaries/*.md` / `*.json` | [Ollama](https://ollama.com) running locally with a model pulled |
| 3. Flashcards | summary → card text (LLM) + facts (data) → 1920×1080 PNG/PDF → `cards/deck.pptx` | Headless Chromium (installed into the conda env by `nih-reporter setup`) |
| 3b. Illustrations (optional) | card → image prompt (LLM) → SDXL image on the card front | A CUDA GPU; image packages in the conda env |
| 4. Officer atlas | summaries → embeddings → Spearman network → named modules → `atlas/network.html` | An Ollama embedding model (`nomic-embed-text`) |
| Refresh | re-pull everything, re-run only what changed → `refresh_report.md` | Scheduling: SLURM (`workflow/slurm/refresh.sbatch`) or cron/systemd |
| Study sections (optional) | aims → similar funded grants → overlap screen (LLM) → ranked study sections → rosters → reviewers' grants + papers → reviewer summaries, cards and network → reviewer and section fit → PO × section sweet spot → `study_section/` | `reporter.nih.gov`, `api.reporter.nih.gov`, `grants.nih.gov`, `public.era.nih.gov`, `eutils.ncbi.nlm.nih.gov`; Ollama + `nomic-embed-text` for the overlap screen and the reviewer steps |

## Install

Everything lives in one conda env (`environment.yml`). It holds:
- Snakemake and the Python packages;
- Playwright, plus the system libraries its headless Chromium needs;
- PyTorch (a CUDA 12 build, which V100s need) and `diffusers` for the optional card
  illustrations.

To rebuild cleanly:

```bash
conda env remove -n nih-reporter               # if it exists
conda env create -f environment.yml            # on a node WITHOUT a GPU (e.g. a login node):
                                               #   CONDA_OVERRIDE_CUDA=12.9 conda env create -f environment.yml
conda activate nih-reporter
nih-reporter setup     # one-time: downloads headless Chromium INTO this env and checks it starts
nih-reporter setup --images --config config/config_matchmaker.yaml
                       # optional, on a GPU node: checks PyTorch + CUDA + V100 support, downloads
                       # the image model (~7 GB, once) and draws a test image

# Summaries use Ollama (installed and run separately, https://ollama.com):
ollama pull llama3.1:8b                  # or any model; set summarize.ollama.model in config.yaml
ollama pull nomic-embed-text             # embeddings for the officer network (atlas.embed_model)
nih-reporter models                      # installed models + the one the config will use
ollama serve                             # if not already running as a service
```

The browser goes to `$CONDA_PREFIX/share/playwright-browsers`, so removing the env
removes it too. If you skip `nih-reporter setup`, the first card render does the same
download; `nih-reporter run` also checks the renderer before starting when cards are on.
The image model goes to the Hugging Face cache (`cards.image.cache_dir`, else `$HF_HOME`,
else `~/.cache/huggingface`); on a cluster, point it at shared storage (e.g.
`/work/<you>/hf_cache`). Ollama is installed separately: the conda-forge `ollama` package
is CPU-only, so keep your GPU build where it is (e.g. another env), and the SLURM script
puts it on `PATH`.

## Quick start

```bash
nih-reporter create-config my_project/        # starter config + input tables + aims template
nih-reporter list-queries my_project/config.yaml   # preview the searches, no API calls

nih-reporter run my_project/config.yaml                    # everything
nih-reporter run my_project/config.yaml --retrieve-only    # no LLM step
nih-reporter run my_project/config.yaml --refresh          # re-query Matchmaker + the API
nih-reporter refresh my_project/config.yaml                # same, + a "what changed" report
```

Then open `results/cards/deck.pptx` and `atlas/network.html`.

`nih-reporter run` is a thin wrapper around
`snakemake -s workflow/Snakefile --configfile <config> --cores 1 --resources ollama=1 atlas=1 gpu=1 [retrieve]`;
anything after the config path that it doesn't recognise is passed to snakemake (e.g.
`--profile profiles/server`, `--forcerun card_images`, `--unlock`). All commands are listed
under [Command reference](#command-reference).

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

cards:
  enabled: true               # flashcards (see "Flashcards")
  include: [program_officer]
  image:
    backend: none             # none | diffusers  (see "Card illustrations")

atlas:
  enabled: true               # officer network (see "Officer network")
  path: atlas
  embed_model: nomic-embed-text
```

`config/config.yaml` is the documented template, with images off. `config/config_matchmaker.yaml`
is a full run from a Specific Aims PDF via Matchmaker, with images on and settings for the
Arc cluster.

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
│   ├── cache/synthesis/          portfolio syntheses, reused when nothing changed
├── cards/                        study flashcards (program officers by default)
│   ├── {portfolio}.json          card content + facts
│   ├── {portfolio}_front.png     1920x1080 front: facts, charts, illustration, "What does this officer fund?"
│   ├── {portfolio}_back.png      1920x1080 back: focus, questions, approaches, themes, quiz
│   ├── {portfolio}.pdf           both sides
│   ├── deck.pptx, deck.pdf       all cards, front then back, sorted by last name
│   ├── images/                   AI illustrations ({hash}.png), prompts/, manifest.json
│   └── cache/                    card text, reused when the summary didn't change
├── atlas_added/                  markers for the officer atlas steps (+ build.json)
├── raw/{search}.json             untouched API records + retrieval timestamp
├── database/                     portfolio.tsv (one row per grant), records.tsv,
│                                 query_hits.tsv, portfolio.jsonl, nih_reporter.sqlite
├── reports/                      program_officer_summary.tsv, portfolios/{search}.md
├── refresh_report.md             "what changed" in the latest refresh (+ refresh_reports/ history)
└── logs/
atlas/                            the officer atlas, shared by all runs (see "Officer network")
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
card.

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

### Card illustrations (optional)

With `cards.image.backend: diffusers`, each card front gets an AI illustration in its
right half. The facts and charts move to the left, and a small "AI illustration" label
marks it. Images are **decorative**: they never change any facts, and a card whose image
fails is made without one.

How it works:
1. The local LLM writes an image prompt from the card's focus, themes and models &
   approaches (prompt: `workflow/prompts/image_prompt.txt`). It asks for one clear
   scientific subject, with no text, labels or people. The prompt is cached like the card text.
2. Ollama is asked to unload its models, freeing the GPU.
3. **SDXL 1.0** (`stabilityai/stable-diffusion-xl-base-1.0`, fp16, 1024×1024, 30 steps,
   with the fp16-safe VAE `madebyollin/sdxl-vae-fp16-fix`) draws all cards in one job.
   That's about 10–20 s per image on a V100, after loading the model once.
4. Images are cached by model, prompt, style, steps, size and a per-officer seed. An
   unchanged card is never redrawn, and a refresh draws only new or changed cards.

The images show on the PNG/PDF cards, in the deck, and in `network.html`, embedded as
small JPEGs so the files stay self-contained.

```yaml
cards:
  image:
    backend: diffusers        # none | diffusers
    model: stabilityai/stable-diffusion-xl-base-1.0
    vae: madebyollin/sdxl-vae-fp16-fix
    steps: 30
    size: 1024
    guidance: 6.5
    style: "clean editorial scientific illustration, soft lighting, muted palette, high detail"
    cache_dir: /work/<you>/hf_cache   # Hugging Face model cache (shared storage on a cluster)
```

```bash
nih-reporter setup --images --config config/config_matchmaker.yaml   # check + download, once
nih-reporter illustrate results_mm/cards/ --config config/config_matchmaker.yaml
        # (re)draw the images and re-render the cards + deck, e.g. after changing style or model
```

**Changing the look.** Edit `style`, `steps` or `guidance`, then run `nih-reporter illustrate`.
To try another model, set `model` to any diffusers text-to-image model on Hugging Face
(clear `vae` if it isn't an SDXL model). FLUX is built for bf16, which V100s handle poorly,
and it needs memory offloading to fit; SDXL is the default for that reason.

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
node, runs the refresh with the server profile (`profiles/server`) and stops Ollama. The
simplest schedule needs no cron at all:

```bash
sbatch --export=ALL,RESUBMIT_EVERY=30days workflow/slurm/refresh.sbatch
```

Each run submits the next one (`sbatch --begin=now+30days`) before it starts working, so a
failed refresh doesn't break the chain. Stop it with
`scancel --name=nih-refresh --state=PENDING`. The script's paths (conda env, the
Ollama binary, model stores) are overridable variables, and their defaults are for Arc.
`scrontab`, cron on a login node, and cron or systemd timers for machines without SLURM are
all in **[docs/scheduling.md](docs/scheduling.md)**.

**With `study_section.enabled: true` the refresh also redoes the study-section run.** It
re-queries the similar grants and re-reads rosters and reviewers once their cache
(30 days) has expired, and every reviewer with new papers gets a new synthesis and card.
For about 220 reviewers that can take several hours (a full run from scratch took 12 h),
so the script asks for `#SBATCH --time=72:00:00`. The job is charged for the time it uses,
not the limit; the limit only has to fit the partition (`sinfo -p <partition> -o "%l"`).
To keep the refresh short instead, give it a config with `study_section.enabled: false`
and refresh the study sections separately when you need them.
Don't start another run on the same output folder while a refresh is running.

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

**Both networks on one page.** Each run also writes `<output_dir>/networks.html`, with a
tab for the program officers and one for the study-section reviewers (when study-section
mode is on). Each tab is the full viewer described here, so the file is about as large as
the two `network.html` files together. It is rebuilt whenever either network is, and
`nih-reporter atlas networks --config CONFIG [--open]` rebuilds it by hand (`--officers`
and `--reviewers` take other atlas folders). The officer atlas is shared across
projects, so if another project's run has rebuilt it since, rerun that command to update
this page.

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

## Study sections

The PO mode asks "which program officer would want this?". Study-section mode asks "which
study section will review it?", and first checks that the aims don't duplicate funded work.

```bash
nih-reporter studysection config/specific_aims.pdf -c config/config_matchmaker.yaml
nih-reporter ss aims.docx --activity-code R01 --no-overlap      # alias; R01s only; no LLM
nih-reporter ss aims.docx --sections-only                        # stop after the ranking (no rosters)
nih-reporter ss aims.docx --members-only                         # stop after reviewers' grants + papers (no LLM)
nih-reporter ss aims.docx --no-fit                               # reviewer cards + network, no fit step
nih-reporter sweetspot -c config/config_matchmaker.yaml          # PO run x study-section run
nih-reporter run config/config_matchmaker.yaml --target study_section   # inside a pipeline run
```

What it does:

1. **Similar funded grants.** Matchmaker's 500 most similar projects are looked up in the
   RePORTER API (abstract, PIs, institute, study section). The pool is the grants funded in
   the last `similar.recent_fy` (5) NIH fiscal years, optionally only some activity codes
   (`--activity-code R01` when you are writing an R01).
2. **Overlap screen** (`overlap/overlap_report.md`). The aims (whole and per paragraph) and
   every similar abstract are embedded with `nomic-embed-text`. The 10 most similar grants,
   plus any with cosine ≥ 0.85, are read side by side with your aims by the local LLM:
   none / partial / substantial overlap, what is shared, what differs, how to stand apart.
   Status PASS / WARN; with `overlap.stop_on: substantial` (or `--stop-on`) the run stops
   there. This is a self-check, not NIH's official overlap review.
3. **Study-section ranking** (`sections/section_ranking.md` and `.csv`). Each grant votes once,
   for the section of its latest *competing* review (new or renewal; continuation years
   repeat that review), weighted by similarity rank (1/log2(rank+1)). Reviews older than the
   window count half. Sections are labelled from CSR's list of standing study sections
   (read from grants.nih.gov, cached 30 days):
   - **CSR standing**: a current CSR section, with a link to its page and roster.
   - **not current CSR**: retired in CSR's 2020–22 reorganisation, or an institute committee.
   - **CSR SEP / institute SEP**: special emphasis panels, also grouped by review group.

   The top `sections.n_sections` (3) standing sections are selected for the next steps.
   Use `pin` / `exclude` (or `--pin GHD`, `--exclude MNG`) to change the choice, and
   `include_sep: true` to allow SEPs.
4. **Rosters** (`rosters/rosters.md`). For each selected CSR standing section, its CSR page
   gives the scope (summary, topics, shared interests), the standing roster (chartered
   members and the year their term ends) and the rosters of recent meetings. Members are
   the standing roster plus the temporary members (`*`) of the last `roster.meetings` (3)
   meetings (`--meetings N`), with how many of those meetings each attended. NIH staff are
   left out. Sections that are not current CSR standing sections (retired codes,
   institute committees, SEPs) have no public standing roster and are skipped with a note.
5. **Reviewers** (`members/members.md`, `members.tsv`, `unresolved.csv`). Each person is
   matched to a RePORTER PI profile by name, then by how well the profile's organisations
   match the roster institution (confidence high / medium / low; a namesake at another
   place is not taken). Their grants as PI in the last `members.fiscal_years` (5) fiscal
   years become a standard grant file (`grants/rv_<name>.json`, the same format as an
   officer's portfolio). Their papers from the last `members.pub_years` (5) years come from
   two places: papers RePORTER links to their grants, and a PubMed author search kept only
   where that author's affiliation matches the roster institution or a grant organisation
   (`members/<rv_key>/pubs.json`, up to `members.max_pubs` (40), newest first, with
   abstracts). People with no NIH grants as PI (industry, overseas) keep their papers.
   Two-part surnames and middle names used as surnames are tried when the roster name
   finds little ("DAVIS ARMSTRONG" → Armstrong; "FONSECA, CLAUDIA CARVALHO" → Carvalho).

   Ambiguous or wrong matches are fixed in the config:
   ```yaml
   study_section:
     members:
       overrides: {"SMITH, JANE": 12345678, "DOE, JOHN": null}   # profile id, or null to leave out
   ```
   Candidates (profile id, latest organisation, score) are listed in `unresolved.csv`.
6. **Reviewer summaries** (`summaries/rv_<name>.md` and `.json`; local LLM). Each grant
   is digested with the same prompt as an officer's grants (cached, so a grant shared with
   an officer run is digested once). The digests and the reviewer's papers (title +
   abstract, newest first, shortened evenly to fit `reviewers.max_paper_chars`, 18,000
   characters; middle-author papers are dropped first if they still don't fit) go into one
   synthesis: expertise, methods and model systems, recent directions, what their funding
   covers, the questions they care about, gaps in their own work, and what they are likely
   to ask. Grant IDs and PMIDs it cites are checked against the reviewer's material; any
   others are flagged. People with no grants and no papers get a short note, no LLM call.
7. **Reviewer flashcards** (`cards/rv_<name>_front.png`, `_back.png`, `.pdf`, and
   `cards/deck.pptx` / `deck.pdf`, ordered by section then last name). Teal cards. Front,
   from the data: institution and role on the section (standing until year / temporary),
   NIH grants, papers in the last years, how many as first or senior author, papers by year,
   grant types, and their recent first/senior-author papers. Back, from the LLM: the
   questions their work asks, methods & models, expertise, recent directions, gaps in their
   work, and what they are likely to ask. Illustrations are added when `cards.image` is on.
8. **Reviewer network** (`atlas/network.html`, tables in `atlas/build/`). The officer
   atlas, applied to reviewers: each reviewer is embedded from their grant digests, their
   papers (title + abstract) and their summary; Spearman similarity links each reviewer to
   their closest colleagues, and the LLM names the modules. Your aims are embedded with
   the same model and drawn as a star linked to the `atlas.anchor_top_k` (5) most similar
   reviewers; click the star for the full ranking (`build/anchor_similarity.tsv`). Nodes
   can be coloured by module or by study section. The store is kept per application
   (`<output_dir>/study_section/atlas/`, so use one `output_dir` per aims page) and never
   mixed with officers; set `study_section.atlas.path` to collect reviewers from several
   runs in one network.

   **The network grows across runs.** Reruns and refreshes add new reviewers and keep the
   ones already there. Each build notes who is on the latest roster and when each person
   was seen: standing members on the day the roster was read, temporary members on the
   date of their latest meeting. People no longer on a roster stay as **former members**
   (faded nodes, which a "Former" box in the header hides) until they are retired:
   temporary members after `study_section.atlas.retire.temporary_days` (365) without a
   meeting, former standing members after `standing_days` (null = never). Retired people
   leave the network but stay in the store, and come back if they reappear on a roster.
   `atlas/build/reviewer_history.tsv` (and `nih-reporter atlas history --config CONFIG`)
   lists everyone: when they were added, their first and last roster dates, roles and
   status (on latest roster / former / retired). The card panel shows the same dates.
   Members added before this was in place count as temporary, last seen when last added.

   The reviewer steps need Ollama. They run when `study_section.reviewers.enabled` is true,
   or when it is left `null` and `summarize.enabled` is true; `--members-only` skips them.
   `reviewers.cards: false` / `reviewers.atlas: false` turn off the cards or the network.
9. **Fit** (`fit/section_fit.md`, `fit/member_fit.csv`). The aims page is split into its
   aims (from "Aim 1 / Specific Aim 2…" headings, else by the LLM). For each reviewer the
   LLM reads their summary next to your aims and gives a class:
   - **core** (squarely their own work),
   - **adjacent** (they have the expertise to judge it, but the question, system or method
     is new to them: the reviewer you want),
   - **peripheral** or **outside**,

   plus a level per aim, the questions of theirs the aims speak to, likely critiques and
   what would excite them. Member fit = 0.4 × embedding percentile (Spearman of the aims to
   the reviewer in the network) + 0.6 × class score (core 1, adjacent 0.8, peripheral 0.35,
   outside 0); `fit.embed_weight` sets the 0.4. Novelty = the LLM's "new to them" blended
   with how far the closest of their own grants or papers is from the aims. Per section:
   - aims covered (an aim is covered when at least two members are core or adjacent to it;
     an application gets about three assigned reviewers),
   - mean fit of the three best-fitting members,
   - share of members in the adjacent band,
   - section score = 0.4 × aims covered + 0.35 × top-3 fit + 0.25 × adjacent share.

   The LLM adds a verdict, risks, the expertise the review needs and a draft paragraph for
   the PHS Assignment Request Form (no reviewer names). The highest score is the
   recommended section. This is a reading of published expertise, not a prediction of
   scores or assignments.
10. **Sweet spot** (`sweet_spot.html`, `.md`, `.json`; needs a PO-mode run with summaries).
    PO fit = mean of the officer's Matchmaker share (matched grants ÷ the top officer's) and
    the embedding percentile of the aims against their portfolio in the officer atlas.
    Pair score = PO fit × section score × (0.5 + 0.5 × section novelty), shown as a
    PO × section matrix next to a fit-vs-novelty scatter of the reviewers (the shaded
    corner is "relevant and new to them"). The top `sweet_spot.top_pairs` (3) pairs get
    framing advice from the LLM:
    - which aim to lead with,
    - terms that connect to both the portfolio and the section,
    - novelty to emphasise,
    - critiques to pre-empt,
    - the gap in the officer's portfolio the aims fill.

    It runs inside a pipeline run that has both Matchmaker POs and `study_section`
    enabled, or afterwards with `nih-reporter sweetspot -c CONFIG [--po-run DIR]
    [--ss-run DIR] [--no-llm]`.

   A refresh (`nih-reporter refresh`) also reports who joined or left each section's
   roster, role changes (temporary → standing), and changes in the recommended section.
   Rosters are re-read once their cache (`roster.cache_days`, 30) has expired.

**Rosters are public, and they are used here only to understand the reviewers' science.**
NIH policy forbids applicants from contacting study-section members about an application,
so no contact details are kept and nothing here drafts outreach.

PubMed: NCBI allows 3 requests a second, or 10 with a free API key
(https://www.ncbi.nlm.nih.gov/account/settings/). Put the key in an environment variable
(`export NCBI_API_KEY=...`, never in the config) and name the variable in
`ncbi.api_key_env`. `ncbi.email` is optional and is sent to NCBI only if you set it.

Outputs (`<output_dir>/study_section/`): `similar/similar_grants.json` (all 500, with
`in_pool` flags), `overlap/overlap.json` + `overlap_report.md`,
`sections/sections.json`, `section_ranking.md`, `section_ranking.csv`,
`rosters/<SECTION>.json` + `members.json` + `rosters.md`,
`members/<rv_key>/member.json` + `pubs.json`, `members/members.md` + `members.tsv` +
`unresolved.csv`, `grants/rv_<name>.json`, `summaries/rv_<name>.json` + `.md`,
`cards/rv_<name>*` + `deck.pptx` / `deck.pdf`, `atlas/network.html` +
`atlas/build/*.tsv` (incl. `reviewer_history.tsv`), `fit/aims.json` + `fit/members/rv_<name>.json` + `member_fit.csv` /
`.json` + `section_fit.md` / `.json`, and `sweet_spot.html` / `.md` / `.json`. Pages, rosters and reviewers are cached
for 30 days (`roster.cache_days`, `members.cache_days`); a reviewer is redone sooner when
their override or the year settings change.

Settings are in the `study_section:` block of the config (plan and design notes:
`docs/PLAN_study_section.md`, `docs/STATUS_study_section.md`; for a first run on a cluster,
`docs/AGENT_BRIEF_server_run.md` lists the steps, the checks and what to report; for a full
end-to-end test from scratch in a separate folder, `docs/AGENT_BRIEF_full_test.md`).

Run `nih-reporter doctor` on the node that will run the pipeline: it checks that every web
service the modes use is reachable (compute nodes are often more locked down than login
nodes).

## Command reference

| Command | What it does |
|---|---|
| `nih-reporter create-config DIR` | Starter project: config.yaml, input tables, aims template |
| `nih-reporter list-queries CONFIG` | Show the searches a config resolves to (no API calls) |
| `nih-reporter run CONFIG [--cores N] [--retrieve-only] [--refresh] [--target RULE] [-n]` | Run the pipeline, or only a target such as `study_section` (extra args go to snakemake) |
| `nih-reporter refresh CONFIG` | Re-pull everything, re-run what changed, write `refresh_report.md` |
| `nih-reporter search --po NAME / --po-file F / --opportunity ID / --text T` | One-off retrieval without a config |
| `nih-reporter matchmaker AIMS(.txt/.docx/.pdf) [--method ...]` | Find officers for your aims; preview the cutoff (`selection.md`) |
| `nih-reporter studysection AIMS [--activity-code R01] [--no-overlap] [--pin CODE] [--meetings N] [--sections-only \| --members-only] [--no-fit]` (alias `ss`) | Overlap screen, ranked study sections, rosters, reviewers' grants + papers, reviewer summaries, cards and network, reviewer and section fit |
| `nih-reporter sweetspot -c CONFIG [--po-run DIR] [--ss-run DIR] [--top-pairs N] [--no-llm]` | Program officer × study section matrix, fit-vs-novelty scatter, framing advice |
| `nih-reporter doctor [--config CONFIG]` | Check that this node reaches every web service (and Ollama models) |
| `nih-reporter summarize GRANT_FILE --model M` | Summarise one grant file |
| `nih-reporter cards SUMMARIES [--images/--no-images] [--no-deck]` | Flashcards + deck from summaries |
| `nih-reporter illustrate CARDS_DIR [--force]` | (Re)draw card illustrations, re-render cards + deck |
| `nih-reporter atlas add SUMMARIES` / `build` / `list` / `remove KEY` / `view` | The officer atlas and `network.html` |
| `nih-reporter atlas networks --config CONFIG [--open]` | `<output_dir>/networks.html`: officer and reviewer networks as tabs |
| `nih-reporter atlas history --config CONFIG [--tsv FILE]` | Reviewer network: when each reviewer was added and last on a roster, former / retired |
| `nih-reporter models [--config]` | Ollama models installed, and the one the config uses |
| `nih-reporter setup [--images]` | One-time checks: Chromium for cards; with `--images`, PyTorch/CUDA + image model |

## Troubleshooting

- **"Snakemake keeps a lock" after a run was killed.** If no other run on that folder is
  going, run `nih-reporter run CONFIG --unlock`, then start again.
- **Cards fail to render.** Run `nih-reporter setup`. It reinstalls Chromium inside the env
  and prints the exact error, e.g. a missing system library (the env ships fallbacks).
- **`setup --images` says the PyTorch build has no kernels for the GPU.** The env needs a
  CUDA 12 PyTorch build (V100 = sm_70; CUDA 13 builds dropped it). Rebuild the env from
  `environment.yml`, with `CONDA_OVERRIDE_CUDA=12.9` if you build it on a node without a GPU.
- **The image model download fails on a compute node.** Some clusters block the internet
  there. Run `nih-reporter setup --images` once where huggingface.co is reachable, with the
  same `cache_dir` on shared storage.
- **Turned images on, but existing cards didn't change.** Run
  `nih-reporter illustrate results/cards/`, or
  `nih-reporter run CONFIG --forcerun card_images card_render`.
- **Out of GPU memory in the image step.** Ollama should be unloaded automatically; check
  that nothing else is using the GPU, or lower `cards.image.size` to 768.
- **A step can't reach a website on a compute node.** Run `nih-reporter doctor` there; it
  lists each host the pipeline needs and whether it answers.
- **Study sections: a roster has 0 members.** The section is probably not a current CSR
  standing section (see `rosters/rosters.md`), or the CSR/eRA page layout changed. Open the
  section's CSR page and compare; `--pin CODE` / `--exclude CODE` change the selection.
- **Study sections: a reviewer is matched to the wrong person, or not at all.** Check
  `members/members.md` and `unresolved.csv`, set `study_section.members.overrides`
  (profile id, or `null` to leave the person out) and re-run; only those reviewers are redone.
- **Study sections: PubMed answers 429 (too many requests).** Set an NCBI key in an
  environment variable (`export NCBI_API_KEY=...`); without one the limit is 3 requests/s.
- **Fit: the aims were treated as one aim.** `fit/aims.json` shows `"method": "whole"`: the
  extracted text (`similar/aims_extracted.txt`) has no "Aim 1 / Aim 2" headings and the LLM
  split failed (the reason is in `<output_dir>/logs/study_section/fit/aims.log` for a
  pipeline run). Put "Aim 1:", "Aim 2:" at the start of each aim and run again.
- **Fit: many reviewers are "unknown".** They have no grants and no papers in the window
  (`members/members.md`); fix their match with an override, or widen `members.pub_years`.
- **Fit: to re-judge after editing a prompt.** The S4 prompts are inputs of their rules and
  the fit cache is keyed on the prompt text, so after editing `member_fit.txt`,
  `section_fit.txt` or `sweet_spot.txt` a normal `nih-reporter run CONFIG` redoes only those
  calls.
- **Study sections: changed `n_sections`, `meetings`, `pin`… but the pipeline didn't redo the
  sections.** Each stage records the settings it ran with in
  `<output_dir>/study_section/.settings/`, and the CLI (`nih-reporter ss`) writes the same
  files, so changed settings rerun the stage whichever way the earlier run was made.
  Outputs made before these files existed are adopted as they are: if one of those is
  stale, delete `study_section/sections/sections.json` (or the stage's output) and run again.
- **Sweet spot: "No officer summaries".** It needs the PO-mode results (`summaries/po_*.json`)
  in `output_dir`, or `nih-reporter sweetspot --po-run DIR`. "section_fit.json not found"
  means the study-section run stopped before the fit step (`--no-fit`, `--members-only`,
  or the reviewer steps are off).
- **Sweet spot: PO fit uses only the Matchmaker share** (`embed_percentile` empty in
  `sweet_spot.json`). Those officers are not in the officer atlas: run
  `nih-reporter atlas add <output_dir>/summaries/` (needs `nomic-embed-text`), then re-run
  `nih-reporter sweetspot`.
- **A summary cites grant numbers that aren't in the portfolio.** It's flagged at the top
  of the report. Larger models do this less (see "Speed").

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
                        → card_content → [card_images] → card_render → card_deck
                        → atlas_add (per officer) → atlas_build
                        → networks_page (officer + reviewer networks as tabs)
                        (+ flatten_query, build_database, reports)
workflow/rules/study_section.smk   ss_similar → ss_overlap → ss_sections → [ss_rosters checkpoint]
                        → ss_member (per reviewer) → ss_members (if study_section.enabled)
                        → ss_summary → ss_card_content → [ss_card_images] → ss_card_render
                        → ss_card_deck; ss_atlas_add → ss_atlas_build (reviewer steps)
                        → ss_aims → ss_fit (per reviewer) → ss_section_fit → [ss_sweetspot]
workflow/prompts/       LLM prompt templates (summaries, flashcard, image prompt, module names, overlap check,
                        reviewer_synthesis / reviewer_flashcard / reviewer_module_name,
                        aims_split / member_fit / section_fit / sweet_spot)
workflow/slurm/         refresh.sbatch: scheduled refresh on a SLURM GPU node
profiles/server/        Snakemake profile for unattended runs
docs/                   scheduling.md, CHECKLIST.md, PLAN_cards_atlas.md, PLAN_study_section.md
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
  illustrate.py         card illustrations: LLM image prompts, SDXL via diffusers, cache, manifest
  browser.py            headless Chromium inside the conda env (install on demand, checks)
  atlas.py              officer (or reviewer) atlas: SQLite store, embeddings, similarity, modules,
                        aims anchor node, build
  viewer.py             self-contained network.html (templates/network.html, assets/js/vis-network),
                        and networks.html with both networks as tabs (templates/networks.html)
  refresh.py            refresh snapshots, "what changed" diff and report (incl. roster changes)
  similar.py            study-section mode: similar funded grants + their latest competing review
  overlap.py            overlap screen: embeddings + LLM side-by-side, PASS/WARN/STOP
  sections.py           study-section parsing, CSR index, ranking, reports
  rosters.py            CSR section pages + eRA standing/meeting rosters → merged members
  members.py            reviewer → RePORTER profile (name + organisation), grants, members report
  pubmed.py             reviewers' recent papers: RePORTER grant links + PubMed (E-utilities)
  reviewers.py          reviewer summaries: grant digests + papers → one synthesis, Markdown
  fit.py                aims split, reviewer fit (LLM class + embeddings), section fit + recommendation
  sweetspot.py          PO fit × section fit × novelty: matrix, scatter, framing advice (HTML/Markdown)
  studysection.py       study-section settings and the steps used by the CLI and Snakemake
  doctor.py             host and Ollama checks (nih-reporter doctor)
  cli.py                nih-reporter command
tests/                  offline tests (fake RePORTER / Matchmaker responses + fake Ollama server)
```
