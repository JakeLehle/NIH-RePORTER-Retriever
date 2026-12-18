# Agent brief: first server run of study-section mode (S1–S4)

Read this before touching anything. It is written for an agent working on the UTSA Arc
cluster in the user's (Jake's) clone of `JakeLehle/NIH-RePORTER-Retriever`. Your job is to
run the new study-section mode with the real model for the first time, check its outputs,
and write down every problem you find. Fixes are made later in the cloud session that
wrote the code, so a precise report is worth more than a workaround.

Background, if you need it: `README.md` § "Study sections" (what each step does),
`docs/STATUS_study_section.md` (implementation facts), `docs/PLAN_study_section.md` (design
decisions), `docs/CHECKLIST.md` (server steps per phase).

---

## 1. What is new and has never run on the server

Phases S1–S4 were built and tested in a cloud sandbox with a **fake LLM**, real NIH data,
and 156 passing unit tests. Nothing below has run with `qwen3.8:27b` on Arc yet. The PO
mode (Matchmaker → officer summaries → cards → officer atlas → refresh) already ran on the
server and is not the focus.

| Phase | What it does | Main outputs (`results_mm/study_section/`) |
|---|---|---|
| S1 | Aims → Matchmaker's 500 similar projects → overlap screen (LLM) → ranked study sections | `overlap/overlap_report.md`, `sections/section_ranking.md` |
| S2 | Rosters of the top 3 CSR standing sections → each reviewer matched to a RePORTER PI profile → their grants (5 FY) + papers (5 y, PubMed) | `rosters/rosters.md`, `members/members.md`, `members/unresolved.csv`, `grants/rv_*.json` |
| S3 | Reviewer summaries (LLM) → reviewer flashcards + deck → reviewer network with the aims as a star | `summaries/rv_*.md`, `cards/deck.pdf`, `atlas/network.html` |
| S4 | Aims split into Aim 1/2/3 → fit per reviewer (core / adjacent / peripheral / outside) → section fit + recommended section → PO × section "sweet spot" | `fit/section_fit.md`, `fit/member_fit.csv`, `sweet_spot.html` |

S4 formulas, so you can check the numbers:
- member fit = 0.4 × percentile(Spearman of aims vs reviewer in the network) + 0.6 × class
  score (core 1, adjacent 0.8, peripheral 0.35, outside 0);
- novelty = 0.5 × LLM `novelty_to_them` (high 1 / medium 0.5 / low 0) + 0.5 × percentile(1 −
  cosine of the aims to the reviewer's closest grant or paper);
- section score = 0.4 × share of aims covered (≥ 2 members core/adjacent to that aim) +
  0.35 × mean of the top-3 member fits + 0.25 × share of members who are adjacent;
- PO fit = mean of (officer's Matchmaker count ÷ top officer's count) and the aims'
  percentile in the officer atlas;
- pair score = PO fit × section score × (0.5 + 0.5 × section novelty).

"Adjacent" is the class the user wants: expert enough to judge the aims, but the question,
system or method is new to them.

---

## 2. Rules (from the user and the repo)

- **Do not change code, prompts or weights to make a run pass** without writing it down
  in your report (file, line, before/after, why). Prefer reporting over patching. Never
  `git push` and never commit to `main`; leave local edits uncommitted or on a local branch.
- **All software lives in the conda env** built from `environment.yml`. If something is
  missing, add it to `environment.yml` and rebuild the env (remove + create); do not
  `pip install` into the env by hand.
- **Secrets**: never write an API key into a config or a log you share. The NCBI key is
  read only from the environment variable `NCBI_API_KEY`. `ncbi.email` stays `null`.
- **NIH policy**: study-section members must not be contacted about an application. The
  outputs only read their published science. Do not draft outreach, and flag any output
  that names a reviewer in the "assignment request" text or suggests contacting anyone.
- **AGENTS.md**: if you schedule wakeups or check-ins for a long job, keep them at most
  10 minutes apart (2–5 min during sensitive phases).
- `results_mm/`, `atlas/` and `logs/` are untracked run outputs. Don't delete
  `results_mm/summaries/`, `results_mm/cards/` or `atlas/` (the earlier PO-mode results; the
  sweet spot needs them).

---

## 3. Preflight (do all of these, in order)

Paths are the Arc defaults from `workflow/slurm/refresh.sbatch`; adjust if they differ.

```bash
cd /work/sdz852/WORKING/NIH-RePORTER-Retriever
git checkout main && git pull                     # PRs #11–#14 merged
git log --oneline -3
```

1. **Env.** S2 added `beautifulsoup4` and `lxml`; S3/S4 added nothing.
   ```bash
   conda activate nih-reporter      # in batch jobs: export PATH=/work/sdz852/.conda/envs/nih-reporter/bin:$PATH
   python -c "import bs4, lxml, networkx, playwright; print('ok')"
   ```
   If the import fails, rebuild:
   `conda env remove -n nih-reporter && CONDA_OVERRIDE_CUDA=12.9 conda env create -f environment.yml`
   (the override is needed on a login node without a GPU), then `nih-reporter setup`.
   The package is installed editable (`-e .`), so `git pull` updates the code without a rebuild.
2. **Tests**: `python -m pytest -q` → expect **156 passed** (a few may skip). Any failure:
   stop and report it.
3. **A GPU node**: partition `gpu2v100`, account `sdz852`, `--gres=gpu:1 --ntasks=1`
   (the partition rejects `--mem`). Check the partition's time limit (`sinfo -p gpu2v100
   -o "%l"`): a full run can take most of a day (see §5), and the stock `refresh.sbatch`
   asks for only 4 h.
4. **Ollama on that node**: the GPU binary is in `/work/sdz852/.conda/envs/agentic-arc/bin`
   (the conda-forge `ollama` is CPU-only).
   ```bash
   export OLLAMA_MODELS=/work/sdz852/ollama/models
   /work/sdz852/.conda/envs/agentic-arc/bin/ollama serve > logs/ollama-$SLURM_JOB_ID.log 2>&1 &
   curl -sf localhost:11434/api/tags >/dev/null && echo up
   nih-reporter models --config config/config_matchmaker.yaml
   ```
   Required models: `qwen3.8:27b` (summaries, overlap, fit) and `nomic-embed-text` (all
   embeddings). `ollama pull nomic-embed-text` if missing.
5. **Network from the compute node**:
   `nih-reporter doctor -c config/config_matchmaker.yaml`. These must answer:
   `api.reporter.nih.gov`, `reporter.nih.gov`, `grants.nih.gov` (CSR pages),
   `public.era.nih.gov` (rosters) and `eutils.ncbi.nlm.nih.gov` (PubMed). If one fails
   only on compute nodes, report it; S2 cannot run without them.
6. **Optional**: `export NCBI_API_KEY=...` (from the user, never pasted into a file) raises
   PubMed from 3 to 10 requests/s.
7. **Config check** (`config/config_matchmaker.yaml`): `output_dir: results_mm`,
   `matchmaker.aims_file: config/specific_aims.pdf`, `study_section.enabled: true`,
   `summarize.ollama.model: qwen3.8:27b`, `think: false` (keep it; thinking doubles the
   time), `atlas.path: atlas`. The `study_section.fit` and `sweet_spot` blocks must be
   present (they came with the pull).

---

## 4. Run plan: a small run first, then the full one

Run everything from the repo root.

### Stage A: smoke test with the CLI (1 section, 1 meeting; about 1–2 h)

```bash
nih-reporter ss config/specific_aims.pdf -c config/config_matchmaker.yaml \
    --n-sections 1 --meetings 1 2>&1 | tee logs/ss_smoke.log
nih-reporter sweetspot -c config/config_matchmaker.yaml 2>&1 | tee logs/sweetspot_smoke.log
```

`ss` needs `-c config/config_matchmaker.yaml`; its default is `config/config.yaml`. It
writes to `results_mm/study_section/`, and its caches (rosters, reviewers, grant digests,
syntheses, fit) carry over to Stage B. It prints a summary of each step as it goes. Read
the outputs after each step, using the checklist in §6. Gate: if S1 or S2 output is clearly
wrong (0 sections, 0 members, most reviewers unresolved), stop and report before spending
GPU hours on S3/S4.

Fast partial runs if needed: `--sections-only` (S1, ~5 min plus the overlap LLM calls),
`--members-only` (S1+S2, no LLM after the overlap), `--no-overlap` (skip the LLM screen),
`--no-fit` (stop after S3).

### Stage B: full Snakemake run (3 sections, 3 meetings)

```bash
nih-reporter run config/config_matchmaker.yaml --target study_section -n --profile profiles/server   # dry run: count jobs
nih-reporter run config/config_matchmaker.yaml --target study_section --profile profiles/server 2>&1 | tee logs/ss_full.log
```

- Always pass `--profile profiles/server`. It sets `rerun-triggers: [mtime, params, input]`,
  so a `git pull` does not redo the PO summaries, and `keep-going: true`, so one failed
  reviewer does not stop the rest.
- Rule order: `ss_similar → ss_overlap → ss_sections → ss_rosters` (checkpoint) `→ ss_member`
  (one job per reviewer) `→ ss_summary → ss_card_* → ss_atlas_add → ss_atlas_build → ss_aims
  → ss_fit` (one per reviewer) `→ ss_section_fit → ss_sweetspot`.
- `ss_sweetspot` runs here because Matchmaker and summarize are both on in this config. It
  needs `results_mm/matchmaker/program_officers.tsv` and `results_mm/summaries/po_*.json`
  (from the earlier PO runs). If those are missing, Snakemake will make them first, which
  means a long run of officer summaries.
- Per-rule logs: `results_mm/logs/study_section/…` (`similar.log`, `overlap.log`,
  `rosters.log`, `members/rv_*.log`, `summaries/rv_*.log`, `cards/rv_*.log`,
  `atlas/build.log`, `fit/aims.log`, `fit/rv_*.log`, `fit/sections.log`, `sweet_spot.log`).
  Snakemake's own log is in `.snakemake/log/`.
- If killed: `nih-reporter run config/config_matchmaker.yaml --unlock`, then start again.
  Everything is cached, so a restart picks up where it stopped.

### Stage C: rerun is a no-op

Run the Stage B command again. Expect "Nothing to be done" (or only cheap jobs), and no new
LLM calls in the logs. Report anything that reruns.

### Stage D (optional): refresh report

`nih-reporter refresh config/config_matchmaker.yaml --cores 1 --profile profiles/server`.
`results_mm/refresh_report.md` should have a "Study-section rosters" section. On a
second refresh within 30 days it should show no roster changes.

---

## 5. Time and load estimates

These are estimates, not measurements. Earlier server runs: about 13.5 s per grant digest
with `think: false`, and about 1 min per synthesis.

- S1: Matchmaker + 500 API records, a few minutes. Overlap screen: about 10–15 LLM calls.
- S2: about 6 s per reviewer without an NCBI key. GHD alone had 24 standing + 13 temporary
  members from one meeting = 37; with 3 sections and 3 meetings expect about 100–150 people.
- S3 per reviewer: 1–11 grant digests (shared with officer runs and cached) + 1 synthesis
  (up to 18,000 characters of abstracts) + 1 card + embeddings. Roughly 2–4 min each.
- S4: 1 aims split (0 LLM calls if the aims page has "Aim 1/2/3" headings), 1 fit call per
  reviewer, 1 verdict per section, 3 advice calls for the sweet spot.
- Full run total: likely 5–10 h on one V100. The Stage A smoke test (about 40 reviewers):
  1–2 h. Record the real numbers; they matter for the next round.

---

## 6. What to check in the outputs (and what counts as a bug)

Compare against what is known: in the sandbox (real NIH data, fake LLM) the top sections
for `config/specific_aims.pdf` were **GHD, GCAT, MNG**, and GHD had 37 members with one
meeting. The aims are about MPRA of noncoding variants (Aim 1), single-cell CRISPR screens
linking variants to genes (Aim 2), and predictive models plus a community resource (Aim 3).

### S1
- `similar/aims_extracted.txt`: is the aims text complete and readable (no page numbers
  mid-sentence, Aim headings intact)? The aims split in S4 depends on these headings.
- `sections/section_ranking.md`: GHD/GCAT near the top? Retired codes are labelled "not
  current CSR"; "NSS" is ignored.
- `overlap/overlap_report.md`: does each verdict (none/partial/substantial) cite real
  shared content? Red flags: invalid JSON from the model, the same text for every grant,
  or "substantial" for clearly different work.

### S2
- `rosters/rosters.md`: open one section's roster on the CSR site and compare names and
  counts. 0 members for a CSR standing section = bug (page layout).
- `members/members.md` + `unresolved.csv`: share of high/medium confidence matches (the
  sandbox got 35 high, 2 medium of 37). Spot-check 3 people: right institution? A wrong
  match is fixed with `study_section.members.overrides: {"LAST, FIRST": <profile_id or null>}`.
  Note any override you add in the report.
- PubMed errors (429, timeouts) in `members/rv_*.log`.

### S3
- Read 3 `summaries/rv_*.md` against what you can see of those reviewers' papers: are the
  expertise, methods and "likely to ask" specific and correct? Any "cited IDs not in this
  member's material" warnings (invented PMIDs or grant numbers)?
- Context overflow or truncation errors in `summaries/rv_*.log`. If so, lower
  `study_section.reviewers.max_paper_chars` and note it.
- `cards/deck.pdf`: does the text fit the cards? Are there empty backs?
- `atlas/network.html`: the star (your aims) linked to the reviewers you'd expect;
  modules named sensibly.

### S4 (the main new part)
- `fit/aims.json`: `"method"` should be `"headings"` with 3 aims. `"llm"` is fine if the
  PDF lost the headings; `"whole"` (one aim) is a problem: report it, with the content of
  `aims_extracted.txt`.
- `fit/section_fit.md`:
  - Class counts. In the sandbox's GHD run they were 8 core / 6 adjacent / 10 peripheral /
    13 outside. If nearly everyone is one class, the prompt or the parsing is off.
  - "unknown" = reviewer with no grants and no papers, so no LLM call. More than a few means
    the S2 matching missed people.
  - Pick 5 reviewers you can judge (or whose summaries you read) and check that their class
    and per-aim levels make sense.
  - Coverage table: an uncovered aim is a real finding for the user, not a bug, unless
    reviewers who obviously cover it are marked "none".
  - The verdict and the "PHS Assignment Request Form" paragraph: specific to these aims?
    It must **not** name any reviewer and must not suggest contacting anyone.
  - Overlap status line: present (PASS/WARN) after a run with the overlap screen.
- `fit/member_fit.csv`: open it; `fit_score` and `novelty_score` lie in 0–1, there is one
  column per aim, and `closest_item` is a real grant or PMID of that reviewer.
- `sweet_spot.html` (open it in a browser) and `sweet_spot.md`:
  - The officers are the Matchmaker-selected ones (7 in the earlier runs).
  - `sweet_spot.json` → `officers[].embed_percentile` is filled. If it is empty for
    everyone, the officers are not in the officer atlas: `nih-reporter atlas list`, then
    `nih-reporter atlas add results_mm/summaries/` and rerun `nih-reporter sweetspot`.
  - Scatter: dots spread out; some in the shaded "relevant and new to them" corner (fit
    ≥ 0.6, novelty ≥ 0.5).
  - Advice for the top 3 pairs: the lead aim, terms to use and the portfolio gap should be
    specific to the aims and to that officer's portfolio, not generic.
- LLM reply problems anywhere in S4 (in the `fit/rv_*.log` files): invalid JSON, a class
  outside core/adjacent/peripheral/outside, levels outside core/adjacent/peripheral/none,
  `<think>` text leaking into replies. Count how often they happen.

---

## 7. Useful knobs and re-runs

| Need | How |
|---|---|
| Redo only the fit after editing a prompt | the fit cache is keyed on the prompt text; `--forcerun ss_fit ss_section_fit` on the Stage B command |
| Redo only the sweet spot | `nih-reporter sweetspot -c config/config_matchmaker.yaml` (`--no-llm` = matrix only) |
| Fix a reviewer match | `study_section.members.overrides`, then rerun (only those reviewers are redone) |
| Force a section in or out | `study_section.sections.pin: [GHD]` / `exclude: [...]` (CLI `--pin`, `--exclude`) |
| Fewer reviewers | `sections.n_sections`, `roster.meetings` (CLI `--n-sections`, `--meetings`) |
| Skip S4 | `study_section.fit.enabled: false` (CLI `--no-fit`) |
| Synthesis too long for the context | `study_section.reviewers.max_paper_chars` (18000) |
| Weights | `study_section.fit.embed_weight` (0.4); the section weights are constants in `nih_reporter/fit.py` (`SECTION_WEIGHTS`, `CLASS_SCORE`). Do not tune them in this run; report what looks off |

Code map for reading tracebacks: `nih_reporter/studysection.py` (orchestration for the CLI
and Snakemake), `similar.py`, `overlap.py`, `sections.py` (S1); `rosters.py`, `members.py`,
`pubmed.py` (S2); `reviewers.py`, `cards.py`, `atlas.py`, `viewer.py` (S3); `fit.py`,
`sweetspot.py` (S4); `refresh.py`; rules in `workflow/rules/study_section.smk`; prompts in
`workflow/prompts/` (`overlap_check`, `reviewer_synthesis`, `reviewer_flashcard`,
`reviewer_module_name`, `aims_split`, `member_fit`, `section_fit`, `sweet_spot`).

---

## 8. What to hand back

Write `logs/server_run_report.md` (untracked) with:

1. **Environment**: git commit (`git rev-parse --short HEAD`), node, GPU, Ollama version,
   models, whether the env was rebuilt, pytest result, `doctor` output.
2. **Commands run**, in order, with wall time for each and the Snakemake job count.
3. **Numbers**:
   - S1: similar grants found, in the pool, with a section; top 5 sections with shares.
   - S2: members per section; confidence counts; unresolved.
   - S3: summaries written; cited-ID warnings.
   - S4: aims method and count; class counts; section scores + verdicts + recommended
     section; officers with PO fit; top 3 pairs.
   - Time per LLM call type (digest, synthesis, card, fit), from the logs.
4. **Errors**: for each one, the command or rule, the full traceback or log excerpt, the
   file it points to, and whether a rerun fixed it.
5. **Quality notes**: the spot checks from §6 (good / wrong / generic, with examples),
   especially the member-fit classes and the sweet-spot advice.
6. **Changes you made** (config overrides, env changes, any code edit as a diff).
7. **Suggestions**, kept apart from the facts above.
