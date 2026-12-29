# NIH RePORTER Retriever — checklist

Last updated 2026-11-30 (speed settings + top-10% cutoff), after the server runs
(1× V100-32GB, `llama3.1:8b` via Ollama, config `config/config.yaml`, Matchmaker off).

## Done and verified on the server

- [x] Environment: conda env builds, package installs editable, `pytest` 31/31.
- [x] Ollama: `llama3.1:8b` pulled and reachable; one 900 s read timeout recovered by retry.
- [x] Retrieval (Phase 1): 4 searches (1 program officer, 2 RFAs, 1 text search) plus the
      IGVF group roll-up → 5 grant files, 117 grant entries, `manifest.json` status `ok`,
      no check errors or warnings.
- [x] Full grant records: the RFA searches picked up later supplements and continuations via the
      core-number lookup (raw record counts above the grant counts).
- [x] Database + reports: SQLite, TSVs, `portfolio.jsonl`, `program_officer_summary.tsv`.
- [x] Summaries (Phase 2): 5/5 written, each with all 5 sections + an appendix row per grant.
- [x] Citation check: 4/5 summaries clean; it correctly flagged 2 invented grant numbers in
      `group_igvf` (see findings).
- [x] Whole workflow: 26/26 Snakemake jobs, exit 0, ≈2 h 36 min wall time.
- [x] Throughput baseline: ≈1 LLM call per minute (57-grant portfolio ≈ 58 min:
      57 digests + 2 partial + 1 final synthesis).

## Built but not yet run on the server

- [ ] **Matchmaker route**: `nih-reporter matchmaker <aims.txt>` preview, then
      `matchmaker.enabled: true` full run with real Specific Aims. Needs outbound
      access to `reporter.nih.gov`. Check `results/matchmaker/selection.md`.
- [ ] `nih-reporter search --po-file <file>` with your own list of program officers.
- [ ] `nih-reporter run --refresh` (re-pull) and a rerun with nothing changed (expect
      "Nothing to be done", and cached digests reused).
- [ ] A larger model (e.g. `qwen2.5:14b`, `gemma3:27b`, `llama3.3:70b` on 32 GB with
      quantisation) on one portfolio, to compare against the 8B summaries.

## Findings from the first run

1. **Invented grant numbers (8B model).** `group_igvf.md` cites `U01HG012076` and
   `U01HG012077`. Neither exists in RePORTER; the real grants are `UM1HG012076` /
   `UM1HG012077` (RFA-HG-20-045). The model changed the activity code. The check caught it
   and the report shows a warning at the top. The appendix table is built from the grant file,
   not by the model, so it lists only the real `UM1` numbers.
2. **The quality of the summaries has not been reviewed yet.** Structure and citations were
   validated; whether the themes, approaches and gaps are *right and useful* has not.
3. **Speed.** At ~1 call/min, 18 officers × ~50 grants ≈ 15 h on the first run
   (digests are cached afterwards). Fine overnight, slow for iterating.
4. Correction to the run report: Matchmaker is not dead code. It is switched off in
   `config/config.yaml` (`enabled: false`) and was not exercised in this run.
5. **Why the 8B model was used:** `llama3.1:8b` is the default in `config/config.yaml`;
   the summary step uses whatever `summarize.ollama.model` names, not the agent's choice.
   Set your qwen model there (`nih-reporter models` lists what is installed).

## To do

### Now: trust and quality
- [ ] **Read and grade 2 summaries by hand** (Pazin + one RFA): are themes/gaps accurate,
      specific, and useful? Note what is generic or wrong. This decides the prompt and
      model work below.
- [ ] **Harden citations**:
  - [ ] put the list of valid grant numbers in the synthesis prompt ("cite only these");
  - [ ] auto-repair near-misses that match exactly one portfolio grant on IC + serial
        (`U01HG012076` → `UM1HG012076`) and record each repair in the JSON;
  - [ ] optional `summarize.fail_on_bad_citations: true` to fail the job instead of warning.
- [ ] **Compare models** on the same portfolio (8B vs your qwen models / 14B–70B):
      quality vs time. Pick a default.
- [ ] Tune prompts from the grading (e.g. require evidence lines per gap; ask for
      mechanism and model-system breakdowns; ban generic statements).

### Next: the goal, which is positioning your aims

Matchmaker input + cutoff (done in code 2026-11-30, test on the server):
- [x] Aims input as **.txt, .docx or .pdf** (`documents.py`): Word tables included,
      line-break hyphenation rejoined, page numbers dropped; the exact text sent is
      saved to `matchmaker/aims_extracted.txt`; clear errors for `.doc`, scanned PDFs and
      text over 15,000 characters.
- [x] New default cutoff **`upper_quartile`** (option B): drop officers with fewer than
      2 actively funded similar grants, take Q3 of the rest, **round down**, keep officers
      ≥ that (median of the rest is always > 1; raised to 2 otherwise). Live test:
      38 considered, median 2, Q3 3.75 → ≥ 3 → 18 of 111 officers.
- [x] `nih-reporter models`: installed Ollama models and the one the config uses; the
      model name is logged at the start of each summary.
- [ ] **On the server:** `nih-reporter matchmaker <your_aims>.docx|.pdf`, check
      `aims_extracted.txt` and `selection.md`, then `matchmaker.enabled: true` and
      `nih-reporter run config/config.yaml --retrieve-only`.
- [ ] Set `summarize.ollama.model` to a qwen model and rerun the summaries for the
      selected officers (compare with the 8B output).

Then:
- [ ] **Aims-aware analysis**: a rule that takes your aims text and each officer's
      summary and digests, and writes: closest funded grants (overlap risk), how your work
      differs, which gaps it fills, and fit per aim.
- [ ] **Cross-officer comparison report**: one page ranking the selected officers by
      fit to your aims, with each officer's main themes, mechanisms (R01/U01/R21…), dollars,
      grants ending soon, and contact email (from Matchmaker).
- [ ] Combined portfolio of all Matchmaker-selected officers (set `matchmaker.group`, or
      make it the default) with one landscape summary.

### Speed (done in code 2026-11-30, test on the server)

Second server run (qwen3.8:27b, 7 officers, 467 grants): 2 of 7 portfolios finished;
digests took a median 22–26 s (slowest 166–274 s), about 4–5 h for the rest. The
server's A/B test found reasoning output ("thinking") was the main cost.
- [x] `think: false` sent at the top level of each request (29 s → 13.5 s per digest
      in the server test); falls back automatically if a model rejects it.
- [x] Separate context sizes: `num_ctx_digest: 8192` for grants (auto-raised for long
      grants), `num_ctx: 32768` for the portfolio synthesis (the server config's
      `128768` was oversized and probably meant 131072).
- [x] `num_predict_digest: 1536` cap on each grant digest.
- [x] `parallel_requests` (default 1) for concurrent digests.
- [x] Digest cache keyed only on model, temperature, seed, prompt and grant text; speed
      settings don't invalidate it or rerun finished summaries. One-time cost: this
      change invalidates digests cached before it (92 on the server).
- [x] Timing per portfolio (median / p90 / max per digest, cache hits, synthesis time)
      in the log, the summary JSON and the report header.
- [x] Officer cutoff `upper_percentile` at 0.90 (top 10%) is the default; on the
      server's counts it selects exactly the 7 chosen by hand (≥ 4 matched grants).
- [ ] **On the server:** update the run config (`think: false`, `num_ctx: 32768`,
      `num_ctx_digest: 8192`), rerun with `parallel_requests: 1`, then 2–3 with
      `OLLAMA_NUM_PARALLEL`; compare the **Run:** lines.
- [ ] Spot-check that digests with thinking off are as good as with it on.

### Flashcards + officer network (plan: docs/PLAN_cards_atlas.md)
- [x] Phase 1 in code (2026-12-04): two-sided 1920x1080 cards (PNG + PDF) per officer,
      deck.pptx + deck.pdf, `nih-reporter cards`, Snakemake card steps.
- [ ] **On the server:** rebuild the conda env from environment.yml, `nih-reporter setup`, then
      `nih-reporter cards results_mm/summaries/`; review the deck: does the text fit, are
      the facts right, are the questions/quiz useful?
- [x] Phase 1 validated on the server (2026-12-04): 7 officers, 48 jobs, cards + deck, no invented IDs.
- [x] Phase 2 in code (2026-12-05): officer atlas (embeddings, Spearman network, Louvain
      modules), `atlas/network.html` with click-to-card, `nih-reporter atlas ...`, Snakemake steps.
- [ ] **On the server:** `ollama pull nomic-embed-text`; add an `atlas:` block to
      config_matchmaker.yaml (or run `nih-reporter atlas add results_mm/summaries/`);
      open `atlas/network.html`; grow it with officers from other aims pages.
- [x] Phase 2 validated on the server (2026-12-05): real nomic embeddings, 7 officers,
      3 modules (NCI immunotherapy cluster coheres, NIDCR separate), idempotent.
- [x] Phase 3 in code (2026-12-05): caches (synthesis, card text, content-based atlas
      versions), `nih-reporter refresh` + "what changed" report, model-named modules,
      server profile, SLURM refresh script, docs/scheduling.md.
- [x] **On the server:** `nih-reporter refresh config/config_matchmaker.yaml` twice (the first
      fills the new caches; the second should show ~0 model work); then try
      `sbatch workflow/slurm/refresh.sbatch` and set up scrontab/cron.
- [x] Phase 3 validated on the server (2026-12-05, gpu2v100): refresh ×3 (2 in-session + 1
      sbatch), 467 digests and 7 syntheses from cache by the 2nd/3rd runs, 0 new atlas
      versions, module names rendered in network.html, report history in
      results_mm/refresh_reports/, sbatch Ollama start/stop logic verified
      (job started its own Ollama on gpu031 and killed it on exit), scheduled via
      login-node cron (scrontab is disabled on this cluster).
- [x] Phase 4 in code (2026-12-06): card illustrations (SDXL 1.0 + fp16 VAE via diffusers,
      LLM-written prompts, Ollama unloaded first, cached), front layout with image, images in
      deck + network.html, `nih-reporter illustrate`, `setup --images`; housekeeping
      (untracked run artefacts, sbatch variables, RESUBMIT_EVERY, unlock hint); README final pass.
- [ ] **On the server:** rebuild the env (`CONDA_OVERRIDE_CUDA=12.9` if on a login node);
      `nih-reporter setup --images --config config/config_matchmaker.yaml` on a GPU node
      (sm_70 must be in the arch list; downloads ~7 GB once); then
      `nih-reporter refresh config/config_matchmaker.yaml` (draws 7 images) and a second
      refresh (draws 0); check cards, deck and network.html; switch scheduling to
      `RESUBMIT_EVERY=30days` and remove the gpu030 crontab.

### Study-section mode (plan: docs/PLAN_study_section.md)
- [x] Phase S1 in code (2026-12-18): similar funded grants + their latest competing review,
      overlap screen (embeddings + LLM side by side), ranked study sections with CSR's index,
      `nih-reporter studysection` / `ss`, `nih-reporter doctor`, `run --target study_section`,
      Snakemake rules `ss_similar → ss_overlap → ss_sections`. Live run (fake LLM): 500
      similar grants, 437 in the pool, top sections GHD, GCAT, MNG.
- [ ] **On the server:** `nih-reporter doctor -c config/config_matchmaker.yaml` on a gpu2v100
      compute node (all hosts OK except PubMed is fine for now); then
      `nih-reporter studysection config/specific_aims.pdf -c config/config_matchmaker.yaml`;
      read `results_mm/study_section/overlap/overlap_report.md` (are the verdicts sensible
      with qwen3.8:27b?) and `sections/section_ranking.md` (do the top sections match where
      you'd expect your grant to go?). Try `--activity-code R01`.
- [x] Phase S2 in code (2026-12-18): rosters of the selected CSR standing sections
      (standing + last 3 meetings' temporary members), reviewers matched to RePORTER PI
      profiles (name + organisation, confidence, `members.overrides`), their grants as
      `grants/rv_*.json` and last-5-years papers (RePORTER grant links + PubMed with an
      affiliation check). Snakemake: `ss_rosters` checkpoint → `ss_member` per reviewer →
      `ss_members`. CLI: `--meetings N`, `--sections-only`.
- [ ] **On the server:** rebuild the env (adds beautifulsoup4 + lxml);
      `nih-reporter doctor` on a compute node (grants.nih.gov, public.era.nih.gov and
      eutils.ncbi.nlm.nih.gov must answer); optionally `export NCBI_API_KEY=...` (3x faster
      PubMed); then `nih-reporter run config/config_matchmaker.yaml --target study_section`
      (or `nih-reporter ss config/specific_aims.pdf -c config/config_matchmaker.yaml`).
      Check `results_mm/study_section/rosters/rosters.md` against one section's roster
      page, and `members/members.md` + `unresolved.csv`; add `members.overrides` for any
      wrong or ambiguous match and re-run (only those reviewers are redone).
- [x] Phase S3 in code (2026-12-18): reviewer summaries (grant digests + papers → one
      synthesis per reviewer), teal reviewer flashcards + `study_section/cards/deck.pptx`,
      reviewer network `study_section/atlas/network.html` with your aims as a star node
      (colour by module or by section). Snakemake: `ss_summary → ss_card_content →
      ss_card_render → ss_card_deck`, `ss_atlas_add → ss_atlas_build`. CLI: `--members-only`.
      Live run (fake LLM, 37 GHD reviewers): 37 summaries, 37 cards, 37-node network.
- [ ] **On the server:** no new packages. On a gpu2v100 node with Ollama up:
      `nih-reporter run config/config_matchmaker.yaml --target study_section` (the reviewer
      steps run because `summarize.enabled` is true; ~37 reviewers × (1–11 grant digests +
      1 synthesis + 1 card) LLM calls per section, digests shared with officer runs are
      cached). Read three `summaries/rv_*.md` against the reviewers' real papers (are the
      expertise, gaps and "likely to ask" specific and correct? any "cited IDs not in this
      member's material"?), flip through `cards/deck.pdf`, and open `atlas/network.html`:
      are the reviewers linked to the star the ones you'd expect to read your aims?
      If the synthesis runs out of context, lower `study_section.reviewers.max_paper_chars`.
- [x] Phase S4 in code (2026-12-18): aims split, fit per reviewer (core / adjacent /
      peripheral / outside + embeddings), section fit with aim coverage and a recommended
      section (`fit/section_fit.md`, draft text for the PHS Assignment Request Form), the
      sweet-spot report (`sweet_spot.html`: PO × section matrix, fit-vs-novelty scatter,
      framing advice for the top pairs), roster changes in the refresh report.
      CLI: `ss --no-fit`, `nih-reporter sweetspot`. Snakemake: `ss_aims → ss_fit →
      ss_section_fit → ss_sweetspot`.
- [ ] **On the server:** no new packages. After the S3 run (or together with it):
      `nih-reporter run config/config_matchmaker.yaml --target study_section` (adds about
      one LLM call per reviewer + one per section + 3 for the sweet spot). Read
      `results_mm/study_section/fit/section_fit.md`: do the classes match what you know of
      a few reviewers? Is any aim uncovered? Then open `sweet_spot.html`: are the top pairs
      plausible, and is the framing advice specific to your aims? The sweet spot needs the PO
      summaries in the same output folder (a full `nih-reporter run` with Matchmaker), or run
      `nih-reporter sweetspot -c config/config_matchmaker.yaml` afterwards.
      Step-by-step brief for an agent doing the S1–S4 server run, with checks and a
      report template: `docs/AGENT_BRIEF_server_run.md`.
- [x] S1–S4 first server run (2026-12-18): CONC/CNBT/CIC, 220 reviewers, 1,329 jobs in
      7 h 32 min, rerun a no-op. Found: (B1) a CLI run's settings were not seen by Snakemake
      (fixed: settings stamps); fit classes too harsh (177 outside / 0 core; fixed: member-fit
      prompt revised, per-aim matching made tolerant).
- [x] **Decided:** the monthly refresh redoes the study-section run too, so `refresh.sbatch`
      now asks for `--time=72:00:00` (was 4 h). Pending chain job 887499 was submitted with
      4 h: cancel and resubmit it after pulling.
- [ ] On the server: check `sinfo -p gpu2v100 -o "%l"` allows 72 h.
- [x] **On the server, full test:** `docs/AGENT_BRIEF_full_test.md`. 1,412/1,412 steps in
      11:59:49, rerun a no-op, CIC recommended (0.523); 107 reviewers moved outside →
      peripheral. The timed refresh was not run.
- [x] Both networks on one page: `<output_dir>/networks.html` (officers | reviewers tabs);
      `nih-reporter atlas networks`.
- [x] Reviewer network kept across runs with dates: added, first/last on a roster, former
      members faded; temporary members retired after 365 days without a meeting
      (`study_section.atlas.retire`); `atlas/build/reviewer_history.tsv`,
      `nih-reporter atlas history`.
- [ ] On the server: check `networks.html` and `reviewer_history.tsv` after the next run.

### Later: speed and upkeep
- [ ] Decide if the summary time is worth it once quality is graded.
- [ ] Shorter digest prompt / smaller digest model, with a larger model for synthesis only.
- [ ] Scheduled refresh (e.g. monthly) and a "what changed" report: new awards, ended
      grants, PO reassignments since the last run.
- [ ] Specific Aims draft generator for a chosen gap (the original stage 4).
- [ ] Optional: export summaries to Word/PDF for sharing.

## Open decisions
- [x] Matchmaker cutoff rule: singletons dropped first, rounded down (option B); top 10%
      (`upper_percentile` 0.90) after 25% proved too broad.
- [x] `parallel_requests` default 1; raise it on the server when testing.
- [ ] Default cap on Matchmaker officers (`max_officers`, e.g. 10)?
- [ ] Group Matchmaker-selected officers into one combined portfolio by default?
- [ ] Default model for summaries once the comparison is done.
