# Full pipeline run: rebuild env, enable cards, run Matchmaker → retrieve → summarize → flashcards

## Goal
Rebuild the `nih-reporter` conda env (the pull added `playwright-python`, `python-pptx`,
`networkx`, and Chromium's shared-libs), add the missing `cards:` block to
`config/config_matchmaker.yaml` (so the pipeline gates cards **on** — Snakefile:72
`CARDS = bool(CARDS_CFG.get("enabled", False)) and SUMMARIZE`, and SUMMARIZE is already
true), then run the full pipeline end-to-end using `config/specific_aims.pdf`. Target
outputs (all under `results_mm/`):

- `summaries/po_<officer>.md` and `.json` (one per selected PO; `_digest_cell` fix
  applied at render time).
- `cards/po_<officer>.json`, `po_<officer>_front.png`, `po_<officer>_back.png`,
  `po_<officer>.pdf`.
- `cards/deck.pptx` and `cards/deck.pdf`.

## Out of scope (user-confirmed)
- **Network / officer graph (Phase 2)** — `nih_reporter/atlas.py` is absent;
  `docs/PLAN_cards_atlas.md` is Phase 2 unchecked. No `network.html` in this run.
- Phase 4 AI illustrations, `profiles/server/config.yaml` (Phase 3).

## Locked facts (verified from source)
- **Digest cache key** = `[client.model, client.temperature, client.seed]`
  (llm.py:77,86 — `content_key()`). So `qwen3.8:27b` + `temperature:0.2` + `seed:42`
  + `config/specific_aims.pdf` + unchanged grant text → **all 92 digests in
  `results_mm/summaries/cache/qwen3.8_27b/` are reused**; the model only
  re-digests grants whose text changed.
- **Rebuild does NOT invalidate the cache** — the cache lives in `results_mm/`
  (not in the env) and is keyed on data, not on interpreter.
- **`_digest_cell` fix is render-time only** (summarize.py:281-282 — the
  `render_markdown` appendix row). The cache key does not include render code,
  so reuse of the cache still applies the fix to every `.md` appendix row.
- **Cards gate** (Snakefile:71-74):
  ```
  CARDS_CFG = config.get("cards") or {}
  CARDS     = bool(CARDS_CFG.get("enabled", False)) and SUMMARIZE   # SUMMARIZE = True
  CARD_KINDS = set(CARDS_CFG.get("include") or ["program_officer"])
  CARD_SIZE  = tuple(CARDS_CFG.get("size") or cards.DEFAULT_SIZE)
  ```
  `config_matchmaker.yaml` currently has **no `cards:` block** → `CARDS` is False →
  no cards produced. Must add the block.
- **Reference block** (config.yaml:103-112, verbatim):
  ```yaml
  cards:
    enabled: true
    include: [program_officer]
    size: [1920, 1080]
    deck: true
    prompt: workflow/prompts/flashcard.txt
  ```
- **Uncommitted fix** to preserve: `nih_reporter/summarize.py` adds
  `_digest_cell()` (returns `"(not stated in abstract)"` for empty `research_question`
  / `approach` cells) and uses it in `render_markdown`'s appendix row. This is the
  Round 2 quality-review fix (placeholder for the two known empty digest cells on
  U19CA264338).
- **Working tree** (git status): HEAD `2e57c1c` (merge of PR #4 "flashcards");
  modified `nih_reporter/summarize.py` (the fix above); untracked
  `AGENTS.md`, `.kilo/`, `config/config_matchmaker.yaml`, `config/specific_aims.pdf`.
- **Conda env**: `/work/sdz852/.conda/envs/nih-reporter` (Python ≥3.11 <3.13).
  Not in the protected set (`base`, `agentic-arc`). Safe to remove/recreate.
- **Ollama**: expected at `http://localhost:11434` with `qwen3.8:27b` installed
  (Round 1 + 2 ran against it; the model is local, not remote).
- **CLI flags** (cli.py): `--cores` (default 1), `--refresh` (is_flag, re-query
  the API even if raw results exist), `--dry-run`, `--retrieve-only`.
- **Cards flow** (cards.py): `build_card(summary, cfg, client, emails)` →
  `content` (LLM quiz via `Prompt.render`) → `facts` (from the summary's `grants`
  + emails from `matchmaker/program_officers_all.tsv`) → `HTML` → Playwright
  `render_cards()` → `_front.png` / `_back.png` / `.pdf` → `card_deck()` →
  `deck.pptx` + `deck.pdf`.
- **Expected officers** (from Round 2, `results_mm/summaries/`): 7 POs — Po.
  Kotliarova (104), Chen (96), Sommers (84), Olkhanud (78), Song (75), Hubbard
  (17), Wang (13). Total 467 grants.

## Ordered steps

### 1. Preserve the uncommitted `summarize.py` fix (belt-and-braces)
```bash
git diff nih_reporter/summarize.py > /tmp/kilo/summarize_fix.patch
```
The conda rebuild will not touch the working tree, but this guards against
accidental `git reset` / `git stash --drop` during the session. Do NOT discard; the
run will pick it up because Snakemake runs the Python **in place** (the `pip
install -e .` editable install means `summarize.py` edits are live).

### 2. Rebuild the conda env
```bash
source /apps/anaconda3/2024.10-1/etc/profile.d/conda.sh
conda deactivate 2>/dev/null || true
conda env remove -n nih-reporter
conda env create -f environment.yml
conda activate nih-reporter
```
- `environment.yml` already has `playwright-python ≥1.49`, `python-pptx`,
  `networkx ≥3`, and Chromium's shared-libs (`nss`, `nspr`, `atk-1.0`,
  `at-spi2-atk`, `at-spi2-core`, `libcups`, `libdrm`, `libgbm`, `libxkbcommon`,
  `alsa-lib`, `pango`, `cairo`, `dbus`, `expat`, `fontconfig`, `xorg-libx*`).
- If `bioconda` is in the env list, expect a longer solve (the env list is
  `defaults, conda-forge, bioconda` per prior rounds).

### 3. Install the package and verify
```bash
pip install -e .
nih-reporter --help                # confirms CLI importable; lists cards/setup
nih-reporter models                # confirm Ollama up and qwen3.8:27b installed
pytest tests/ -q                   # expect 66 tests green (65 prior + 1 since Round 2)
```
If `pytest` reports >10 failures, stop and triage before the run. The `_digest_cell`
fix is the only code change since Round 2; `/tmp/kilo/summarize_fix.patch` is the
recovery patch.

### 4. One-time Chromium install into the env
```bash
nh-reporter setup
```
- Downloads Chromium into `$CONDA_PREFIX/share/playwright-browsers` (safe to remove
  with the env). Fallback path in `browser.py`: if the CDN is blocked, use the
  env's X11 libs + a system Chrome.
- Verify it emits `Chromium <ver> OK` and the `python-pptx` import probe passes.

### 5. Add the `cards:` block to the active config
Append to the end of `config/config_matchmaker.yaml`:
```yaml
# Study flashcards for each portfolio summary (Phase 1 of PR #4).
# Text from the local model above; facts (counts, dollars, years, email) from the
# cached grants + matchmaker emails. Rendering via Playwright + headless Chromium
# (see steps 2-4 above); run `nih-reporter setup` once before this run.
cards:
  enabled: true
  include: [program_officer]
  size: [1920, 1080]
  deck: true
  prompt: workflow/prompts/flashcard.txt
```
This is the ONLY config change; do not modify `summarize.ollama.model`, the
Matchmaker selection, or any API filter.

### 6. Dry-run to confirm the DAG
```bash
nih-reporter run config/config_matchmaker.yaml --cores 1 --dry-run
```
The DAG should now include `card_content`, `card_render`, `card_deck` rules for each
officer, with `rule all` targeting the full card set.

### 7. Full run (submit to a SLURM batch job, not this interactive session)
Write `/tmp/kilo/run_full.slurm`:
```bash
#!/bin/bash
#SBATCH --job-name=nih-reporter-full
#SBATCH --partition=<normal-partition>
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=results_mm/logs/sbatch.out

source /apps/anaconda3/2024.10-1/etc/profile.d/conda.sh
conda activate nih-reporter
cd <workdir>
nih-reporter run config/config_matchmaker.yaml --cores 1 --refresh
```
- `--refresh` forces a fresh Matchmaker + RePORTER API retrieval, but the digest
  cache (key = model + temperature + seed + digest prompt + grant text, none of
  which change) still skips re-digesting unchanged grants.
- `--cores 1` per the README ("Speed" section); do not raise it.
- Do NOT `conda deactivate` while the run is in progress.

### 8. Validation (evidence per officer)
- `results_mm/grants/manifest.json` — `status: "ok"`, all 467 grants.
- For each officer: `po_<name>.md` non-empty, 5 `## ` sections + Appendix table with
  one row per grant.
- `po_<name>.json` — `grant_digests` present; empty cells (if any) now read
  `"(not stated in abstract)"` (the `_digest_cell` fix).
- `cited_ids_not_in_portfolio` empty in each `po_*.json`.
- `cards/po_*_front.png` and `po_*_back.png` exist at **1920×1080** (PNG check via
  `file` or `python -c "from PIL import Image; Image.open('...').size"` if Pillow is
  in the env; else `identify`/`exiftool`).
- `cards/deck.pptx` opens in PowerPoint/LibreOffice without missing-media warnings;
  `cards/deck.pdf` page count = 2 × N officers (front, back, front, back...).
- `cards/po_*.json` `content.quiz` has 3–5 items; `cited_ids_not_in_portfolio` empty.
- `logs/cards/po_*.log` — no `BrowserError`, no `CardError`, no "Could not fit"
  warnings.

### 9. Report card (per officer)
- Officer name, institute, email (from `matchmaker/program_officers_all.tsv`).
- Grants count, $ latest FY (from `grants/po_*.json`).
- `summary.timing.seconds_per_digest_median` and cache hits (from `po_*.json`
  `summary.timing`).
- Card rendering: front/back file sizes + 1920×1080 OK + quiz count.

## Risks and mitigations
- **Conda solve failure on `playwright-python` + Chromium libs.** Mitigation: the env
  is rebuildable from `environment.yml`; if solve stalls, use `conda create -n
  nih-reporter --clone <existing>` as a fallback (preserves the pip install and
  re-adds the new deps on top), or rebuild without the xorg libraries and let the
  `browser.py` fallback handle the missing shared libs.
- **`pip install -e .` in a fresh env hits a solver error.** Mitigation:
  `--no-build-isolation`, or `pip install --no-deps` + `pip install -r
  requirements.txt`. The env is discardable.
- **Ollama down or model missing.** Mitigation: `ollama pull qwen3.8:27b` (the model
  was already on this server in Round 1 + Round 2). The CLI surfaces this via
  `nih-reporter models` in Step 3.
- **Matchmaker picks a different officer set after a 4-day gap.** Mitigation: this
  is expected and correct; any officer change means the digest cache for that
  officer's grants will be a cold start. The run still finishes; budget extra wall
  time.
- **Text overflow on a card.** `FIT_JS` in `cards.py` should already have measured
  and fitted every field; if not, the log will say which field. Do not retry with a
  bigger size; tighten the prompt's list lengths and re-run just `card_content` for
  that officer.
- **Walltime.** If the session dies mid-run, the checkpoint + digest cache mean a
  restart of the same command picks up where it left off. Submit the run via sbatch
  first (Step 7) and treat this interactive session only as a launch + monitor step.

## Explicit next step
After Step 3 passes and Step 4 (`nih-reporter setup`) is clean, proceed to Step 5
(config edit) and Step 6 (dry-run) in this session; Step 7 (sbatch) is the user's
call on walltime / scheduling — do NOT start a multi-hour run inside a short interactive
window. If the user wants, I can hand off the sbatch script to paste.
