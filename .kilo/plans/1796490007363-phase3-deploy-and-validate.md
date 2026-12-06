# Phase 3 (PR #8) — deploy on the cluster, validate, schedule

Target: the existing cluster clone at `/work/sdz852/WORKING/NIH-RePORTER-Retriever` (shared, persistent, already in use for Phases 1-2).

## Context (verified at planning time 2026-12-05)

- Remote `HEAD` of `main` = `fdb64a9` and already contains PR #8; local `main` is `e6589b3` with **one** local-only commit ahead of its cached `origin/main`.
- Local-only commit `e6589b3` adds only `.kilo/plans/1796401776224-phase2-atlas-real-embeddings-test.md`. Working tree is clean.
- Upstream `main` has `docs/scheduling.md`, `profiles/server/config.yaml`, `workflow/slurm/refresh.sbatch` (checked via raw GitHub fetch).
- Local `results_mm/` has Phase 1-2 outputs (7 officers, cards, summaries w/ `cache/` dir, `atlas_added/`).
- Conda env: `/work/sdz852/.conda/envs/nih-reporter` (Phase 2 verified: Python 3.12.16, Snakemake 9.27.2, Playwright, pytest).
- Ollama binary: `/work/sdz852/.conda/envs/agentic-arc/bin/ollama`; models `qwen3.8:27b` and `nomic-embed-text` **live on gpu034 only**, `localhost:11434`.
- This interactive planning session is on `gpu030` (no GPU). All model work must run on gpu034.
- Config under test: `config/config_matchmaker.yaml` (unchanged by PR #8; model `qwen3.8:27b`, `num_ctx 32768`, `think: false`, `atlas.path: atlas` already set).
- `atlas/` from Phase 2: 7 officers, 467 grants, 3 modules (sommers/song/olkh, hubbard/kot, wang/chen), `atlas.sqlite`.
- `AGENTS.md`: scheduling wakeups ≤ 10 min (applies to the polling of `sbatch` in step S4).
- `gh` is not on `PATH`; GitHub PR #8 is already merged (verified via web).

## Out of scope

- Phase 4 (AI illustrations) — the user has not chosen an image model.
- Phase 5 (PI network).
- Any `environment.yml` / `pyproject.toml` changes (PR #8 adds no new deps).
- Code changes to `nih_reporter/*` — this is deploy-and-validate only.
- Push to remote.

## Decisions (confirmed by the user — see end of file)

- D1. **Merge strategy**: keep the local `12-4-2026b` commit; land `fdb64a9` via `git pull --rebase` after the upstream file-state check below.
- D2. **Where the refresh runs**: interactive session on **gpu034** (like the Phase 2 validation), not via `sbatch`. `sbatch` is exercised separately as the scheduled path (D3).
- D3. **sbatch validation**: run `sbatch workflow/slurm/refresh.sbatch` once, targeting **gpu034**, to confirm the Ollama start/stop logic works on the cluster before scheduling. `#SBATCH` edits are the user's; the plan provides the recommended values.
- D4. **Refresh cadence**: monthly. `scrontab` (UTSA Arc supports it) is the primary mechanism; cron fallback if the `#SBATCH` lines can't be used by `scrontab`.

## Task list (for the implementation agent)

Every command runs on the shared cluster as `sdz852`; the working directory is the repo unless specified.

### S0. Pre-flight

- [ ] `git status` → clean. `git log --oneline --stat -1` → only the `.kilo/plans/...phase2-...test.md` file.
- [ ] Check whether the file added locally by `e6589b3` is present on `origin/main`:
      `git show origin/main:.kilo/plans/1796401776224-phase2-atlas-real-embeddings-test.md 2>&1 | head -1`.
      Expected: "path does not exist" (the file is a local-only Phase 2 test log). If it **does** exist, do the merge manually and pick your version.
- [ ] Confirm `atlas/atlas.sqlite` and `atlas/network.html` exist (Phase 2 artifacts) — the refresh must not destroy them.
- [ ] `which ollama` returns the agentic-arc env path; `curl -s http://localhost:11434/api/tags` from this node (gpu030) may fail — that's expected (Ollama is on gpu034). Do NOT start Ollama from a non-GPU node.
- [ ] Read `docs/PLAN_cards_atlas.md` §7 and `docs/CHECKLIST.md` for the Phase 2 "next: phase 3" line — that is what this session is about.

### S1. Pull PR #8

- [ ] `git pull --rebase` (or `git pull --no-rebase` if the file-state check above shows a shared path collision — in that case, prefer your local copy).
- [ ] After the pull: `git log --oneline -3` should show `fdb64a9` as the newest; `git status` should still be clean (or only the plan file, if rebase preserved it).
- [ ] `pip install -e .` in the conda env:
      `export PATH=/work/sdz852/.conda/envs/nih-reporter/bin:$PATH && pip install -e .`
      (no new deps expected; the editable install just links the package — PR #8 doesn't change `pyproject.toml` or `environment.yml`.)
- [ ] `nih-reporter --help` — must list the new `refresh` command. If the help still shows the old layout, the editable install is stale and `pip install -e .` did not land (stop and re-check).
- [ ] `nih-reporter refresh --help` — must accept `<config>` and `--profile`.
- [ ] Run `python -m pytest -q` (expect **88** passing; if you get a different count, report which tests are new/failing before going further). Use `/work/sdz852/.conda/envs/nih-reporter/bin/python -m pytest -q` (or `export PATH` first).
- [ ] `cat .kilo/plans/1796401776224-...test.md` is present in `.kilo/plans/` (local Phase 2 log preserved through the pull).

### S2. First refresh (on **gpu034**, in-session)

Prereqs: ssh to gpu034 (or already there); Ollama up on gpu034 with `qwen3.8:27b` + `nomic-embed-text` (verify from gpu034 with `curl -s http://localhost:11434/api/tags`).

- [ ] Snapshot current outputs (safety copy, cheap):
      `cp -al results_mm results_mm_pre_phase3` (hardlinks — use `cp -al` not `cp -r` to save disk; ~few GB).
      `cp -al atlas atlas_pre_phase3`.
      Do NOT copy `atlas.sqlite` alone — the hardlink approach copies the whole dir so the SQLite file is included.
      (If disk is tight, at minimum copy `atlas_pre_phase3/` and the `results_mm/summarize/cache/` dir.)
- [ ] `cd /work/sdz852/WORKING/NIH-RePORTER-Retriever`.
- [ ] Run:
      `export PATH=/work/sdz852/.conda/envs/nih-reporter/bin:$PATH`
      `nih-reporter refresh config/config_matchmaker.yaml`
      (this is `--cores 1` by default per the sbatch; the interactive default is the same path as the previous full `run`).
- [ ] Expected first-run behaviour (based on the PR #8 description; the report line in the PR says "0 run" but that is for the *second* run with pre-filled caches):
      - Matchmaker + RePORTER fetches are forced (re-download ~467 grants).
      - 166/166 grant digests should be **from cache** (keyed by model+prompt+text; text unchanged).
      - 6/6 portfolio syntheses should be **fresh** — the new `synthesis` key does not include the retrieval date, but the local `results_mm/summaries/cache/synthesis/*.json` dir did not exist before this run, so this is the first time the new cache is populated.
      - 7/7 card texts should be **fresh** (same reason).
      - Atlas: **7 new versions** (one per officer, all content-hash — the PR notes "the first run after merging adds one new version per officer in the atlas"). 7 new grant-vector embeddings for the 7 newly-fresh summaries (unchanged grants are not re-embedded).
      - 3 module renames (new model-named names, e.g. "Glioblastoma immunotherapy").
      - `results_mm/refresh_report.md` produced; `results_mm/refresh_reports/` directory has the timestamped copy.
- [ ] Wall-clock: with ~6 cold syntheses + 7 card texts + 7 officer embeds, expect 10-30 min after the RePORTER download. If more, check `results_mm/logs/` (per-job log) before panicking — the 166 digests are the expensive part when cold; if they are not from cache, stop and diagnose the cache key.
- [ ] **Read the first report** (`cat results_mm/refresh_report.md`):
      - "new grants" / "no longer listed" per officer — should be mostly empty or small (it's been ~4 days; some grants end/renew).
      - "officer moves between modules" — expected to be non-empty, because the module **names** are new; the membership itself may have changed if any edge crossed the min-rho boundary.
      - "how much model work was redone" — should match the counts above.

### S3. Second refresh (on **gpu034**, in-session)

This is the canonical "nothing changed" proof. Run without any data edits between S2 and S3.

- [ ] `nih-reporter refresh config/config_matchmaker.yaml`
- [ ] Expected (per PR #8):
      - 166/166 digests from cache.
      - 6/6 syntheses **from cache** (the "Run:" line in the report should say "synthesis from cache").
      - 7/7 card texts from cache.
      - **0 new atlas versions** (this is the critical Phase 3 acceptance).
      - Module names cached (no new model calls).
- [ ] Confirm `results_mm/refresh_report.md` now matches "almost no model work"; `results_mm/refresh_reports/` should have **2** timestamped entries (one per refresh).
- [ ] Confirm `atlas/build/build.json` and `atlas/build/modules.tsv` have the 3 module names populated (model-generated) and 7 officer rows with 2 versions each (v1 from Phase 2 / pre-merge, v2 from S1 / first post-merge refresh, same content or updated — check `n_grants`).
      - Quick check: `python -c "import json; d=json.load(open('atlas/build/build.json')); print(d)"` (or `cat atlas/build/modules.tsv | head`).
- [ ] Open `atlas/network.html` once (Phase 2 confirmed it loads with 0 console errors; just confirm the page still renders and now shows the module **names** in the legend).

### S4. Validate `sbatch` (on **gpu034**, as a batch job)

- [ ] Before running, edit `workflow/slurm/refresh.sbatch` #SBATCH lines for UTSA Arc:
      - **Recommended** (adjust if the user's normal partition differs — ask):
        ```
        #SBATCH --job-name=nih-refresh
        #SBATCH --gres=gpu:1
        #SBATCH --cpus-per-task=4
        #SBATCH --mem=64G
        #SBATCH --time=04:00:00
        #SBATCH --output=logs/refresh-%j.out
        #SBATCH --partition=gpu        # or the user's normal partition
        #SBATCH --account=sdz852       # or the user's normal project
        ```
        (The user's existing `config_matchmaker.yaml` was run on gpu034 with the same V100/A100 class; pick a GPU node class that has `qwen3.8:27b` — if the model is only loaded on gpu034's GPU, prefer `--constraint` or a `gres` flag that pins it. If unsure, run with `--constraint=gpu034` or just let the scheduler pick any GPU node and rely on the `source $(conda info --base)/etc/profile.d/conda.sh` line to activate the env — Ollama will not have the model unless it is pulled on that node, so for this validation the script should run on gpu034.)
      - `set -euo pipefail` is already in the script.
      - The line `source "$(conda info --base)/etc/profile.d/conda.sh"` is a known gotcha on this cluster (per brain #7, that path does not exist for `sdz852`). **Replace it with the direct PATH export** the rest of the script could survive without:
        ```bash
        export PATH=/work/sdz852/.conda/envs/nih-reporter/bin:$PATH
        ```
        (Do not delete the `set -euo pipefail`; do not delete the Ollama start/stop logic — that is the whole point of the script.)
      - Save the edited copy as `workflow/slurm/refresh.sbatch` so the next `sbatch` run uses it.
- [ ] Confirm the Ollama-start fallback actually works: the script curls `http://localhost:11434/api/tags`; on gpu034 where Ollama is already running from the interactive session, that curl will succeed and the script will **not** start a second Ollama, nor will it kill the existing one (the `trap` only fires on the `OLLAMA_PID` it set itself). That's correct behaviour. Note in the report: "sbatch reused the interactive Ollama on gpu034; no second instance started."
- [ ] `mkdir -p logs` (already in the script).
- [ ] `sbatch workflow/slurm/refresh.sbatch`
- [ ] `scontrol show job <id>` or `squeue -u sdz852` to track; `tail -f logs/refresh-<id>.out` (use `tail` or a watcher; AGENTS.md: wakeups ≤10 min).
- [ ] Expected: the sbatch runs the **same** `nih-reporter refresh` command. On the second invocation it should report ~0 model work (caches hot). It will still force the Matchmaker + RePORTER re-fetch, so allow ~10 min.
- [ ] After completion: `ls -la results_mm/refresh_reports/` should now have **3** timestamped entries. `ls results_mm/refresh_report.md` exists. `squeue` shows the job as DONE, not FAILED.
- [ ] If the sbatch fails: capture `tail -30 logs/refresh-<id>.out`, the full log at `logs/ollama-*.log` if a second Ollama was started, and the `sacct -j <id> -l` output. Do not loop; diagnose once and report.

### S5. Schedule it

After S4 succeeds, the user picks one of (per `docs/scheduling.md`):

- **`scrontab`** (recommended on UTSA Arc):
  ```
  #SCRON --job-name=nih-refresh
  #SCRON --time=08:00:00
  #SCRON --gres=gpu:1
  #SCRON --chdir=/work/sdz852/WORKING/NIH-RePORTER-Retriever
  #SCRON --partition=gpu
  #SCRON --account=sdz852
  17 3 1 * * workflow/slurm/refresh.sbatch
  ```
  Edit the #SCRON lines to match the #SBATCH lines from S4 (partition/account).
  `scrontab -l` to verify.
- **or login-node `cron`**:
  ```
  17 3 1 * * cd /work/sdz852/WORKING/NIH-RePORTER-Retriever && /usr/bin/sbatch workflow/slurm/refresh.sbatch >> logs/cron.log 2>&1
  ```
  (Use the full path from `which sbatch`; the sandbox does not ship `/usr/bin/sbatch`.)

- [ ] Confirm exactly **one** refresh is scheduled (the other mechanism is NOT active). Do not keep both.
- [ ] Note the scheduled time in the project `CHECKLIST.md` (one new tick under the Phase 3 "Server" row — leave the rest alone; do not rewrite the file).

### S6. Record the validation

- [ ] Update `docs/CHECKLIST.md`:
  - Under "Flashcards + officer network": add a checked line:
    `- [x] Phase 3 validated on the server (YYYY-MM-DD, gpu034): refresh ×3 (2 in-session + 1 sbatch), 0 new atlas versions on the 2nd/3rd runs, module names rendered in network.html, report history in results_mm/refresh_reports/, sbatch Ollama logic verified, scheduled with <scrontab|cron>.`
  - Move the old unchecked "Phase 3" bullet to checked.
- [ ] Update `docs/PLAN_cards_atlas.md` §6 Phase 3 — tick P3.1-P3.5 and add a one-line entry to §9 Progress log:
  `- 2026-XX-XX: Phase 3 validated on the cluster (2 refreshes in-session + 1 sbatch), 0 new atlas versions by the 2nd run, module names shown, scheduled with <mechanism>.`
- [ ] `git add docs/CHECKLIST.md docs/PLAN_cards_atlas.md workflow/slurm/refresh.sbatch` (and only those).
- [ ] `git status` → the diff should be exactly those 3 files. Nothing under `results_mm/`, `atlas/`, or `.kilo/plans/`.
- [ ] `git commit -m "Phase 3: validate refresh on gpu034, schedule via <mechanism>"` — single commit, no PR (this is a maintenance commit on `main`, user's working repo).
- [ ] **Do NOT push.**

### S7. Log to brain and finish

- [ ] `brain_save` (project `nih-reporter-retriever`): one entry per phase of the S2/S3 outputs — first run: 166 digests cached, 6 syntheses fresh, 7 cards fresh, 7 new atlas versions, 3 module names; second/third runs: all 3 caches warm, 0 new atlas versions; sbatch Ollama logic; scheduling mechanism + cron/scrontab line.
- [ ] `brain_save` (gotcha): `source $(conda info --base)/etc/profile.d/conda.sh` does not exist on this cluster (per brain #7); `refresh.sbatch` needs a direct `PATH` export.
- [ ] `brain_log_session` (outcome success; changes: 1 new commit; next: Phase 4 after an image model is picked, or the PI network).

## Failure modes and how to handle them

| Symptom | Likely cause | Action |
|---|---|---|
| `git pull --rebase` conflicts on the `.kilo/plans/1796401776224-...test.md` file | Upstream also added that path | `git checkout --ours .kilo/plans/...test.md` then `git rebase --continue`. |
| `nih-reporter refresh --help` missing after pull | Editable install not refreshed | `pip install -e .` again; check `python -c "import nih_reporter; from nih_reporter import cli; print(cli.refresh)"`. |
| Refresh fails at the Matchmaker step with "connection refused" | Ollama not on gpu034 | `curl http://localhost:11434/api/tags` from gpu034; if missing, start `ollama serve` in a background terminal on gpu034 and re-run the refresh. |
| Refresh takes 1h+ in S2, not ~15 min | Digests are cold | Stop; check `results_mm/summaries/cache/qwen3.8_27b/` — if empty, the key changed and the previous cache is invalid. Do NOT delete the existing cache to "force warm"; investigate the key first. |
| Atlas `n_grants` in `build.json` is 0 or missing | The content-sha-based versioning changed which row is "latest" | Run `python -c "import sqlite3; c=sqlite3.connect('atlas/atlas.sqlite'); print(c.execute('select po_key,max(version_id),count(*) from versions group by po_key').fetchall())"`. Report; don't fix. |
| sbatch `refresh.sbatch` dies on Ollama start line | `source $(conda info --base)` gotcha (known) | Already handled in S4 (use direct `PATH` export). If the script still fails there, capture the log and report. |
| `sbatch` lands on a non-gpu034 node and can't talk to Ollama | Model not pushed to that node | Re-submit with `--constraint=gpu034` or move both `#SCRON` `constraint` and `sbatch` to a pin. Report the cluster's GPU node list to the user. |

## Acceptance (all must be true before the commit in S6)

1. `pytest` 88/88 passing.
2. `nih-reporter refresh` runs successfully **twice** in-session on gpu034, the second one reporting 0 syntheses and 0 card-texts redo.
3. `atlas/build/build.json` and `atlas/build/modules.tsv` are consistent: 7 officers, 3 modules, module names populated.
4. `atlas/network.html` renders with 0 console errors, module names in the legend (Playwright smoke test optional; if not run, at least confirm the file size > 500 KB and `grep -q "Glioblastoma\|immunotherapy\|NCI" atlas/network.html` or similar).
5. `results_mm/refresh_reports/` has ≥ 2 timestamped `.md` files.
6. `workflow/slurm/refresh.sbatch` runs end-to-end via `sbatch` once (Ollama start/stop logic exercised).
7. Exactly one scheduling mechanism is in place (`scrontab` or login-node cron, not both).
8. `git status` clean on `main`; 1 new commit; `git log --oneline -3` looks right; **no push**.
9. Brain + CHECKLIST + PLAN updated.

## Explicit out of scope

- No source changes to `nih_reporter/`.
- No `environment.yml`/`pyproject.toml` changes.
- No Phase 4 (image) or Phase 5 (PI network) work.
- No push to remote.
- No destructive changes to `results*/`, `atlas/`, `.kilo/plans/` (the safety copy in S2 covers this; the hardlinked `results_mm_pre_phase3` + `atlas_pre_phase3` are the rollback).

## User decisions (recorded)

- D1. Merge: keep local `12-4-2026b`; rebase to land `fdb64a9`. (Default; confirm before pulling.)
- D2. Run the refresh interactively on gpu034 (not `sbatch`).
- D3. `sbatch` is exercised once as the scheduled path to verify Ollama start/stop; `#SBATCH` lines set to `gpu:1, 4 CPUs, 64 GB, 4 h` on the user's normal GPU partition/account.
- D4. Cadence: monthly, `scrontab` primary, cron fallback.
