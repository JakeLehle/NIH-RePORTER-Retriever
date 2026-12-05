# Plan — Round 2: `git pull` the new upstream features and run the Matchmaker (PDF aims) pipeline

## Round 1 recap (done, for context)
- Env built: conda env `nih-reporter` (Python 3.12.16) at `/work/sdz852/.conda/envs/nih-reporter`,
  package installed editable, pytest 31/31 green.
- Full run completed: all 5 portfolios summarised into `results/` (Pazin 57 grants ✅,
  group_igvf 24 ⚠️ `U01HG012076/77` mis-citation, the other 3 clean).
- `results/` is **preserved untouched** in Round 2.

## Goal
Pull the updated upstream repo (Matchmaker now accepts **.docx/.pdf** aims, new
`upper_quartile` cutoff method, new `nih-reporter models` command, new
`aims_extracted.txt` output, `documents.py` module) and run the pipeline
**Matchmaker-driven** from the user's specific-aims PDF, writing to a **new separate
output dir** so Round-1 `results/` stays intact.

## Confirmed decisions (user)
- **Run style:** Matchmaker-driven end-to-end (Phase 0 → 1 → 2), officers selected
  automatically from the PDF; no manual PO list for this run.
- **PDF location:** `config/specific_aims.pdf` (user uploads before the run starts).
- **Old outputs:** keep `results/` as-is; the new run gets its own folder via a
  separate config. `.gitignore` already matches `results*/`.

## Environment facts (from Round 1)
- Conda env `nih-reporter` exists with Python 3.12.16 and `nih-reporter-retriever`
  installed editable — reuse it; only re-`pip install -e ".[test]"` if the pull changes
  dependencies.
- Ollama is up with `llama3.1:8b` pulled (~4.9 GB) — Phase 2 is unblocked.
- Network to `api.reporter.nih.gov` and `reporter.nih.gov` already worked in Round 1.
- Working tree clean; branch `main` at `d8551a0`; remote `origin` =
  `https://github.com/JakeLehle/NIH-RePORTER-Retriever.git`. Untracked: `AGENTS.md`,
  `.kilo/` — leave untracked, do not touch.

## Ordered tasks

### Step 1 — Pre-flight
- `ls config/specific_aims.pdf` — **the user uploads this file before starting.**
  If missing, stop and tell the user to drop it at `config/specific_aims.pdf`.
  (Scanned/image-only PDF or old `.doc` will fail; the new code stops with a message —
  in that case tell the user to export a text-layer PDF.)
- `git status` → confirm clean tree (only `AGENTS.md` + `.kilo/` untracked).

### Step 2 — Pull
```bash
git pull --ff-only origin main     # (or plain `git pull` if ff-only fails; never rebase -i)
git log --oneline -5
git diff d8551a0..HEAD --stat      # inventory of what changed
```
Review the diff for: `nih_reporter/documents.py` (new), `matchmaker.py`
(`upper_quartile`, docx/pdf), `cli.py` (`models` command, `aims_extracted.txt`),
`workflow/Snakefile` (checkpoint inputs), and — important — any changes to
`pyproject.toml` / `environment.yml` (new deps for docx/pdf parsing).

### Step 3 — Sync the env + offline tests
```bash
source /apps/anaconda3/2024.10-1/etc/profile.d/conda.sh && conda activate nih-reporter
pip install -e ".[test]"          # picks up any new/changed deps from the pull
pytest tests/ -v                  # expect 31+ tests green incl. any new document tests
nih-reporter --help               # `models` should now be listed
nih-reporter models               # confirm llama3.1:8b is installed & config-resolved
```

### Step 4 — New, separate config for the Matchmaker run
Create `config/config_matchmaker.yaml` (a copy of `config/config.yaml`) with exactly
these changes:
- `output_dir: results_mm`                          # new folder, keeps Round 1 `results/` intact
- `inputs:` → all three entries set to `null` (or commented out) — this run is
  Matchmaker-only; Pazin/IGVF must NOT be re-fetched
- `matchmaker.enabled: true`
- `matchmaker.aims_file: config/specific_aims.pdf`
- `matchmaker.selection.method: upper_quartile`     # new upstream default (was `knee`)
- `matchmaker.selection.min_projects: 2`, `max_officers: null` (defaults)
- `matchmaker.group:` leave default `""` (per-officer summaries, no combined group)
- `summarize:` block unchanged (llama3.1:8b, same budgets)
Do **not** modify `config/config.yaml` or the `.tsv` tables.

### Step 5 — Preview Matchmaker (Phase 0 only)
```bash
nih-reporter matchmaker config/specific_aims.pdf --out-dir results_mm_matchmaker_preview
```
- Check `aims_extracted.txt` — **the extracted text must match what the user's PDF
  says**; report it (head/tail) back so the user can confirm the read was correct.
- Check `selection.md` + `program_officers.tsv`.
- **Gate:** if the selected officer list is empty, > ~15 officers, or looks wrong for
  the aims topic → stop, report to the user, adjust `min_projects`/`max_officers`/
  method per their call and re-run (checkpoint handles re-selection).
- If reasonable (say 1–15 officers) → proceed. (The preview is optional for the final
  run since the pipeline does Matchmaker itself, but it gives us selection.md before
  we commit ~30+ min of fetching + summarising.)

### Step 6 — Full Matchmaker-driven pipeline run
```bash
nih-reporter run config/config_matchmaker.yaml --cores 1
```
Expect, under `results_mm/`:
- `matchmaker/` → `aims_extracted.txt`, `selection.md`, `program_officers.tsv`,
  `program_officers_all.tsv`, `matchmaker.json`
- `grants/po_<name>.json` (one per selected officer) + `grants/manifest.json`
  (`status: "ok"`)
- `summaries/po_<name>.md` + `.json` per officer
- `raw/`, `database/`, `reports/`, `logs/` as before

### Step 7 — Validation
- `pytest tests/` still green.
- `results_mm/grants/manifest.json` → `status: "ok"`.
- Each `results_mm/summaries/po_*.md`: non-empty, 5 required `## ` sections +
  appendix table with one row per grant.
- `cited_ids_not_in_portfolio` empty for every summary (Round 1 showed an 8B model
  can still mis-cite, e.g. `U01` vs `UM1`; if non-empty, report the specific IDs —
  do not silently accept).
- Report card: per officer — grant count, $ latest FY, section check, cited-ID check;
  plus the `aims_extracted.txt` fidelity note and the cutoff that was chosen from
  `selection.md`.

### Step 8 — Error triage (fix forward; keep tests green after every code edit)
1. Read `results_mm/logs/…` (matchmaker.log, fetch/, check_grant_files.log,
   summarize/).
2. Known failure modes from the new README:
   - PDF unreadable (scanned / old .doc) → stop with message; ask user for a text-layer
     PDF. Not a code fix.
   - Matchmaker 403/captcha → stop with message; the documented fallback is manual PO
     list (route 3) — ask the user before switching strategy.
   - >15,000 chars rejected → report how much to trim; user may split the aims.
   - Ollama read-timeout mid-digest → auto-recovered in Round 1 (digests are cached);
     just re-run the same command.
   - `upper_quartile` new code path errors → inspect `matchmaker.py`, fix, re-run
     `pytest`, re-run the step.
3. Never touch `results/` (Round 1) while debugging; all Round-2 writes go to
   `results_mm*`.

## Acceptance (Round 2)
1. `git pull` applied cleanly; `pytest` green in the updated env; `nih-reporter models`
   works.
2. User-confirmed PDF at `config/specific_aims.pdf`; `aims_extracted.txt` matches it.
3. Matchmaker selected a sensible officer set via `upper_quartile` (visible in
   `results_mm/matchmaker/selection.md`).
4. Every selected officer's `results_mm/summaries/po_<name>.md` exists with all 5
   sections, appendix rows == grant count, `cited_ids_not_in_portfolio` empty (or any
   violations explicitly reported).
5. `manifest.json` status `ok`; Round-1 `results/` unchanged (spot-check a Round-1 md
   mtime/size before and after).

## Risks / unknowns
- New deps from the pull may install slowly or hit a solver conflict — fall back to a
  fresh env clone if `pip install -e .` misbehaves in the existing env.
- PDF text extraction fidelity is the user's main new risk; Step 5's
  `aims_extracted.txt` check is the mitigation, and we only proceed after the user
  has seen it (or it is obviously correct and the user pre-authorized proceeding —
  if unsure, ask).
- `upper_quartile` is brand-new code being exercised for the first time against the
  live service; treat its output as review-required (Step 5 gate).
- Runtime scales with selected officer count × portfolio size; Round-1 analog was
  ~58 min for one 57-grant portfolio.

## Checklist
- [ ] Step 1: PDF present at `config/specific_aims.pdf`; tree clean.
- [ ] Step 2: `git pull` done; diff inventoried (incl. dependency changes).
- [ ] Step 3: env synced; `pytest` green; `nih-reporter models` healthy.
- [ ] Step 4: `config/config_matchmaker.yaml` created (own output dir, empty inputs,
      matchmaker on, `upper_quartile`).
- [ ] Step 5: preview ran; `aims_extracted.txt` verified; officer selection sane
      (user-visible).
- [ ] Step 6: full run completed, exit 0.
- [ ] Step 7: validation matrix passes (or violations reported).
- [ ] Step 8: if errors, triaged, fixed, tests green, re-run clean.
