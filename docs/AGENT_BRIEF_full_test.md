# Agent brief: full end-to-end test of the pipeline (HPV-HNSCC aims), after PR #17

You are an agent working on the UTSA Arc cluster in the user's (Jake's) clone of
`JakeLehle/NIH-RePORTER-Retriever`. Your job: run the **whole** pipeline from scratch on
the user's standard aims page (`config/specific_aims.pdf`, the HPV-associated head and
neck cancer project on APOBEC3A and neoantigens, 2 aims). Check the outputs, compare them
with the first server run, and write a report. Fixes are made later in the cloud session
that wrote the code, so a precise report is worth more than a workaround.

The run goes into a **new output folder** (`results_fulltest/`) with its own officer atlas
(`atlas_fulltest/`) and its own Ollama, so nothing from earlier runs is reused or touched.
`results_mm/` is the first server run (2026-12-18). Keep it as the reference and don't
modify it.

Background: `docs/AGENT_BRIEF_server_run.md` (the first run: what each check means, §6),
`README.md`, `docs/STATUS_study_section.md`.

**Step 0, before anything else: pull the updated repository** (§3). This run needs code
that arrived with PR #17: the `ACTION=run` mode and private Ollama port in
`workflow/slurm/refresh.sbatch`, and `workflow/scripts/compare_fit.py`. It also needs PR #16
(the fixes from the first run). If the checks in §3 fail after the pull, stop and report;
don't run the pipeline on older code.

---

## 1. What this run tests

The full chain, from nothing:
1. **PO mode**: Matchmaker → selected program officers → their portfolios → grant digests →
   portfolio summaries → flashcards with SDXL images + deck → officer atlas (`network.html`).
2. **Study-section mode**:
   - S1 similar grants, overlap screen, section ranking;
   - S2 rosters and reviewers' grants and papers;
   - S3 reviewer summaries, cards and network;
   - S4 aims split, member and section fit, sweet spot.

And the changes merged since the first server run (PRs #16 and the one before it):
- **Settings stamps**: `results_fulltest/study_section/.settings/{similar,sections,roster,members}.json`
  record each stage's settings, so a changed setting reruns the stage (bug B1 in round 1).
- **Revised member-fit prompt.** Round 1 was 177 outside / 34 peripheral / 8 adjacent /
  0 core of 220. The new prompt defines all four levels, decides the per-aim levels first,
  and judges "can this reviewer assess the rigour of this aim?". Per-aim labels are now
  matched tolerantly, and problems are logged as `Member fit: …` warnings.
- **S4 prompts are rule inputs** (an edited prompt reruns only the S4 jobs that use it).
- **Card images**: the style now comes first in the image prompt (CLIP cuts at 77 tokens).
- **`refresh.sbatch`**: `ACTION=run` for a plain pipeline run, and `OLLAMA_URL` on its own port
  starts a private Ollama.

---

## 2. Rules

- Report, don't patch. If you must change something to continue, write it down (file,
  before/after, why). No `git push`, no commits to `main`; leave edits uncommitted.
- Software only through `environment.yml` and an env rebuild; no hand `pip install`.
- No secrets in files or logs. The NCBI key comes only from `$NCBI_API_KEY`; `ncbi.email` stays null.
- NIH policy: don't contact study-section members; flag any output that names a reviewer
  in the assignment-request text or suggests contacting anyone.
- AGENTS.md: wakeups and check-ins for long jobs at most 10 minutes apart (2–5 min in
  sensitive phases).
- Don't delete or edit `results_mm/`, `atlas/` or `config/config_matchmaker.yaml`.
- `git stash list` may show the user's stashed `.gitignore` / `.kilo` edits from the last
  run. Don't drop or pop them; mention them in the report.

---

## 3. Preflight

### 3a. Pull the updated repository from GitHub

```bash
cd /work/sdz852/WORKING/NIH-RePORTER-Retriever
git status --short       # local edits? write them down; don't discard them
git stash list           # the user's earlier stash may be here; leave it alone
git checkout main
git pull origin main     # brings in PRs #16 and #17
git log --oneline -5     # expect "Merge pull request #17" (and #16 below it)
```

If `git checkout` or `git pull` refuses because of local changes to tracked files, don't
`reset`, `stash` or delete them. Report the files and stop: they are the user's. If `main`
has local commits that aren't on GitHub, `git pull` merges them; note that in the report.

Confirm that the new code arrived. All four lines must print `ok`:

```bash
git log --oneline origin/main | grep -qE "pull request #17|\(#17\)" && echo ok   # PR #17 merged
grep -q 'ACTION="${ACTION:-refresh}"' workflow/slurm/refresh.sbatch && echo ok
test -f workflow/scripts/compare_fit.py && echo ok
test -f nih_reporter/fit.py && grep -q "def _aim_key" nih_reporter/fit.py && echo ok   # PR #16 fixes
```

If any of them prints nothing, the merge isn't on GitHub yet, or the pull failed. Stop and
report; don't continue on older code.

### 3b. Environment and node

```bash
export PATH=/work/sdz852/.conda/envs/nih-reporter/bin:$PATH     # or: conda activate nih-reporter
python -c "import bs4, lxml, networkx, playwright; print('ok')"  # no new packages since the last rebuild
python -m pytest -q   # 158 tests, no failures (some skip on Arc; last time 147 passed + 9 skipped of 156)
squeue -u $USER       # note any running or pending nih-refresh job (it uses results_mm/, not this run's folder)
```

On a GPU node (an interactive allocation is enough for these checks):
- `nih-reporter doctor -c config/config_matchmaker.yaml`: all hosts OK.
- Both models are in the store: `qwen3.8:27b` and `nomic-embed-text`
  (`OLLAMA_MODELS=/work/sdz852/ollama/models`).
- The partition's time limit: `sinfo -p gpu2v100 -o "%l"`.

---

## 4. The test config

Make a copy of the Matchmaker config with three changes: its own output folder, its own
officer atlas, and its own Ollama port. Keep it under `logs/`, which is not tracked.

```bash
sed -e 's/^output_dir: results_mm/output_dir: results_fulltest/' \
    -e 's/^  path: atlas  /  path: atlas_fulltest  /' \
    -e 's/^    port: 11434/    port: 11435/' \
    config/config_matchmaker.yaml > logs/config_fulltest.yaml
grep -nE "^output_dir|^  path: atlas|^    port:|aims_file|model: qwen|think:|n_sections|meetings:" logs/config_fulltest.yaml
```

Expected: `output_dir: results_fulltest`, `path: atlas_fulltest`, `port: 11435`,
`aims_file: config/specific_aims.pdf`, `model: qwen3.8:27b`, `think: false`,
`n_sections: 3`, `meetings: 3`. Everything else is as in `config_matchmaker.yaml`:
Matchmaker on, top-10% officer cutoff, summaries, cards with images, officer atlas, study
section with reviewers, fit and sweet spot. If any of the three `sed` lines did not
apply, stop: the run would write into `results_mm/` or the shared atlas.

Dry run (cheap; on a fresh folder Snakemake can only plan up to the Matchmaker and roster
checkpoints, so the job count is small):

```bash
nih-reporter run logs/config_fulltest.yaml -n --profile profiles/server | tail -30
```

---

## 5. The run (one sbatch job, its own Ollama)

```bash
sbatch --job-name=nih-fulltest --time=16:00:00 --output=logs/fulltest-%j.out \
  --export=ALL,ACTION=run,CONFIG=logs/config_fulltest.yaml,OLLAMA_URL=http://localhost:11435 \
  workflow/slurm/refresh.sbatch
```

- Set `--time` to the partition limit if that is below 16 h. If the job hits the limit,
  submit the same command again: the run resumes, and finished work is cached. If it
  then complains about a lock: `nih-reporter run logs/config_fulltest.yaml --unlock`.
- The script starts Ollama on port 11435 (its own) and stops it when the job ends. Check
  that the first lines of `logs/fulltest-<jobid>.out` say "Starting Ollama". If they
  don't, something else answers on 11435: report it.
- Progress: `tail -f logs/fulltest-<jobid>.out`. Per-rule logs are in
  `results_fulltest/logs/` (officer rules) and `results_fulltest/logs/study_section/`.
- Expected time: about 10–11 h. The PO part (7 officers, about 470 grants at ~13.5 s per
  digest, plus syntheses, cards and images) takes 2–3 h. The study-section part (about 220
  reviewers) took 7 h 32 min last time. Write down the real times per part from the log
  timestamps.

### After it finishes

1. **Rerun = no-op**: `nih-reporter run logs/config_fulltest.yaml -n --profile profiles/server`
   → "Nothing to be done". Anything else: report the job table.
2. **Refresh timing** (this informs a pending decision: whether the monthly 4-h refresh can
   include study sections). Run:
   ```bash
   sbatch --job-name=nih-fulltest-refresh --time=16:00:00 --output=logs/fulltest-refresh-%j.out \
     --export=ALL,ACTION=refresh,CONFIG=logs/config_fulltest.yaml,OLLAMA_URL=http://localhost:11435 \
     workflow/slurm/refresh.sbatch
   ```
   Record the wall time and what reran. `results_fulltest/refresh_report.md` should have a
   "Study-section rosters" section (probably with no changes). The caches are fresh
   (under 30 days), so this is a lower bound. A real monthly refresh also re-reads rosters
   and reviewers and re-summarizes reviewers who have new papers.

---

## 6. What to check

Round-1 reference (`results_mm/`, 2026-12-18). Real-world drift is expected, because NIH
data and rosters change daily; report differences, don't treat them as bugs by default.

| | Round 1 |
|---|---|
| Matchmaker officers | 7: Zhong Chen, Wendy Wang, Leah Hubbard, Min-Kyung Song, Connie Sommers, Svetlana Kotliarova, Purevdorj Olkhanud |
| S1 | 500 similar, 441 in the FY2023–27 pool, 395 with a section; overlap WARN, 1 partial (R01DE027750); ranking CONC, NCI-J, ZRG1-F09C-Z, DSR, ZCA1-RPRB-6; selected standing sections CONC, CNBT, CIC |
| S2 | 220 people; 196 matched (156 high, 40 medium), 2 ambiguous, 22 not found |
| S3 | 220 summaries; 11 with invented PMIDs flagged |
| S4 aims | headings, 2 aims |
| S4 classes core/adj/per/out | CIC 0/4/19/30 (0.52), CONC 0/4/13/76 (0.51), CNBT 0/0/3/71 (0.15); all "poor fit" |
| PO fit | Chen 1.00, Wang 0.53, Hubbard 0.47, Song 0.45, Sommers 0.28, Kotliarova 0.20, Olkhanud 0.14 |
| Top pair | Zhong Chen × CIC (0.39) |

### PO mode
- `results_fulltest/matchmaker/selection.md`: the same officers as round 1? `aims_extracted.txt`
  is the HPV-HNSCC text, complete.
- `summaries/po_*.md`: 7 summaries, with any "invented grant number" warnings at the top.
  Read one: are the themes specific?
- `cards/deck.pdf`: 7 officers; the text fits; the images are in a consistent style (style first).
- `atlas_fulltest/network.html`: 7 nodes, named modules, cards open on click.

### Study-section mode, S1–S3
Same checks as `docs/AGENT_BRIEF_server_run.md` §6. Count the cited-ID warnings, and look at
5 reviewer card fronts: is the image style consistent across them?

### S4: the main question is the new member-fit prompt
```bash
python workflow/scripts/compare_fit.py results_mm/study_section/fit/section_fit.json \
       results_fulltest/study_section/fit/section_fit.json
grep -h "Member fit:" results_fulltest/logs/study_section/fit/*.log | sort | uniq -c   # parse warnings
```
- The class table per section, old vs new. The recommended section and the verdicts.
- **Control: CNBT** (brain tumours, neuroimmunology) should stay mostly "outside" for these
  aims. Many CNBT reviewers moving to "adjacent" or "core" means the prompt is too generous.
- **CIC and CONC**: some movement toward peripheral or adjacent is expected (immunology,
  head and neck oncology). Pick 5 reviewers whose class changed and read
  `results_fulltest/study_section/fit/members/rv_*.json` (`per_aim[].why`, `rationale`)
  next to their summary. Is the new class justified?
- Coverage: is each aim covered (at least 2 core or adjacent members) in some section?
- `Member fit:` warnings: how many, and what kind (invalid class, unmatched aim labels)?
- `section_fit.md`: the policy banner is present, the overlap line is present, and the
  assignment-request text names no reviewer.
- `sweet_spot.html`: the PO fit list compared with round 1 (it now comes from a fresh officer
  atlas), the top 3 pairs, and whether the advice is specific.
- `results_fulltest/study_section/.settings/`: 4 files.

---

## 7. Report

Write `logs/fulltest_report.md`:
1. **Environment**:
   - `git rev-parse --short HEAD`, `git status --short`, `git stash list`;
   - node, GPU, Ollama version, models;
   - pytest result and `doctor` output.
2. **Commands and times**: each command; the sbatch job IDs; wall time for the PO part,
   the study-section part and the total; the job count; the rerun result; the refresh
   wall time and what reran.
3. **Numbers**: fill in the §6 table for this run, next to round 1.
4. **S4 comparison**: the output of `compare_fit.py`, the 5 reviewer spot checks, the CNBT
   control and the `Member fit:` warnings.
5. **Errors**: rule or command, the full traceback or log excerpt, the file it points to,
   and whether a resubmit fixed it.
6. **Quality notes**: officer summaries, reviewer summaries, cards and images, sweet-spot advice.
7. **Changes you made**, as diffs.
8. **Suggestions**, kept apart from the facts.
