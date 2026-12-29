# Scheduling refreshes

`nih-reporter refresh <config>` re-pulls everything for a config (Matchmaker and NIH
RePORTER), re-runs only what changed, and writes a **"what changed" report**:

```
{output_dir}/refresh_report.md                    latest report
{output_dir}/refresh_reports/{timestamp}.md/.json history, one per refresh
```

The report lists, per portfolio, new grants and grants no longer listed (ended or moved to
another officer), changes in active-grant counts and latest-year dollars, officers who
joined or left the Matchmaker selection, officers who moved between network modules, and
how much model work the refresh actually did.

**Cost of a refresh.** Unchanged work is cached, so a refresh where little changed is fast:
- grant digests are reused unless the grant text changes;
- portfolio syntheses are reused unless the digests or the portfolio's facts change
  (a new retrieval date alone doesn't count);
- card text is reused unless its summary changes;
- the atlas adds a version only when an officer's summary content changes, and re-embeds
  only new grants.

In practice a refresh costs roughly the time to re-download the data, plus model time for
new or changed grants and the portfolios they belong to.

A good cadence is **monthly**. NIH RePORTER updates weekly, but portfolios move slowly, and
new awards cluster around council rounds (roughly January, May and August–September).

---

## On a SLURM cluster (Ollama on a GPU node)

`workflow/slurm/refresh.sbatch` starts Ollama on the node (unless it's already running),
runs the refresh with the server profile (`profiles/server`), and stops Ollama afterwards.

1. Check the `#SBATCH` lines (partition, account, GPU, time). The defaults are for UTSA
   Arc: `gpu2v100` rejects `--mem`, and `--ntasks=1` is required. **Time:** 72 h. The
   officer pipeline alone needs well under an hour, but with `study_section.enabled: true`
   the refresh also redoes the study-section run (similar grants re-queried; rosters,
   reviewers and syntheses after their 30-day cache), which can take most of a day for
   ~220 reviewers (a full run from scratch took 12 h). SLURM charges the time used, not
   the limit, so a high limit costs nothing when the job ends early; it may wait a little
   longer in the queue, and it must fit the partition's limit (`sinfo -p gpu2v100 -o "%l"`;
   if sbatch says "Requested time limit is invalid", lower it to that). The self-scheduled
   monthly jobs take their limit from this line. To keep the refresh short instead, point
   `CONFIG` at a copy of the config with `study_section.enabled: false`. The script's paths are
   variables you can override, e.g. `sbatch --export=ALL,ENV_BIN=...,OLLAMA_BIN_DIR=... ...`:

   | Variable | Default (Arc) | What |
   |---|---|---|
   | `CONFIG` | `config/config_matchmaker.yaml` | pipeline config |
   | `ENV_BIN` | `/work/sdz852/.conda/envs/nih-reporter/bin` | the conda env's `bin/` (`conda activate` doesn't work in Arc batch jobs) |
   | `OLLAMA_BIN_DIR` | `/work/sdz852/.conda/envs/agentic-arc/bin` | folder with a **GPU** `ollama` (conda-forge's is CPU-only) |
   | `OLLAMA_MODELS` | `/work/sdz852/ollama/models` | Ollama model store |
   | `HF_HOME` | `/work/sdz852/hf_cache` | Hugging Face cache (card illustrations) |
   | `OLLAMA_URL` | `http://localhost:11434` | the Ollama to use; started on that host:port if nothing answers. Give a job its own port (and the same `summarize.ollama.port` in its config) so two jobs on one node never share an Ollama: each job stops the one it started |
   | `ACTION` | `refresh` | `run` = a plain `nih-reporter run` (e.g. a long test run) instead of a refresh; no resubmission |
   | `RESUBMIT_EVERY` | unset | e.g. `30days`: schedule the next run (see 3a) |

2. Try it once by hand:
   ```bash
   sbatch workflow/slurm/refresh.sbatch
   # another config:
   sbatch --export=ALL,CONFIG=config/other.yaml workflow/slurm/refresh.sbatch
   ```
3. Schedule it. Use **one** of these options; two at once means two refreshes.

   **a. Self-rescheduling job (recommended on Arc, no cron needed):**
   ```bash
   sbatch --export=ALL,RESUBMIT_EVERY=30days workflow/slurm/refresh.sbatch
   ```
   - Each run first submits the next one with `sbatch --begin=now+30days` (skipped if a
     pending `nih-refresh` job already exists), then refreshes. A failed refresh doesn't
     break the chain.
   - See the queue with `squeue -u $USER -n nih-refresh`.
   - Stop it with `scancel --name=nih-refresh --state=PENDING`.
   - Any SLURM time format works for the interval (`4weeks`, `30days`).

   **b. `scrontab`** (SLURM's own cron; **disabled on Arc**). On clusters that allow it:
   ```bash
   scrontab -e
   ```
   ```
   #SCRON --job-name=nih-refresh
   #SCRON --time=72:00:00
   #SCRON --gres=gpu:1
   #SCRON --chdir=/work/sdz852/WORKING/NIH-RePORTER-Retriever
   # 03:17 on the 1st of every month
   17 3 1 * * workflow/slurm/refresh.sbatch
   ```
   (`#SCRON` lines take the same options as `#SBATCH`.)

   **c. `cron` on a login node that submits the job:**
   ```bash
   crontab -e        # on a LOGIN node, not a compute node
   ```
   ```
   17 3 1 * * cd /work/sdz852/WORKING/NIH-RePORTER-Retriever && /usr/bin/sbatch workflow/slurm/refresh.sbatch >> logs/cron.log 2>&1
   ```
   - cron has a minimal `PATH`, so use the full path from `which sbatch`.
   - A crontab lives only on the machine where it was installed. One installed on a compute
     node (on Arc, the phase 3 entry went onto gpu030) fires only on that node, and can
     vanish when the node is re-imaged. Install it on a login node instead, and check the
     cluster allows user crontabs.
   - If you switch to option a, remove the old entry: run `crontab -r` on gpu030.

4. Read the result: `logs/refresh-<jobid>.out`, then `results_mm/refresh_report.md`.

## On a workstation or server without SLURM

With Ollama running as a service and the conda env in place:

**cron**
```
17 3 1 * * cd /path/to/NIH-RePORTER-Retriever && /path/to/conda/envs/nih-reporter/bin/nih-reporter refresh config/config.yaml --cores 1 --profile profiles/server >> logs/refresh.log 2>&1
```

**systemd timer** (user units, `~/.config/systemd/user/`):

`nih-refresh.service`
```ini
[Unit]
Description=NIH RePORTER Retriever refresh

[Service]
Type=oneshot
WorkingDirectory=/path/to/NIH-RePORTER-Retriever
ExecStart=/path/to/conda/envs/nih-reporter/bin/nih-reporter refresh config/config.yaml --cores 1 --profile profiles/server
```

`nih-refresh.timer`
```ini
[Unit]
Description=Monthly NIH RePORTER Retriever refresh

[Timer]
OnCalendar=*-*-01 03:17
Persistent=true

[Install]
WantedBy=timers.target
```
```bash
systemctl --user daemon-reload && systemctl --user enable --now nih-refresh.timer
systemctl --user list-timers            # next run
journalctl --user -u nih-refresh        # logs
```

## Notes
- **Ollama must be running** where the refresh runs. On SLURM the batch script handles this.
- **One refresh at a time per output folder.** Don't schedule a refresh while a manual run
  on the same config is going.
- **The server profile** (`profiles/server/config.yaml`) only re-runs steps whose inputs or
  parameters changed, not steps whose code changed after a `git pull`. Changing the model or
  other `summarize` settings in the config does re-run summaries. Editing a prompt *file*
  doesn't, because its path stays the same; after that, use
  `nih-reporter run <config> --forcerun summarize_portfolio` (and `card_content` for the card prompt).
- **Every report is kept.** `refresh_reports/` holds one per refresh, so you can follow a
  portfolio over time.
