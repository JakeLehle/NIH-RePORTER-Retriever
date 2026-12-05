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

1. Edit the `#SBATCH` lines (partition, account, GPU type, time). If `ollama` isn't on
   `PATH` inside batch jobs, set `OLLAMA_CMD`, e.g. `OLLAMA_CMD="module load ollama; ollama"`.
   For a pipeline that uses your own long-running Ollama, set `OLLAMA_URL`.
2. Try it once by hand:
   ```bash
   sbatch workflow/slurm/refresh.sbatch
   # another config:
   sbatch --export=ALL,CONFIG=config/other.yaml workflow/slurm/refresh.sbatch
   ```
3. Schedule it. Use **either** option.

   **a. `scrontab`** (SLURM's own cron; jobs run as batch jobs at the scheduled time):
   ```bash
   scrontab -e
   ```
   ```
   #SCRON --job-name=nih-refresh
   #SCRON --time=08:00:00
   #SCRON --gres=gpu:1
   #SCRON --chdir=/work/sdz852/WORKING/NIH-RePORTER-Retriever
   # 03:17 on the 1st of every month
   17 3 1 * * workflow/slurm/refresh.sbatch
   ```
   (`#SCRON` lines take the same options as `#SBATCH`; `scrontab` must be enabled on the cluster.)

   **b. `cron` on a login node that submits the job:**
   ```bash
   crontab -e
   ```
   ```
   17 3 1 * * cd /work/sdz852/WORKING/NIH-RePORTER-Retriever && /usr/bin/sbatch workflow/slurm/refresh.sbatch >> logs/cron.log 2>&1
   ```
   (cron has a minimal `PATH`: use the full path from `which sbatch`.)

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
