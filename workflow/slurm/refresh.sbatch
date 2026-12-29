#!/bin/bash
# Scheduled refresh on a SLURM GPU node: starts Ollama on the node (if it isn't already
# running), runs `nih-reporter refresh`, then stops the Ollama it started.
#
#   sbatch workflow/slurm/refresh.sbatch                                  # default config
#   sbatch --export=ALL,CONFIG=config/other.yaml workflow/slurm/refresh.sbatch
#   sbatch --export=ALL,RESUBMIT_EVERY=30days workflow/slurm/refresh.sbatch   # monthly, no cron
#   sbatch --job-name=nih-run --time=16:00:00 \
#     --export=ALL,ACTION=run,CONFIG=my.yaml,OLLAMA_URL=http://localhost:11435 workflow/slurm/refresh.sbatch
#                                    # a plain pipeline run with its own Ollama on port 11435
#
# Settings (environment variables; the defaults are for UTSA Arc / sdz852):
#   CONFIG          pipeline config                       [config/config_matchmaker.yaml]
#   ENV_BIN         bin/ of the nih-reporter conda env    [/work/sdz852/.conda/envs/nih-reporter/bin]
#   OLLAMA_BIN_DIR  folder with a GPU `ollama` binary     [/work/sdz852/.conda/envs/agentic-arc/bin]
#                   (the conda-forge ollama package is CPU-only, so Ollama lives outside the env)
#   OLLAMA_MODELS   Ollama model store                    [/work/sdz852/ollama/models]
#   HF_HOME         Hugging Face cache (image model)      [/work/sdz852/hf_cache]
#   OLLAMA_URL      Ollama to use; started on this host:port if nothing answers there
#                   [http://localhost:11434]. Use another port (and the same port in the
#                   config's summarize.ollama.port) for a private Ollama, so this job never
#                   shares one with another job on the node: a job stops its Ollama on exit.
#   ACTION          refresh (re-pull + "what changed" report) | run (nih-reporter run) [refresh]
#   RESUBMIT_EVERY  if set (e.g. 30days, 4weeks), submit the next run for now+RESUBMIT_EVERY
#                   at the start of this one: SLURM-only scheduling, no cron or scrontab needed.
#                   Skipped if a pending nih-refresh job already exists. Stop the chain with:
#                   scancel --name=nih-refresh --state=PENDING
#
# EDIT the #SBATCH lines for another cluster (partition, account, GPU type).
#SBATCH --job-name=nih-refresh
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=72:00:00            # a refresh with study_section on can take most of a day; the
                                   # job is charged for time used, not this limit. Must be within
                                   # the partition's limit: sinfo -p gpu2v100 -o "%l"
#SBATCH --output=logs/refresh-%j.out
#SBATCH --partition=gpu2v100          # UTSA Arc: V100 GPU partition (rejects --mem)
#SBATCH --account=sdz852

set -euo pipefail
cd "${REPO_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
mkdir -p logs
CONFIG="${CONFIG:-config/config_matchmaker.yaml}"
ACTION="${ACTION:-refresh}"
case "$ACTION" in refresh|run) ;; *) echo "ACTION must be refresh or run, not '$ACTION'"; exit 1;; esac
ENV_BIN="${ENV_BIN:-/work/sdz852/.conda/envs/nih-reporter/bin}"
OLLAMA_BIN_DIR="${OLLAMA_BIN_DIR:-/work/sdz852/.conda/envs/agentic-arc/bin}"
OLLAMA_URL="${OLLAMA_URL:-http://localhost:11434}"
export OLLAMA_MODELS="${OLLAMA_MODELS:-/work/sdz852/ollama/models}"
export HF_HOME="${HF_HOME:-/work/sdz852/hf_cache}"

# The conda env's tools first (`conda activate` isn't available in batch jobs on Arc),
# then the folder with the GPU ollama binary.
export PATH="$ENV_BIN:$OLLAMA_BIN_DIR:$PATH"

# Optional self-rescheduling (submitted first, so a failed refresh doesn't break the chain)
if [ -n "${RESUBMIT_EVERY:-}" ] && [ "$ACTION" = refresh ]; then
  if [ -n "$(squeue -h -u "$USER" -n nih-refresh -t PENDING -o %i 2>/dev/null)" ]; then
    echo "A pending nih-refresh job already exists; not resubmitting."
  else
    sbatch --begin="now+${RESUBMIT_EVERY}" \
      --export="ALL,CONFIG=$CONFIG,RESUBMIT_EVERY=$RESUBMIT_EVERY" workflow/slurm/refresh.sbatch \
      && echo "Next refresh submitted for now+${RESUBMIT_EVERY}"
  fi
fi

# Ollama on this node
OLLAMA_PID=""
if ! curl -sf "$OLLAMA_URL/api/tags" >/dev/null; then
  echo "Starting Ollama on $(hostname)"
  export OLLAMA_HOST="${OLLAMA_URL#*://}"      # serve on the host:port of OLLAMA_URL
  ollama serve > "logs/ollama-${SLURM_JOB_ID:-local}.log" 2>&1 &
  OLLAMA_PID=$!
  trap '[ -n "$OLLAMA_PID" ] && kill "$OLLAMA_PID" 2>/dev/null || true' EXIT
  for _ in $(seq 1 90); do curl -sf "$OLLAMA_URL/api/tags" >/dev/null && break; sleep 2; done
  curl -sf "$OLLAMA_URL/api/tags" >/dev/null || { echo "Ollama did not start"; exit 1; }
fi

echo "$ACTION with $CONFIG on $(hostname) at $(date -Is)"
nih-reporter models --config "$CONFIG"
if [ "$ACTION" = run ]; then
  nih-reporter run "$CONFIG" --cores 1 --profile profiles/server
else
  nih-reporter refresh "$CONFIG" --cores 1 --profile profiles/server
fi
echo "Done at $(date -Is). Outputs in the config's output_dir (refresh: refresh_report.md)"
