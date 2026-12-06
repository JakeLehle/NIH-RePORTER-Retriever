#!/bin/bash
# Scheduled refresh on a SLURM GPU node: starts Ollama on the node (if it isn't already
# running), runs `nih-reporter refresh`, then stops the Ollama it started.
#
#   sbatch workflow/slurm/refresh.sbatch                                  # default config
#   sbatch --export=ALL,CONFIG=config/other.yaml workflow/slurm/refresh.sbatch
#   sbatch --export=ALL,RESUBMIT_EVERY=30days workflow/slurm/refresh.sbatch   # monthly, no cron
#
# Settings (environment variables; the defaults are for UTSA Arc / sdz852):
#   CONFIG          pipeline config                       [config/config_matchmaker.yaml]
#   ENV_BIN         bin/ of the nih-reporter conda env    [/work/sdz852/.conda/envs/nih-reporter/bin]
#   OLLAMA_BIN_DIR  folder with a GPU `ollama` binary     [/work/sdz852/.conda/envs/agentic-arc/bin]
#                   (the conda-forge ollama package is CPU-only, so Ollama lives outside the env)
#   OLLAMA_MODELS   Ollama model store                    [/work/sdz852/ollama/models]
#   HF_HOME         Hugging Face cache (image model)      [/work/sdz852/hf_cache]
#   OLLAMA_URL      an already-running Ollama to use      [http://localhost:11434]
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
#SBATCH --time=04:00:00
#SBATCH --output=logs/refresh-%j.out
#SBATCH --partition=gpu2v100          # UTSA Arc: V100 GPU partition (rejects --mem)
#SBATCH --account=sdz852

set -euo pipefail
cd "${REPO_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
mkdir -p logs
CONFIG="${CONFIG:-config/config_matchmaker.yaml}"
ENV_BIN="${ENV_BIN:-/work/sdz852/.conda/envs/nih-reporter/bin}"
OLLAMA_BIN_DIR="${OLLAMA_BIN_DIR:-/work/sdz852/.conda/envs/agentic-arc/bin}"
OLLAMA_URL="${OLLAMA_URL:-http://localhost:11434}"
export OLLAMA_MODELS="${OLLAMA_MODELS:-/work/sdz852/ollama/models}"
export HF_HOME="${HF_HOME:-/work/sdz852/hf_cache}"

# The conda env's tools first (`conda activate` isn't available in batch jobs on Arc),
# then the folder with the GPU ollama binary.
export PATH="$ENV_BIN:$OLLAMA_BIN_DIR:$PATH"

# Optional self-rescheduling (submitted first, so a failed refresh doesn't break the chain)
if [ -n "${RESUBMIT_EVERY:-}" ]; then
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
  ollama serve > "logs/ollama-${SLURM_JOB_ID:-local}.log" 2>&1 &
  OLLAMA_PID=$!
  trap '[ -n "$OLLAMA_PID" ] && kill "$OLLAMA_PID" 2>/dev/null || true' EXIT
  for _ in $(seq 1 90); do curl -sf "$OLLAMA_URL/api/tags" >/dev/null && break; sleep 2; done
  curl -sf "$OLLAMA_URL/api/tags" >/dev/null || { echo "Ollama did not start"; exit 1; }
fi

echo "Refreshing with $CONFIG on $(hostname) at $(date -Is)"
nih-reporter models --config "$CONFIG"
nih-reporter refresh "$CONFIG" --cores 1 --profile profiles/server
echo "Done at $(date -Is). Report: see refresh_report.md in the config's output_dir"
