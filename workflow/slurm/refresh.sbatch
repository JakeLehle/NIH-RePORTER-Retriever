#!/bin/bash
# Scheduled refresh on a SLURM GPU node: starts Ollama on the node (if it isn't already
# running), runs `nih-reporter refresh`, then stops the Ollama it started.
#
#   sbatch workflow/slurm/refresh.sbatch                                  # default config
#   sbatch --export=ALL,CONFIG=config/other.yaml workflow/slurm/refresh.sbatch
#
# EDIT the #SBATCH lines for your cluster (partition, account, GPU type) and, if Ollama is
# not on PATH in batch jobs, the OLLAMA_CMD line below (e.g. "module load ollama; ollama").
#SBATCH --job-name=nih-refresh
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=logs/refresh-%j.out
##SBATCH --partition=gpu
##SBATCH --account=YOUR_ACCOUNT

set -euo pipefail
cd "${REPO_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
mkdir -p logs
CONFIG="${CONFIG:-config/config_matchmaker.yaml}"
CONDA_ENV="${CONDA_ENV:-nih-reporter}"
OLLAMA_CMD="${OLLAMA_CMD:-ollama}"
OLLAMA_URL="${OLLAMA_URL:-http://localhost:11434}"

# conda env with everything the pipeline needs (environment.yml)
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"

# Ollama on this node
OLLAMA_PID=""
if ! curl -sf "$OLLAMA_URL/api/tags" >/dev/null; then
  echo "Starting Ollama on $(hostname)"
  $OLLAMA_CMD serve > "logs/ollama-${SLURM_JOB_ID:-local}.log" 2>&1 &
  OLLAMA_PID=$!
  trap '[ -n "$OLLAMA_PID" ] && kill "$OLLAMA_PID" 2>/dev/null || true' EXIT
  for _ in $(seq 1 90); do curl -sf "$OLLAMA_URL/api/tags" >/dev/null && break; sleep 2; done
  curl -sf "$OLLAMA_URL/api/tags" >/dev/null || { echo "Ollama did not start"; exit 1; }
fi

echo "Refreshing with $CONFIG on $(hostname) at $(date -Is)"
nih-reporter models --config "$CONFIG"
nih-reporter refresh "$CONFIG" --cores 1 --profile profiles/server
echo "Done at $(date -Is). Report: see refresh_report.md in the config's output_dir"
