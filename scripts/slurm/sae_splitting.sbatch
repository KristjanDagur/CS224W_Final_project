#!/bin/bash
# Exploratory feature-splitting check after H3 (analysis/sae_splitting.py), one synthetic run per array task.
# Needs the H3 results (runs/analysis/sae_synth/<run>.json) and the train/val/test activations.
#   scripts/submit.sh cpu --array=0-49 scripts/slurm/sae_splitting.sbatch
#SBATCH --job-name=sae_split
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
source scripts/activate.sh
RUN=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "${RUN_LIST:-scripts/tasks/sae_runs.txt}")
OUT=${OUT:-runs/analysis/sae_splitting}
echo "[$(date)] $(hostname) run=$RUN"
[ -f "$OUT/$(basename "$RUN").json" ] && { echo "already done"; exit 0; }
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
python -m amlinterp.analysis.sae_splitting --run "$RUN" --out "$OUT"
echo "[$(date)] finished"
