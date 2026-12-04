#!/bin/bash
# H1-H3 on real data: one trained AML or ETH run per array task (analysis/real.py). Needs
# <data_dir>/concepts.pt (python -m amlinterp.analysis.concepts). Resumable: rerunning skips finished stages.
#   scripts/submit.sh cpu --array=0-31 scripts/slurm/real_analysis.sbatch
# Env: RUN_LIST (default scripts/tasks/real_runs.txt), OUT (default runs/analysis/real)
#SBATCH --job-name=real_analysis
#SBATCH --cpus-per-task=12
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
source scripts/activate.sh
RUN=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "${RUN_LIST:-scripts/tasks/real_runs.txt}")
OUT=${OUT:-runs/analysis/real}
echo "[$(date)] $(hostname) run=$RUN out=$OUT"
[ -f "$OUT/$(basename "$RUN").json" ] && { echo "already done"; exit 0; }
export OMP_NUM_THREADS=8
python -m amlinterp.analysis.real --run "$RUN" --out "$OUT"
echo "[$(date)] finished"
