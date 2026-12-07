#!/bin/bash
# Untrained control for the real-data H1/H3 analysis: line i of the task file is "<run_dir> <init_seed>";
# the run's architecture is scored at a random initialization (analysis/real.py --untrained), stage 1 only.
#   scripts/submit.sh cpu --array=0-23 scripts/slurm/real_untrained.sbatch
# Env: TASKS (default scripts/tasks/real_untrained.txt), OUT (default runs/analysis/real_untrained)
#SBATCH --job-name=real_untrained
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
source scripts/activate.sh
read -r RUN INIT <<< "$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "${TASKS:-scripts/tasks/real_untrained.txt}")"
OUT=${OUT:-runs/analysis/real_untrained}
echo "[$(date)] $(hostname) run=$RUN init=$INIT out=$OUT"
[ -f "$OUT/$(basename "$RUN")_init$INIT.json" ] && { echo "already done"; exit 0; }
export OMP_NUM_THREADS=8
python -m amlinterp.analysis.real --run "$RUN" --untrained "$INIT" --out "$OUT"
echo "[$(date)] finished"
