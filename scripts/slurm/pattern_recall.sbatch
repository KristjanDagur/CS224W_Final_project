#!/bin/bash
# Per-pattern recall of the 12 AML runs (one per array task), CPU. Submit with scripts/submit_pattern_recall.sh.
# Run list: scripts/tasks/pattern_recall_runs.txt. Writes runs/analysis/pattern_recall/<run_id>.json.
#SBATCH --job-name=pattern_recall
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
source scripts/activate.sh
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
RUN=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" scripts/tasks/pattern_recall_runs.txt)
OUT=runs/analysis/pattern_recall
echo "[$(date)] $(hostname): $RUN"
[ -f "$OUT/$(basename "$RUN").json" ] && { echo "already done"; exit 0; }
python -m amlinterp.analysis.pattern_recall --run "$RUN" --out "$OUT" --device cpu
echo "[$(date)] finished"
