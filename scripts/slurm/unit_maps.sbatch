#!/bin/bash
# Single-unit ablation maps (analysis/unit_maps.py): line i of the task file is "<run_dir> <layer>".
# Needs the run's analysis/real outputs (means, stage 1). Resumable: a rerun continues from the partial file.
#   scripts/submit.sh cpu --array=0-63 scripts/slurm/unit_maps.sbatch
# Env: TASKS (default scripts/tasks/unit_maps.txt), OUT (default runs/analysis/unit_maps)
#SBATCH --job-name=unit_maps
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
source scripts/activate.sh
read -r RUN LAYER <<< "$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "${TASKS:-scripts/tasks/unit_maps.txt}")"
OUT=${OUT:-runs/analysis/unit_maps}
echo "[$(date)] $(hostname) run=$RUN layer=$LAYER out=$OUT"
[ -f "$OUT/$(basename "$RUN")_h$LAYER.json" ] && { echo "already done"; exit 0; }
export OMP_NUM_THREADS=8
python -m amlinterp.analysis.unit_maps --run "$RUN" --layer "$LAYER" --out "$OUT"
echo "[$(date)] finished"
