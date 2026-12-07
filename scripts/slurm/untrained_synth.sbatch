#!/bin/bash
# Untrained control for the synthetic H1 dissection (analysis/untrained_synth.py): line i of the task
# file is "<run_dir> <init_seed>".
#   scripts/submit.sh cpu --array=0-11 scripts/slurm/untrained_synth.sbatch
# Env: TASKS (default scripts/tasks/untrained_synth.txt), OUT (default runs/analysis/untrained_synth)
#SBATCH --job-name=untrained_synth
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
source scripts/activate.sh
read -r RUN INIT <<< "$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "${TASKS:-scripts/tasks/untrained_synth.txt}")"
OUT=${OUT:-runs/analysis/untrained_synth}
echo "[$(date)] $(hostname) run=$RUN init=$INIT out=$OUT"
[ -f "$OUT/$(basename "$RUN")_init$INIT.json" ] && { echo "already done"; exit 0; }
export OMP_NUM_THREADS=4
python -m amlinterp.analysis.untrained_synth --run "$RUN" --init "$INIT" --out "$OUT"
echo "[$(date)] finished"
