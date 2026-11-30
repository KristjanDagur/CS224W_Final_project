#!/bin/bash
# H3: TopK SAEs on the GNN layers of one synthetic run per array task (analysis/sae.py).
# Extracts the training-split activations first if they are missing (val/test exist from the dissection).
#   scripts/submit.sh cpu --array=0-49 scripts/slurm/sae_synth.sbatch
# Env: RUN_LIST (default scripts/tasks/sae_runs.txt), OUT (default runs/analysis/sae_synth), EXTRA (extra sae.py args)
#SBATCH --job-name=sae_synth
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
source scripts/activate.sh
RUN=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "${RUN_LIST:-scripts/tasks/sae_runs.txt}")
OUT=${OUT:-runs/analysis/sae_synth}
echo "[$(date)] $(hostname) run=$RUN out=$OUT"
[ -f "$OUT/$(basename "$RUN").json" ] && { echo "already done"; exit 0; }
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
[ -f "$RUN/activations_train.pt" ] || python -m amlinterp.analysis.hooks --run "$RUN" --split train --device cpu
python -m amlinterp.analysis.sae --run "$RUN" --out "$OUT" ${EXTRA:-}
echo "[$(date)] finished"
