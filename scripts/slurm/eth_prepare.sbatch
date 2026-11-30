#!/bin/bash
# ETH preprocessing (data/eth.py) + CPU smoke test (scripts/eth_smoke.py), before any GPU job.
# Finds the raw file in ETH_RAW_DIR (default /scratch/users/$USER/eth): MulDiGraph.pkl, or a .zip holding
# it, which is unzipped into its own new directory there.
#   scripts/submit.sh cpu scripts/slurm/eth_prepare.sbatch     (normally via scripts/submit_eth.sh)
#SBATCH --job-name=eth_prepare
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/activate.sh
RAW_DIR=${ETH_RAW_DIR:-/scratch/users/$USER/eth}
echo "[$(date)] $(hostname) raw dir $RAW_DIR"; ls -la "$RAW_DIR"
PKL=$(find "$RAW_DIR" -name 'MulDiGraph.pkl' -print -quit)
if [ -z "$PKL" ]; then
    ZIP=$(find "$RAW_DIR" -maxdepth 1 -name '*.zip' -print -quit)
    [ -n "$ZIP" ] || { echo "no MulDiGraph.pkl or .zip in $RAW_DIR"; exit 1; }
    mkdir -p "$RAW_DIR/extracted" && unzip -n -q "$ZIP" -d "$RAW_DIR/extracted"
    PKL=$(find "$RAW_DIR/extracted" -name 'MulDiGraph.pkl' -print -quit)
    [ -n "$PKL" ] || { echo "no MulDiGraph.pkl inside $ZIP:"; unzip -l "$ZIP"; exit 1; }
fi
ls -la "$PKL"; df -h "$RAW_DIR" | tail -1
if [ ! -f data/processed/eth/graph.pt ]; then
    python -m amlinterp.data.eth --raw "$PKL" --out data/processed/eth
fi
ls -la data/processed/eth
echo "[$(date)] smoke test"
OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK python scripts/eth_smoke.py
echo "[$(date)] finished"
