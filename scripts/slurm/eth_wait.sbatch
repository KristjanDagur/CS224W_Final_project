#!/bin/bash
# Low-resource watcher: wait until the ETH raw file has arrived (size unchanged for 10 minutes, so a
# running scp is not picked up half-way), then queue the pipeline with scripts/submit_eth.sh.
# Runs on a compute node, so it survives the login session.
#   scripts/submit.sh cpu scripts/slurm/eth_wait.sbatch
#SBATCH --job-name=eth_wait
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
RAW_DIR=${ETH_RAW_DIR:-/scratch/users/$USER/eth}
sbatch --test-only --wrap=true >/dev/null 2>&1 || { echo "sbatch does not work from $(hostname); run scripts/submit_eth.sh by hand"; exit 1; }
[ -f runs/eth_jobs.txt ] && { echo "pipeline already queued:"; cat runs/eth_jobs.txt; exit 0; }
echo "[$(date)] $(hostname) waiting for MulDiGraph.pkl or a .zip in $RAW_DIR"
prev=""
while true; do
    f=$(find "$RAW_DIR" -maxdepth 2 \( -name 'MulDiGraph.pkl' -o -name '*.zip' \) -print -quit 2>/dev/null || true)
    if [ -n "$f" ]; then
        size=$(stat -c %s "$f")
        if [ "$size" = "$prev" ] && [ "$size" -gt 0 ]; then
            echo "[$(date)] $f is stable at $size bytes; queuing the pipeline"
            bash scripts/submit_eth.sh
            exit 0
        fi
        prev=$size
    fi
    sleep 600
done
