#!/usr/bin/env bash
# Queue the whole ETH pipeline: preprocessing + CPU smoke test -> 12 GPU runs (4 rungs x 3 seeds)
# -> ladder table. Each step waits for the previous one with Slurm dependencies, so nothing depends
# on a login session. The table uses afterany, so it is written even if a run fails.
# Usage (repo root): bash scripts/submit_eth.sh   -> prints and logs the job IDs
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
P=$(scripts/submit.sh cpu scripts/slurm/eth_prepare.sbatch)
n=$(wc -l < scripts/tasks/eth_final.txt)
T=$(scripts/submit.sh gpu --dependency=afterok:$P --export=ALL,TASKS=scripts/tasks/eth_final.txt --job-name=eth \
    --array=0-$((n - 1)) --cpus-per-task=8 --mem=32G --time=12:00:00 scripts/slurm/run_tasks.sbatch)
S=$(scripts/submit.sh cpu --dependency=afterany:$T --job-name=eth_table --cpus-per-task=1 --mem=2G --time=00:10:00 \
    scripts/slurm/run_cmd.sbatch bash -c "python -m amlinterp.analysis.aml_table --reference eth \
    --runs 'runs/eth_R?_L2_h64_s?' --stats data/processed/eth/stats.json --out runs/analysis/eth_ladder_table")
echo "$(date '+%F %T') eth prepare=$P train=$T table=$S" | tee -a runs/eth_jobs.txt
