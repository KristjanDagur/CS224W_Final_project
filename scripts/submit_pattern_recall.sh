#!/usr/bin/env bash
# Submit the AML per-pattern recall array (12 runs) and the summary table job that waits for it.
# Usage (repo root): bash scripts/submit_pattern_recall.sh   -> prints the job IDs
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs runs/analysis/pattern_recall
n=$(wc -l < scripts/tasks/pattern_recall_runs.txt)
A=$(scripts/submit.sh cpu --array=0-$((n - 1)) scripts/slurm/pattern_recall.sbatch)
S=$(scripts/submit.sh cpu --dependency=afterok:$A --job-name=pattern_recall_table --cpus-per-task=1 --mem=2G \
    --time=00:10:00 scripts/slurm/run_cmd.sbatch bash -c \
    'python -m amlinterp.analysis.pattern_recall --summarize runs/analysis/pattern_recall/*.json --out runs/analysis/pattern_recall_table')
echo "pattern_recall=$A table=$S" | tee -a runs/pattern_recall_jobs.txt
