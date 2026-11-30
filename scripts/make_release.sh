#!/usr/bin/env bash
# Bundle what the Colab needs into release/results.tar.gz: per-run config, metrics, thresholds and best
# checkpoint (no activations, no last.pt), plus the analysis tables and figures. Upload the file as the
# asset of a GitHub release tagged v1.0 (the Colab downloads releases/download/v1.0/results.tar.gz).
# Usage (repo root): bash scripts/make_release.sh
set -euo pipefail
cd "$(dirname "$0")/.."
out=release/results.tar.gz
mkdir -p release
shopt -s nullglob
files=()
for d in runs/synth_R?_L?_h64_s* runs/amlhis_R?_L2_h64_s* runs/eth_R?_L2_h64_s*; do
    [ -f "$d/metrics.json" ] || continue          # finished runs only
    files+=("$d/config.json" "$d/metrics.json" "$d/thresholds.json" "$d/best.pt")
done
analysis=$(find runs/analysis -maxdepth 2 \( -name '*.csv' -o -name '*.md' -o -name '*.png' \) \
    -not -path '*/ablation_synth/*' -not -path '*/sae_synth/*' -not -path '*/sae_splitting/*' -not -path '*/pattern_recall/*')
# shellcheck disable=SC2086
tar -czf "$out" --transform 's,^runs/,results/,' "${files[@]}" $analysis
echo "wrote $out ($(du -h "$out" | cut -f1)): ${#files[@]} run files, $(echo "$analysis" | wc -l) analysis files"
