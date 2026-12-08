#!/usr/bin/env bash
# Milestone 6 runs (POTR-FT): Truck / Train at q = 0.5, R_FT = 2 cycles of 500
# iterations. Outputs: docs/results/m6/*.log|csv; per-cycle files in $W/<scene>_ft/.
# Also: the sanity run `potr finetune --model data/models/truck --dataset data/tandt/truck
#   --out x.ply --log $R/truck_unpruned_ft500_iterations.csv` (truck_unpruned_ft500.log).
# Usage: scripts/m6_runs.sh [truck|train|all] [binary]   (run from the repo root)
set -euo pipefail
cd "$(dirname "$0")/.."
BIN=${2:-/root/potrgs-m6-scratch/potr_m6_bin}   # a frozen copy: long runs must not see a rebuild
W=${M6_WORK:-/root/potrgs-m6-scratch/runs}
R=docs/results/m6
mkdir -p "$W" "$R"
what=${1:-all}
for s in truck train; do
  if [[ $what == "$s" || $what == all ]]; then
    $BIN finetune-encode --model data/models/$s --dataset data/tandt/$s --q 0.5 \
      --cycles 2 --iterations 500 --workdir "$W/${s}_ft" --out "$W/${s}_q05_ft.potr" \
      --stats $R/${s}_q05_ft_cycles.csv > $R/${s}_q05_ft.log 2>&1
    for f in "$W/${s}_ft"/ft*_iterations.csv; do cp "$f" "$R/${s}_$(basename "$f")"; done
  fi
done
