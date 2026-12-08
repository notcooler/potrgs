#!/usr/bin/env bash
# Milestone 5 runs (codec): Truck / Train full pipeline at q = 0.5, Bicycle Table III
# rows and Table IV at q = 0.443. Outputs: docs/results/m5/*.log|csv, data/encoded/*.potr.
# Usage: scripts/m5_runs.sh [truck|train|bicycle|bicycle12|bicycle345|all]
# Bicycle rows 3-5 need data/pruned/bicycle_q0443_full.ply (potr prune --q 0.443 with
# --images images --resolution 4, D-EVAL360; 2,656,822 splats).
# The binary is taken from $CARGO_TARGET_DIR (default target/).
set -euo pipefail
cd "$(dirname "$0")/.."
BIN=data/encoded/potr_m5_bin_$$
trap 'rm -f "$BIN"' EXIT
mkdir -p data/encoded docs/results/m5
cp "${CARGO_TARGET_DIR:-target}/release/potr" "$BIN"   # long runs must not see a rebuilt binary
R=docs/results/m5
E=data/encoded
what=${1:-all}

if [[ $what == truck || $what == all ]]; then
  $BIN encode --model data/models/truck --dataset data/tandt/truck --q 0.5 --eval \
    --property-sizes --out $E/truck_q05.potr --stats $R/truck_q05_full.csv \
    --dequantized-ply $E/truck_q05_deq.ply > $R/truck_q05_full.log 2>&1
  $BIN eval --model $E/truck_q05.potr --dataset data/tandt/truck > $R/truck_q05_eval_potr.log 2>&1
  $BIN eval --model $E/truck_q05_deq.ply --dataset data/tandt/truck > $R/truck_q05_eval_deqply.log 2>&1
fi
if [[ $what == train || $what == all ]]; then
  $BIN encode --model data/models/train --dataset data/tandt/train --q 0.5 --eval \
    --property-sizes --out $E/train_q05.potr --stats $R/train_q05_full.csv \
    > $R/train_q05_full.log 2>&1
fi
# Mip-NeRF 360 protocol (D-EVAL360): full-res images downsampled 4x by the loader.
B="$BIN encode --dataset data/360/bicycle --images images --resolution 4 --q 0.443"
P=data/pruned/bicycle_q0443_full.ply
if [[ $what == bicycle || $what == bicycle12 || $what == all ]]; then
  $B --model data/models/bicycle --color rgb --no-prune --no-compact --no-zstd --eval \
    --out $E/bic_r1.potr --stats $R/bicycle_row1.csv > $R/bicycle_row1.log 2>&1
  $B --model data/models/bicycle --color rgb --no-prune --no-compact --no-zstd --min-width 2 \
    --no-verify --out $E/bic_r1w2.potr --stats $R/bicycle_row1_minwidth2.csv > $R/bicycle_row1_minwidth2.log 2>&1
  rm -f $E/bic_r1.potr $E/bic_r1w2.potr
  # Row 2 (zstd of the row-1 stream; same model, so same PSNR) takes ~20 min.
  $B --model data/models/bicycle --color rgb --no-prune --no-compact \
    --out $E/bic_r2.potr --stats $R/bicycle_row2.csv > $R/bicycle_row2.log 2>&1
fi
if [[ $what == bicycle || $what == bicycle345 || $what == all ]]; then
  $B --model $P --color rgb --no-prune --no-compact --eval \
    --out $E/bic_r3.potr --stats $R/bicycle_row3.csv > $R/bicycle_row3.log 2>&1 &
  $B --model $P --color rgb --no-prune --eval \
    --out $E/bic_r4.potr --stats $R/bicycle_row4.csv > $R/bicycle_row4.log 2>&1 &
  $B --model $P --no-prune --eval --property-sizes \
    --out $E/bic_r5.potr --stats $R/bicycle_row5.csv > $R/bicycle_row5.log 2>&1 &
  wait
fi
