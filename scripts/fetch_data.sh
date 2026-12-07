#!/usr/bin/env bash
# Download the paper and the evaluation data into the layout potrgs expects.
# Usage: scripts/fetch_data.sh [all|paper|tandt|models|360]   (default: all)
# Sizes: tandt_db.zip ~0.7 GB, models.zip ~14.7 GB, 360_v2.zip ~12 GB, 360_extra_scenes.zip ~3 GB.
# NeRF-Synthetic is not fetched: its images are on Google Drive and the paper trained
# those models itself (see docs/HANDOFF.md, open item 4).
set -euo pipefail
cd "$(dirname "$0")/.."
what="${1:-all}"
mkdir -p data docs/reference

fetch() { # url dest
  [ -s "$2" ] && { echo "have $2"; return; }
  echo "downloading $1"
  curl -fL --retry 5 -C - -o "$2.part" "$1" && mv "$2.part" "$2"
}

if [[ $what == all || $what == paper ]]; then
  fetch https://arxiv.org/pdf/2601.14821v1 docs/reference/potr.pdf
  if command -v pdftotext >/dev/null; then pdftotext -layout docs/reference/potr.pdf docs/reference/potr.txt
  else echo "pdftotext missing (apt install poppler-utils); docs/reference/potr.txt not created"; fi
fi

if [[ $what == all || $what == tandt ]]; then
  fetch https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/datasets/input/tandt_db.zip data/tandt_db.zip
  [ -d data/tandt/truck ] || unzip -q data/tandt_db.zip -d data   # -> data/tandt, data/db
fi

if [[ $what == all || $what == models ]]; then
  fetch https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/datasets/pretrained/models.zip data/models.zip
  [ -d data/models/truck ] || { mkdir -p data/models && unzip -q data/models.zip -d data/models; }
fi

if [[ $what == all || $what == 360 ]]; then
  fetch http://storage.googleapis.com/gresearch/refraw360/360_v2.zip data/360_v2.zip
  fetch https://storage.googleapis.com/gresearch/refraw360/360_extra_scenes.zip data/360_extra_scenes.zip
  mkdir -p data/360
  [ -d data/360/garden ] || unzip -q data/360_v2.zip -d data/360
  [ -d data/360/flowers ] || unzip -q data/360_extra_scenes.zip -d data/360
fi
echo done
