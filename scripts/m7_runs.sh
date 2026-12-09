#!/usr/bin/env bash
# Milestone 7 runs: baselines, q sweep, POTR and POTR-FT rows of Table I, all datasets.
# Usage: scripts/m7_runs.sh [baseline|sweep|final|ft|table|all]   (default: all)
# Every run skips outputs that already exist, so the script can be restarted.
# Outputs: $W/enc/<scene>_qXX.potr (+ .csv stats), $W/ft/<scene>_qXX.potr,
# $W/eval/*.csv (per view) and $W/logs/*.log; then scripts/m7_collect.py and
# scripts/m7_table.py write docs/results/m7/{baseline,sweep,potr_ft}.csv and table1.md.
# The actual M7 runs used the same commands through a job queue (several jobs at a time
# on one GPU); see docs/results/m7/README.
# Needs: data/weights/lpips_vgg.bin (scripts/fetch_lpips_weights.py) and the
# NeRF-Synthetic models of D-NERFSYNTH in data/models_nerfsynth/<scene>.
set -euo pipefail
cd "$(dirname "$0")/.."
W=${M7_WORK:-/root/potrgs-m7-scratch}
mkdir -p "$W"/{bin,enc,ft,eval,logs}
BIN=$W/bin/potr_m7_$$
trap 'rm -f "$BIN"' EXIT
cp "${CARGO_TARGET_DIR:-target}/release/potr" "$BIN"   # long runs must not see a rebuilt binary
what=${1:-all}

TT="truck train"; DB="drjohnson playroom"
OUT="bicycle flowers garden stump treehill"; IN="room counter kitchen bonsai"
NS="chair drums ficus hotdog lego materials mic ship"
SWEEP_Q="0.3 0.4 0.5"; SWEEP_Q_NS="0.2 0.25 0.3 0.4 0.5 0.6"  # + 360 0.2, T&T 0.35, DB 0.55 0.6 (see README)
# Final q per dataset (D-QDATASET, docs/decisions.md).
declare -A QFINAL=([tandt]=0.35 [db]=0.55 [360]=0.30 [nerfsynth]=0.30)

dataset_of() { case " $TT " in *" $1 "*) echo tandt; return;; esac
  case " $DB " in *" $1 "*) echo db; return;; esac
  case " $OUT $IN " in *" $1 "*) echo 360; return;; esac; echo nerfsynth; }
# "--model M --dataset D [protocol flags]" for a scene (D-EVAL360 for Mip-NeRF 360).
scene_args() { case $(dataset_of "$1") in
  tandt) echo "--model data/models/$1 --dataset data/tandt/$1";;
  db) echo "--model data/models/$1 --dataset data/db/$1";;
  360) case " $OUT " in *" $1 "*) r=4;; *) r=2;; esac
       echo "--model data/models/$1 --dataset data/360/$1 --images images --resolution $r";;
  nerfsynth) echo "--model data/models_nerfsynth/$1 --dataset data/nerf_synthetic/$1";; esac; }
qtag() { printf 'q%03d' "$(python3 -c "print(round($1*100))")"; }

encode() { # scene q
  local o="$W/enc/$1_$(qtag "$2")"
  [ -s "$o.potr" ] || $BIN --iteration 30000 encode $(scene_args "$1") --q "$2" --out "$o.potr" --stats "$o.csv" \
    > "$W/logs/enc_$1_$(qtag "$2").log" 2>&1
}
evalp() { # name model-or-potr dataset [flags]  (a .potr is evaluated with its sidecar settings)
  local n=$1; shift
  [ -s "$W/eval/$n.csv" ] || $BIN eval "$@" --lpips --per-view "$W/eval/$n.csv" > "$W/logs/eval_$n.log" 2>&1
  touch "$W/logs/eval_$n.done"
}
ds_dir() { scene_args "$1" | sed -E 's/.*--dataset ([^ ]+).*/\1/'; }

ALL="$TT $DB $OUT $IN $NS"
if [[ $what == baseline || $what == all ]]; then
  for s in $ALL; do evalp "base_$s" $(scene_args "$s"); done
fi
if [[ $what == sweep || $what == all ]]; then
  for s in $ALL; do
    qs=$SWEEP_Q; [[ $(dataset_of "$s") == nerfsynth ]] && qs=$SWEEP_Q_NS
    for q in $qs; do encode "$s" "$q"; evalp "enc_${s}_$(qtag "$q")" --model "$W/enc/${s}_$(qtag "$q").potr" --dataset "$(ds_dir "$s")"; done
  done
fi
if [[ $what == final || $what == all ]]; then
  for s in $ALL; do q=${QFINAL[$(dataset_of "$s")]}
    encode "$s" "$q"; evalp "enc_${s}_$(qtag "$q")" --model "$W/enc/${s}_$(qtag "$q").potr" --dataset "$(ds_dir "$s")"; done
fi
if [[ $what == ft || $what == all ]]; then
  for s in $ALL; do q=${QFINAL[$(dataset_of "$s")]}; t=${s}_$(qtag "$q")
    encode "$s" "$q"   # cycle 0 = the POTR row
    if [ ! -s "$W/ft/$t.potr" ]; then
      $BIN --iteration 30000 finetune-encode $(scene_args "$s") --q "$q" --cycles 2 --iterations 500 \
        --initial "$W/enc/$t.potr" --workdir "$W/ft/${t}_work" --out "$W/ft/$t.potr" \
        --stats "$W/ft/$t.csv" > "$W/logs/ft_$t.log" 2>&1
      rm -f "$W/ft/${t}_work"/ft*.ply   # large intermediate PLYs
    fi
    evalp "ft_$t" --model "$W/ft/$t.potr" --dataset "$(ds_dir "$s")"
  done
fi
if [[ $what == table || $what == all ]]; then
  python3 scripts/m7_collect.py --scratch "$W"
  python3 scripts/m7_table.py
fi
