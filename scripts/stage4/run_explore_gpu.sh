#!/bin/bash
# Stage 4 item 3, EXPLORATORY, validation pools only (--eval-pool val), frozen VLC folds 0-2, seed 0.
# The grid is pre-declared in docs/results_log.md ("Stage 4 exploratory grid").
# Writes RUN/stage4/explore/<config>/f<k>_s0/<readout>/val_predictions.npz
# Usage: scripts/stage4/run_explore_gpu.sh [PAR]
cd "$(dirname "$0")/../.."
PAR=${1:-8}
PY=${PY:-python}
RUN=data/processed_v2/s2_vlc_e7bafeb6
PUR=data/processed_v2/purdue4_s4
CES=data/processed_v2/cesnet_quic22_xs_200k.npz
AV="--avail no_flags_payload"
{
  for k in 0 1 2; do
    for m in jepa mae contrastive random jepa_vicreg; do echo "supcon_$m $k --method $m --steps 3000 --readout supcon"; done
    for m in contrastive random jepa_vicreg; do echo "std3k_$m $k --method $m --steps 3000"; done
    for m in jepa mae; do echo "steps_${m}_3000 $k --method $m --steps 3000"; done
  done
  for k in 0 1 2; do
    for m in jepa mae; do echo "steps_${m}_10000 $k --method $m --steps 10000"; done
    echo "lam_jepa_0.02_10000 $k --method jepa --steps 10000 --lam 0.02"
    echo "lam_jepa_0.1_10000 $k --method jepa --steps 10000 --lam 0.1"
    echo "vicreg_10000 $k --method jepa_vicreg --steps 10000"
    for m in jepa mae; do
      echo "scale_${m}_self $k --method $m --steps 10000 $AV --pretrain-src self"
      echo "scale_${m}_purdue $k --method $m --steps 10000 $AV --pretrain-src $PUR"
      echo "scale_${m}_purdue_cesnet $k --method $m --steps 10000 $AV --pretrain-src $PUR,$CES"
    done
  done
  for k in 0 1 2; do for m in jepa mae; do echo "steps_${m}_30000 $k --method $m --steps 30000"; done; done
} | xargs -P "$PAR" -L 1 bash -c '
    cfg=$0; k=$1; shift 2; out='"$RUN"'/stage4/explore/$cfg/f${k}_s0
    [ -f $out/results.json ] && exit 0
    case "$*" in *cesnet*) while [ ! -f '"$CES"' ]; do sleep 120; done ;; esac
    mkdir -p $out
    PYTHONPATH=src '"$PY"' -u -m netjepa.scripts.train_flow --run-dir '"$RUN"' --fold $k --seed 0 --eval-pool val \
      --out $out --device cuda "$@" > $out/stdout.txt 2>&1 || echo "FAILED $cfg $k"'
echo done
