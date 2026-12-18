#!/bin/bash
# Stage 4 item D on a CUDA machine (exploratory, Purdue not pooled). Feature availability
# 'no_flags_payload' everywhere (TCP flags and payload-derived fields masked, both sources).
#   within-Purdue: Stage 3 methods x Purdue folds 0-2 x seeds 0-2 on RUN_P (each run also
#                  kNN / fine-tune-predicts every VLC app flow: Purdue -> VLC cross-source)
#   VLC -> Purdue: Net-JEPA on the frozen VLC folds 0-2, seed 0, with the masked features
#   v1 without P:  VLC folds 0-2 (cross-eval Purdue) and Purdue folds 0-2 (cross-eval VLC), seed 0
# Usage: scripts/stage4/run_purdue_gpu.sh [PAR]
cd "$(dirname "$0")/../.."
PAR=${1:-6}
PY=${PY:-python}
RUN_P=data/processed_v2/purdue4_s4
RUN_V=data/processed_v2/s2_vlc_e7bafeb6
AV="--avail no_flags_payload"
{
  for m in jepa mae contrastive random jepa_vicreg; do for k in 0 1 2; do for s in 0 1 2; do
    echo "flow $RUN_P $RUN_P/stage4/purdue/$m/f${k}_s${s} $m $k $s $RUN_V"; done; done; done
  for k in 0 1 2; do echo "flow $RUN_V $RUN_V/stage4/vlc_avail/jepa/f${k}_s0 jepa $k 0 $RUN_P"; done
  for k in 0 1 2; do echo "v1 $RUN_V $RUN_V/stage4/vlc_avail/netjepa_v1_noP/f${k}_s0 - $k 0 $RUN_P"; done
  for k in 0 1 2; do echo "v1 $RUN_P $RUN_P/stage4/purdue/netjepa_v1_noP/f${k}_s0 - $k 0 $RUN_V"; done
} | xargs -P "$PAR" -L 1 bash -c '
    kind=$0; run=$1; out=$2; m=$3; k=$4; s=$5; cross=$6
    [ -f $out/results.json ] && exit 0
    mkdir -p $out
    if [ $kind = flow ]; then
      PYTHONPATH=src '"$PY"' -u -m netjepa.scripts.train_flow --run-dir $run --fold $k --seed $s --method $m \
        --out $out --device cuda '"$AV"' --cross-eval $cross > $out/stdout.txt 2>&1 || echo "FAILED $out"
    else
      PYTHONPATH=src '"$PY"' -u -m netjepa.scripts.train_v2 --run-dir $run --seed $k --model-seed $s \
        --ckpt-dir $out --device cuda --num-workers 2 --no-host-context '"$AV"' --cross-eval $cross \
        > $out/log.txt 2>&1 || echo "FAILED $out"
    fi'
echo done
