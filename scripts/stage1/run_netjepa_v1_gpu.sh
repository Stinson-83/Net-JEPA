#!/bin/bash
# Net-JEPA v1 runs on a CUDA machine: frozen v2 folds 0-2 x model seeds 0-2, original config
# (150 + 120 epochs), --device cuda. Three runs share the GPU at a time per variant.
# Usage: scripts/stage1/run_netjepa_v1_gpu.sh [RUN_DIR] [VARIANT]
#   RUN_DIR  default data/processed_v2/s1_vlc_c94b4861
#   VARIANT  p   (default): context input S, H, P (+ burst)  -> RUN_DIR/stage1/netjepa_v1
#            noP          : P left out (no host features)    -> RUN_DIR/stage1/netjepa_v1_noP
#            both         : both variants at once (6 runs share the GPU)
cd "$(dirname "$0")/../.."
RUN=${1:-data/processed_v2/s1_vlc_c94b4861}
VARIANT=${2:-p}
PY=${PY:-python}
launch() {   # $1 = output name, $2 = extra flags
  OUT=$RUN/stage1/$1
  for s in 0 1 2; do
    ( for k in 0 1 2; do
        mkdir -p $OUT/f${k}_s${s}
        PYTHONPATH=src $PY -u -m netjepa.scripts.train_v2 --run-dir $RUN --seed $k --model-seed $s \
          --ckpt-dir $OUT/f${k}_s${s} --device cuda --num-workers 2 $2 > $OUT/f${k}_s${s}/log.txt 2>&1
      done ) &
  done
}
case $VARIANT in
  p)    launch netjepa_v1 "" ;;
  noP)  launch netjepa_v1_noP "--no-host-context" ;;
  both) launch netjepa_v1 ""; launch netjepa_v1_noP "--no-host-context" ;;
  *)    echo "unknown variant $VARIANT"; exit 1 ;;
esac
wait
