#!/bin/bash
# Stage 1 on a CUDA machine: the same 9 runs as run_netjepa_v1.sh (frozen v2 folds 0-2 x model
# seeds 0-2, original config, 150 + 120 epochs), on --device cuda. Three runs share the GPU at a time.
# Usage: scripts/stage1/run_netjepa_v1_gpu.sh [RUN_DIR]   (default data/processed_v2/s1_vlc_c94b4861)
cd "$(dirname "$0")/../.."
RUN=${1:-data/processed_v2/s1_vlc_c94b4861}
OUT=$RUN/stage1/netjepa_v1
PY=${PY:-python}
for s in 0 1 2; do
  ( for k in 0 1 2; do
      mkdir -p $OUT/f${k}_s${s}
      PYTHONPATH=src $PY -u -m netjepa.scripts.train_v2 --run-dir $RUN --seed $k --model-seed $s \
        --ckpt-dir $OUT/f${k}_s${s} --device cuda --num-workers 2 > $OUT/f${k}_s${s}/log.txt 2>&1
    done ) &
done
wait
