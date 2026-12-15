#!/bin/bash
# Stage 1: the v1 Net-JEPA model (original config src/netjepa/configs/v2_model_adapter.yaml) through
# the v2 adapter, frozen v2 folds 0-2 x model seeds 0-2. CPU, no DataLoader workers (MPS fails in
# phase 2b; worker spawning on macOS cost ~40% of the time). One process per model seed.
cd "$(dirname "$0")/../.."
RUN=data/processed_v2/s1_vlc_c94b4861
OUT=$RUN/stage1/netjepa_v1
for s in 0 1 2; do
  ( for k in 0 1 2; do
      mkdir -p $OUT/f${k}_s${s}
      PYTHONPATH=src .venv/bin/python -u -m netjepa.scripts.train_v2 --run-dir $RUN --seed $k --model-seed $s \
        --ckpt-dir $OUT/f${k}_s${s} --device cpu --num-workers 0 --threads 3 > $OUT/f${k}_s${s}/log.txt 2>&1
    done ) &
done
wait
