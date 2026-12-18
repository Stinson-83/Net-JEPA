#!/bin/bash
# Robustness check runs on a CUDA machine: Net-JEPA and random init, split seeds 1-4 (seed 0 = the
# frozen folds, already trained in Stage 3), folds 0-2, model seed 0, PAR at a time.
# Usage: scripts/stage4/run_robust_gpu.sh [PAR]
cd "$(dirname "$0")/../.."
PAR=${1:-6}
PY=${PY:-python}
for r in 1 2 3 4; do for m in jepa random; do for k in 0 1 2; do echo "$r $m $k"; done; done; done |
  xargs -P "$PAR" -L 1 bash -c '
    r=$0; m=$1; k=$2; run=data/processed_v2/s4_robust_seed$r; out=$run/stage3/$m/f${k}_s0
    [ -f $out/results.json ] && exit 0
    mkdir -p $out
    PYTHONPATH=src '"$PY"' -u -m netjepa.scripts.train_flow --run-dir $run --fold $k --seed 0 --method $m \
      --out $out --device cuda > $out/stdout.txt 2>&1 || echo "FAILED $r $m $k"'
echo done
