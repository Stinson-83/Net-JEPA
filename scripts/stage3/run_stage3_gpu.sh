#!/bin/bash
# Stage 3 on a CUDA machine: methods x frozen folds 0-2 x seeds 0-2, PAR runs at a time on one GPU.
# Usage: scripts/stage3/run_stage3_gpu.sh [RUN_DIR] [PAR]
#   writes RUN_DIR/stage3/<method>/f<k>_s<s>/{knn,finetune}/test_predictions.npz, results.json, log.txt
cd "$(dirname "$0")/../.."
RUN=${1:-data/processed_v2/s2_vlc_e7bafeb6}
PAR=${2:-6}
PY=${PY:-python}
for m in jepa mae contrastive random jepa_vicreg; do for k in 0 1 2; do for s in 0 1 2; do
  echo "$m $k $s"; done; done; done | xargs -P "$PAR" -L 1 bash -c '
    m=$0; k=$1; s=$2; out='"$RUN"'/stage3/$m/f${k}_s${s}
    [ -f $out/results.json ] && exit 0
    mkdir -p $out
    PYTHONPATH=src '"$PY"' -u -m netjepa.scripts.train_flow --run-dir '"$RUN"' --fold $k --seed $s --method $m \
      --out $out --device cuda > $out/stdout.txt 2>&1 || echo "FAILED $m $k $s"'
echo done
