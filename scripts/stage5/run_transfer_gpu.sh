#!/bin/bash
# Stage 5 cross-source transfer (exploratory; design pre-declared in docs/results_log.md).
# Binary task video_conferencing vs other on the derived runs s5_vlc_vcbin / s5_purdue_vcbin, fold 0
# of the source, every labelled flow of the target; availability 'no_flags_payload'; seeds 0-2.
#   flow methods: jepa mae contrastive random (Stage 3 recipe, 3000 steps) and the mechanism arms
#                 jepa_deg / mae_deg (v1 degradation on the context view, --degrade)
#   v1 without P: train_v2 with its own recipe
# Usage: scripts/stage5/run_transfer_gpu.sh [PAR]
cd "$(dirname "$0")/../.."
PAR=${1:-6}
PY=${PY:-python}
V=data/processed_v2/s5_vlc_vcbin
P=data/processed_v2/s5_purdue_vcbin
AV="--avail no_flags_payload"
{
  for s in 0 1 2; do
    for pair in "$V $P vlc_to_purdue" "$P $V purdue_to_vlc"; do set -- $pair
      for m in jepa mae contrastive random jepa_deg mae_deg; do echo "flow $1 $2 $3 $m $s"; done
      echo "v1 $1 $2 $3 netjepa_v1_noP $s"
    done
  done
} | xargs -P "$PAR" -L 1 bash -c '
    kind=$0; run=$1; cross=$2; dir=$3; m=$4; s=$5
    out=$run/stage5/transfer/$m/s$s
    [ -f $out/results.json ] && exit 0
    mkdir -p $out
    if [ $kind = flow ]; then
      case $m in *_deg) base=${m%_deg}; extra=--degrade;; *) base=$m; extra=;; esac
      PYTHONPATH=src '"$PY"' -u -m netjepa.scripts.train_flow --run-dir $run --fold 0 --seed $s --method $base \
        $extra --out $out --device cuda '"$AV"' --cross-eval $cross > $out/stdout.txt 2>&1 || echo "FAILED $out"
    else
      PYTHONPATH=src '"$PY"' -u -m netjepa.scripts.train_v2 --run-dir $run --seed 0 --model-seed $s \
        --ckpt-dir $out --device cuda --num-workers 2 --no-host-context '"$AV"' --cross-eval $cross \
        > $out/log.txt 2>&1 || echo "FAILED $out"
    fi'
echo done
