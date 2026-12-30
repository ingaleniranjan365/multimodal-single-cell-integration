#!/usr/bin/env bash
# Every step, on the stand-in data or on the competition's own files.
#
#   ./run_all.sh sample     builds a small stand-in and runs the whole pipeline on it (a few minutes)
#   ./run_all.sh full       the real files, from data/raw_data/
#   ./run_all.sh dataproc   the same on a Google Cloud cluster: see dataproc.sh
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH=pipeline
PY=${PY:-python3}
K_IN=${K_IN:-128}
K_OUT=${K_OUT:-64}

case "${1:-sample}" in
sample)
  DATA=data/sample; WORK=${WORK:-work/sample}
  $PY pipeline/make_sample.py --out $DATA "${@:2}"
  ;;
full)
  DATA=data/raw_data; WORK=${WORK:-work/full}
  for f in train_multi_inputs train_multi_targets test_multi_inputs; do
    [ -f "$DATA/$f.h5" ] || { echo "missing $DATA/$f.h5 — download it from the competition first"; exit 1; }
  done
  ;;
dataproc) sed -n 2,8p dataproc.sh; exit 0 ;;
*) sed -n 2,6p "$0"; exit 1 ;;
esac

rm -rf "$WORK"
$PY pipeline/prepare.py --train-inputs $DATA/train_multi_inputs.h5 \
    --train-targets $DATA/train_multi_targets.h5 --test-inputs $DATA/test_multi_inputs.h5 \
    --out "$WORK/matrices"
$PY pipeline/reduce.py --data "$WORK/matrices" --out "$WORK/reduced" --k-in $K_IN --k-out $K_OUT
$PY pipeline/train.py --reduced "$WORK/reduced" --out "$WORK/model"
$PY pipeline/predict.py --reduced "$WORK/reduced" --model "$WORK/model" --out "$WORK/model"
echo
cat "$WORK/model/score.json"
