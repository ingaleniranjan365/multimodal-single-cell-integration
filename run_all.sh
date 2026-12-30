#!/usr/bin/env bash
# The whole Spark pipeline, on the stand-in data or on the competition's files.
#
#   ./run_all.sh sample                  makes the stand-in data, runs every step on it and scores the result (minutes)
#   ./run_all.sh full [DATA] [WORK]      the competition's files from DATA (default data/raw_data), working in WORK
#   ./run_all.sh standard                the standard solution notebook on the stand-in, scored the same way
#
# Settings, all optional: K_IN=128 K_OUT=64 SPARK_MASTER=local[*] DRIVER_MEMORY=3g WORKERS=0 (prepare's processes)
# SUBMISSION=WORK/submission.csv.gz (a name without .gz writes a plain CSV) WHERE="this machine" (for the summary)
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD/pipeline"
PY=${PY:-python3}
export PYSPARK_PYTHON=${PYSPARK_PYTHON:-$(command -v "$PY")} PYSPARK_DRIVER_PYTHON=${PYSPARK_DRIVER_PYTHON:-$(command -v "$PY")}
K_IN=${K_IN:-128}
K_OUT=${K_OUT:-64}

case "${1:-sample}" in
sample)
  DATA=data/sample; WORK=${WORK:-work/sample}
  $PY pipeline/make_sample.py --out $DATA
  ;;
full)
  DATA=${2:-data/raw_data}; WORK=${3:-work/full}
  for f in metadata.csv evaluation_ids.csv train_cite_inputs.h5 train_cite_targets.h5 test_cite_inputs.h5 \
           train_multi_inputs.h5 train_multi_targets.h5 test_multi_inputs.h5; do
    [ -f "$DATA/$f" ] || { echo "missing $DATA/$f: download the competition's files first"; exit 1; }
  done
  ;;
standard)
  [ -f data/sample/evaluation_ids.csv ] || $PY pipeline/make_sample.py --out data/sample
  mkdir -p work/sample/standard
  $PY notebooks/build.py notebooks/standard_solution.py notebooks/standard-solution.ipynb
  MSCI_DATA="$PWD/data/sample" MSCI_OUT="$PWD/work/sample/standard" $PY -m jupyter nbconvert --to notebook --execute \
    --ExecutePreprocessor.timeout=3600 --output-dir work/sample/standard --output executed.ipynb notebooks/standard-solution.ipynb
  $PY pipeline/score_submission.py --data data/sample --submission work/sample/standard/submission.csv
  exit
  ;;
*) sed -n 2,9p "$0"; exit 1 ;;
esac

SUBMISSION=${SUBMISSION:-$WORK/submission.csv.gz}
rm -rf "$WORK/matrices" "$WORK/reduced" "$WORK/model"
$PY pipeline/prepare.py --raw "$DATA" --out "$WORK/matrices" --workers "${WORKERS:-0}"
$PY pipeline/reduce.py --work "$WORK" --k-in "$K_IN" --k-out "$K_OUT"
$PY pipeline/fit.py --work "$WORK"
$PY pipeline/submit.py --work "$WORK" --out "$SUBMISSION"
echo
$PY pipeline/report.py --work "$WORK" --where "${WHERE:-this machine}"
if [ "${1:-sample}" = sample ]; then
  $PY pipeline/score_submission.py --data "$DATA" --submission "$SUBMISSION"
fi
