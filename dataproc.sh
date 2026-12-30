#!/usr/bin/env bash
# The Spark steps on a Google Cloud Dataproc cluster: the way to scale out past one machine.
# Not run yet: the full data was run on one Kaggle machine instead (see the README). Kept so the same steps can
# run on a cluster unchanged.
#
#   PROJECT=my-project BUCKET=my-bucket ./dataproc.sh create   a cluster that deletes itself (4 h at most, 30 min idle)
#   ./dataproc.sh upload    the code; the parquet from prepare.py must already be in gs://BUCKET/work/matrices
#   ./dataproc.sh run       reduce, fit, submit; the submission lands in gs://BUCKET/work/submission.csv.gz
#   ./dataproc.sh delete    the cluster, now
#
# prepare.py reads HDF5, which needs a local disk, so it runs on one machine first:
#   python pipeline/prepare.py --raw data/raw_data --out work/full/matrices && gcloud storage cp -r work/full/matrices gs://BUCKET/work/
set -euo pipefail
cd "$(dirname "$0")"
: "${PROJECT:?set PROJECT to your Google Cloud project}"
: "${BUCKET:?set BUCKET to a bucket you own, without gs://}"
REGION=${REGION:-us-central1}
CLUSTER=${CLUSTER:-msci}
WORKERS=${WORKERS:-2}
SPOT=${SPOT:-0}            # extra spot workers: cheaper, can be taken back by Google, Spark redoes their tasks
W=gs://$BUCKET/work
submit() {
  gcloud dataproc jobs submit pyspark "gs://$BUCKET/code/$1" --cluster="$CLUSTER" --region="$REGION" --project="$PROJECT" \
    --py-files="gs://$BUCKET/code/common.py" --properties=spark.driver.memory=12g,spark.driver.maxResultSize=4g -- "${@:2}"
}

case "${1:-}" in
create)
  gcloud dataproc clusters create "$CLUSTER" --region="$REGION" --project="$PROJECT" --image-version=2.2-debian12 \
    --master-machine-type=e2-standard-8 --worker-machine-type=e2-standard-8 --num-workers="$WORKERS" \
    --num-secondary-workers="$SPOT" --secondary-worker-type=spot \
    --master-boot-disk-size=100 --worker-boot-disk-size=200 --max-age=4h --max-idle=30m --labels=app=msci
  ;;
upload) gcloud storage cp pipeline/*.py "gs://$BUCKET/code/" ;;
run)
  submit reduce.py --work "$W" --k-in "${K_IN:-128}" --k-out "${K_OUT:-64}"
  submit fit.py --work "$W"
  submit submit.py --work "$W" --out "$W/submission.csv.gz"
  gcloud storage cat "$W/model/fit.json" | head -c 2000
  ;;
delete) gcloud dataproc clusters delete "$CLUSTER" --region="$REGION" --project="$PROJECT" --quiet ;;
*) sed -n 2,13p "$0"; exit 1 ;;
esac
