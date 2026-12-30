#!/usr/bin/env bash
# The whole pipeline on a Google Cloud cluster, for the full 90 GB.
#
# A laptop can do it, but the SVD over 228,942 columns is the slow part and wants cores. Four workers
# of 8 cores finish the lot in about an hour, which is roughly $2 of machine time plus storage.
#
#   ./dataproc.sh create     the cluster (delete it when the run is done, it costs by the minute)
#   ./dataproc.sh upload     the HDF5 files and this code to your bucket
#   ./dataproc.sh run        prepare, reduce, train, predict
#   ./dataproc.sh delete     the cluster
set -euo pipefail
cd "$(dirname "$0")"
: "${PROJECT:?set PROJECT to your Google Cloud project}"
: "${BUCKET:?set BUCKET to a bucket you own, without gs://}"
REGION=${REGION:-asia-south1}
CLUSTER=${CLUSTER:-msci}
WORKERS=${WORKERS:-4}
SUBMIT="gcloud dataproc jobs submit pyspark --cluster=$CLUSTER --region=$REGION --project=$PROJECT --py-files=gs://$BUCKET/code/common.py"

case "${1:-}" in
create)
  gcloud dataproc clusters create "$CLUSTER" --region="$REGION" --project="$PROJECT" \
    --master-machine-type=n2-standard-4 --worker-machine-type=n2-standard-8 --num-workers="$WORKERS" \
    --image-version=2.2-debian12 --max-idle=30m \
    --metadata='PIP_PACKAGES=h5py hdf5plugin' \
    --initialization-actions=gs://goog-dataproc-initialization-actions-"$REGION"/python/pip-install.sh
  ;;
upload)
  gsutil -m cp pipeline/*.py "gs://$BUCKET/code/"
  gsutil -m cp data/raw_data/*.h5 "gs://$BUCKET/data/"   # about 90 GB, so do this once
  ;;
run)
  D=gs://$BUCKET/data; W=gs://$BUCKET/work
  $SUBMIT "gs://$BUCKET/code/prepare.py" -- --train-inputs "$D/train_multi_inputs.h5" \
     --train-targets "$D/train_multi_targets.h5" --test-inputs "$D/test_multi_inputs.h5" --out "$W/matrices"
  $SUBMIT "gs://$BUCKET/code/reduce.py" -- --data "$W/matrices" --out "$W/reduced" --k-in "${K_IN:-128}" --k-out "${K_OUT:-64}"
  $SUBMIT "gs://$BUCKET/code/train.py" -- --reduced "$W/reduced" --out "$W/model"
  $SUBMIT "gs://$BUCKET/code/predict.py" -- --reduced "$W/reduced" --model "$W/model" --out "$W/model"
  gsutil cat "$W/model/score.json"
  ;;
delete) gcloud dataproc clusters delete "$CLUSTER" --region="$REGION" --project="$PROJECT" --quiet ;;
*) sed -n 2,9p "$0"; exit 1 ;;
esac
