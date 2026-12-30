#!/usr/bin/env bash
# The whole pipeline on a Google Cloud Dataproc cluster: the competition's files from Kaggle, prepare.py on the
# cluster's master, and the Spark steps spread over its workers. The way to scale out past one machine.
#
#   PROJECT=my-project BUCKET=my-bucket ./dataproc.sh start   the cost check, the cluster, and the run as one job
#   ./dataproc.sh watch    the job's output as it runs; Ctrl-C stops the watching, not the job
#   ./dataproc.sh get      the results into work/dataproc/RUN, then deletes the cluster
#   ./dataproc.sh kaggle   sends the submission to Kaggle as a late submission, with your own kaggle command
#   ./dataproc.sh stop     deletes the cluster now, and the job with it
#
# After start, nothing is needed from this machine: dataproc_job.py runs every step on the cluster. The cluster
# deletes itself 30 minutes after its last job and 4 hours after it was made, whatever happens here.
#
# The cost: a master and WORKERS (2) workers, e2-highmem-4 (4 vCPUs, 32 GB), with Dataproc's fee, disks and
# addresses, about $0.73 an hour. start refuses if 4 hours of it would pass MAX_USD ($4). LEDGER=path/to/ledger.py
# (a ledger with check, book and settle) is checked and booked before the cluster, and settled by get or stop.
# Prices for us-central1, December 2026: https://cloud.google.com/products/compute/pricing/general-purpose
# and https://cloud.google.com/dataproc/pricing
#
# The Kaggle credentials (KAGGLE_FILE: ~/.kaggle/kaggle.json or ~/.kaggle/access_token) go into the bucket for the
# download, and the job deletes them there as soon as it has read them. The competition's rules must be accepted.
set -euo pipefail
cd "$(dirname "$0")"
export PATH="$HOME/google-cloud-sdk/bin:$PATH"
REGION=${REGION:-us-central1}
WORKERS=${WORKERS:-2}
MAX_USD=${MAX_USD:-4}
MACHINE=e2-highmem-4                  # 4 vCPUs, 32 GB: the executor sizes below are for it
STATE=work/dataproc/last-run          # the latest run: its name, project, bucket, region, and when it was made
# An hour: $0.1808 for each machine, $0.01 a vCPU to Dataproc, $0.005 for each address, disks at $0.10 a GB a month
USD_PER_H=$(awk -v n=$((WORKERS + 1)) -v gb=$((200 + 100 * WORKERS)) \
  'BEGIN { printf "%.3f", n * (0.1808 + 4 * 0.01 + 0.005) + gb * 0.10 / 730 }')
WORST=$(awk -v h="$USD_PER_H" 'BEGIN { printf "%.2f", h * 4.1 }')   # 4 hours, and a few minutes to delete it

load() {
  [ -f "$STATE" ] || { echo "no run was started from this folder"; exit 1; }
  read -r RUN PROJECT BUCKET REGION MADE < "$STATE"
  G=gs://$BUCKET/msci/$RUN
}
settle() {   # the ledger gets the minutes since the cluster was made, at most its 4 hours
  [ -n "${LEDGER:-}" ] || return 0
  local m=$(( ($(date +%s) - MADE) / 60 + 5 ))
  [ "$m" -le 246 ] || m=246
  python3 "$LEDGER" settle "$RUN" "${1:-$m}"
}
forget_key() { gcloud storage rm -r "$G/kaggle" 2> /dev/null || true; }   # the job does it; this is for when it couldn't

case "${1:-}" in
start)
  : "${PROJECT:?set PROJECT to your Google Cloud project}"
  : "${BUCKET:?set BUCKET to a bucket of that project, without gs://}"
  KAGGLE_FILE=${KAGGLE_FILE:-$HOME/.kaggle/kaggle.json}
  [ -f "$KAGGLE_FILE" ] || KAGGLE_FILE=$HOME/.kaggle/access_token     # the newer kind of Kaggle credentials
  [ -f "$KAGGLE_FILE" ] || { echo "no Kaggle credentials in ~/.kaggle: set KAGGLE_FILE"; exit 1; }
  [ -n "$(gcloud services list --enabled --project "$PROJECT" --filter=config.name=dataproc.googleapis.com \
    --format='value(config.name)')" ] || { echo "the Dataproc API is off. Turning it on is free:"
    echo "  gcloud services enable dataproc.googleapis.com --project $PROJECT"; exit 1; }
  POLICY=$(gcloud storage buckets get-iam-policy "gs://$BUCKET" --format=json)   # stops here if there's no such bucket
  ! grep -q -e allUsers -e allAuthenticatedUsers <<< "$POLICY" \
    || { echo "refused: anyone can read gs://$BUCKET, and the Kaggle credentials pass through it"; exit 1; }
  [ -z "$(gcloud dataproc clusters list --region "$REGION" --project "$PROJECT" --filter=labels.app=msci \
    --format='value(clusterName)')" ] || { echo "an msci cluster is up already: ./dataproc.sh stop"; exit 1; }
  echo "worst case: \$$WORST, that is \$$USD_PER_H an hour for 4 hours"
  awk -v w="$WORST" -v m="$MAX_USD" 'BEGIN { exit !(w <= m) }' || { echo "refused: that's more than MAX_USD=\$$MAX_USD"; exit 1; }
  RUN=msci-$(date +%Y%m%d-%H%M)
  if [ -n "${LEDGER:-}" ]; then
    python3 "$LEDGER" check "$WORST" || { echo "refused by the ledger"; exit 1; }
    python3 "$LEDGER" book "$RUN" "dataproc-$((WORKERS + 1))x$MACHINE" "$USD_PER_H" 4.1 > /dev/null
  fi
  mkdir -p work/dataproc
  echo "$RUN $PROJECT $BUCKET $REGION $(date +%s)" > "$STATE"
  load
  # One executor on each worker: 14 GB of Java heap holds its share of the cached blocks (the Multiome inputs are
  # about 11 GB in all), and 5 GB more is for the four Python processes that multiply them.
  # Public addresses, because the master installs its packages from PyPI and downloads from Kaggle; since image 2.2
  # the machines get none by default, so no internet. Keep the network's firewall closed to the internet (the default
  # network lets anyone try SSH): gcloud compute firewall-rules update default-allow-ssh --source-ranges=35.235.240.0/20
  gcloud dataproc clusters create "$RUN" --region "$REGION" --project "$PROJECT" --image-version 2.2-debian12 \
    --master-machine-type "$MACHINE" --worker-machine-type "$MACHINE" --num-workers "$WORKERS" \
    --master-boot-disk-type pd-balanced --master-boot-disk-size 200 \
    --worker-boot-disk-type pd-balanced --worker-boot-disk-size 100 \
    --public-ip-address --max-age 4h --max-idle 30m --labels app=msci \
    --properties "spark:spark.executor.instances=$WORKERS,spark:spark.executor.cores=4,spark:spark.executor.memory=14g,\
spark:spark.executor.memoryOverhead=5g,spark:spark.memory.fraction=0.75,spark:spark.dynamicAllocation.enabled=false,\
spark:spark.driver.memory=12g,spark:spark.driver.maxResultSize=4g" || { settle 0; exit 1; }
  gcloud storage cp pipeline/*.py "$G/code/pipeline/"
  gcloud storage cp "$KAGGLE_FILE" "$G/kaggle/"
  gcloud dataproc jobs submit pyspark dataproc_job.py --id "$RUN" --cluster "$RUN" --region "$REGION" \
    --project "$PROJECT" --async -- "$G" $((WORKERS * 8)) "Dataproc, a master and $WORKERS workers, $MACHINE" \
    || { forget_key; exit 1; }
  echo "It runs on Google Cloud now, for about two and a half hours. Next: ./dataproc.sh watch, then ./dataproc.sh get"
  ;;
watch) load; gcloud dataproc jobs wait "$RUN" --region "$REGION" --project "$PROJECT" ;;
get)
  load
  mkdir -p "work/dataproc/$RUN"
  gcloud storage cp "$G/summary.txt" "$G/results.json" "work/dataproc/$RUN/" 2> /dev/null || {
    echo "no results yet. The job is $(gcloud dataproc jobs describe "$RUN" --region "$REGION" --project "$PROJECT" \
      --format='value(status.state)' 2> /dev/null || echo gone); ./dataproc.sh watch shows its output"; exit 1; }
  cat "work/dataproc/$RUN/summary.txt"
  echo "on one Kaggle machine (4 cores, 34 GB), commit 6a090cb: 0.8079 on the held-out day, 0.7497 private, 0.8030 public"
  gcloud dataproc clusters delete "$RUN" --region "$REGION" --project "$PROJECT" --quiet 2> /dev/null || true
  forget_key
  settle
  ;;
kaggle)
  load
  command -v kaggle > /dev/null || { echo "this needs the kaggle command: pip install kaggle"; exit 1; }
  mkdir -p "work/dataproc/$RUN"
  gcloud storage cp "$G/work/submission.csv.gz" "work/dataproc/$RUN/"
  kaggle competitions submit open-problems-multimodal -f "work/dataproc/$RUN/submission.csv.gz" \
    -m "Spark pipeline on Dataproc, $RUN"
  echo "the scores come in a few minutes: kaggle competitions submissions open-problems-multimodal"
  ;;
stop)
  load
  gcloud dataproc clusters delete "$RUN" --region "$REGION" --project "$PROJECT" --quiet || echo "no cluster to delete (it deletes itself 30 minutes after its last job)"
  forget_key
  settle
  ;;
*) sed -n 2,21p "$0"; exit 1 ;;
esac
