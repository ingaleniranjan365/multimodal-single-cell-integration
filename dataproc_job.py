"""The whole pipeline as one job on a Dataproc cluster's master, started by dataproc.sh. Once it runs, it needs
nothing from the machine that started it.

    dataproc_job.py gs://BUCKET/msci/RUN PARTS "where it ran"

1. A virtualenv for prepare.py and the Kaggle command, so the cluster's own Python stays as it is, then every one of
   the competition's files from Kaggle onto the master's disk, as one zip: the files a Kaggle notebook sees, so no
   file name is written here (prepare.py finds the extra test files itself). The Kaggle credentials are copied from
   RUN/kaggle and deleted there at once; the copy on the master is deleted after the download, and the master goes
   with the cluster.
2. prepare.py on the master: it reads HDF5, which needs a local disk. Its parquet goes to RUN/work/matrices.
3. reduce.py, fit.py and submit.py with spark-submit, as on one machine; here Spark spreads them over the workers.
4. report.py, then RUN/summary.txt and RUN/results.json, which dataproc.sh get fetches.
"""
import glob
import os
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile

RUN, PARTS, WHERE = sys.argv[1:4]
W = f"{RUN}/work"
HERE = "/tmp/msci"                                     # on the master's disk
CODE, RAW, LOCAL, VENV = f"{HERE}/code", f"{HERE}/raw", f"{HERE}/work", f"{HERE}/venv"
T0 = time.time()
# This job is itself a PySpark job: the spark-submit below has to start a Spark of its own, not join this one's.
ENV = {k: v for k, v in os.environ.items() if not k.startswith("PYSPARK_GATEWAY")}


def sh(*cmd, **extra):
    print(f"[{time.time() - T0:6.0f}s] {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True, env={**ENV, **extra})


def gcs(*args):
    sh("gcloud", "storage", *args)


for d in (CODE, RAW, LOCAL):
    os.makedirs(d, exist_ok=True)
gcs("cp", f"{RUN}/code/pipeline/*.py", CODE)
sh(sys.executable, "-m", "venv", VENV)
sh(f"{VENV}/bin/pip", "install", "-q", "--disable-pip-version-check",
   "numpy", "pyarrow", "h5py", "hdf5plugin", "kaggle==2.2.6")

# 1. the competition's files
key = tempfile.mkdtemp()                               # a folder only this user can read
try:
    gcs("cp", f"{RUN}/kaggle/*", key)
finally:
    gcs("rm", "-r", f"{RUN}/kaggle")
try:
    name = os.listdir(key)[0]                          # kaggle.json, or access_token for the newer kind
    os.chmod(f"{key}/{name}", 0o600)                   # the Kaggle command warns about a key others could read
    auth = {"KAGGLE_CONFIG_DIR": key} if name == "kaggle.json" else {"KAGGLE_API_TOKEN": f"{key}/{name}"}
    sh(f"{VENV}/bin/kaggle", "competitions", "download", "open-problems-multimodal", "-p", RAW, "-q", **auth)
finally:
    shutil.rmtree(key)
for z in glob.glob(f"{RAW}/*.zip"):                    # all the files in one zip, about 29 GB
    print(f"[{time.time() - T0:6.0f}s] unzip {z}", flush=True)
    with zipfile.ZipFile(z) as archive:
        archive.extractall(RAW)
    os.remove(z)

# 2. prepare.py here, its parquet into the bucket
ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
workers = max(1, min(os.cpu_count() - 1, int(ram // 8)))   # as on Kaggle: a process for each 8 GB, a core kept free
sh(f"{VENV}/bin/python", f"{CODE}/prepare.py", "--raw", RAW, "--out", f"{LOCAL}/matrices", "--workers", str(workers))
gcs("cp", "-r", f"{LOCAL}/matrices", f"{W}/")

# 3. the Spark steps, spread over the workers
for step, *args in (("reduce.py", "--k-in", "128", "--k-out", "64", "--parts", PARTS),
                    ("fit.py",),
                    ("submit.py", "--out", f"{W}/submission.csv.gz")):
    sh("spark-submit", "--py-files", f"{CODE}/common.py", f"{CODE}/{step}", "--work", W, *args)

# 4. the summary, from the small files the steps wrote
for f in ("reduced/reduce.json", "model/fit.json", "model/submit.json"):
    os.makedirs(os.path.dirname(f"{LOCAL}/{f}"), exist_ok=True)
    gcs("cp", f"{W}/{f}", f"{LOCAL}/{f}")
sh(sys.executable, f"{CODE}/report.py", "--work", LOCAL, "--where", WHERE)
with open(f"{LOCAL}/summary.txt", "a") as s:
    s.write(f"the whole job, the download from Kaggle included: {time.time() - T0:,.0f} s\n")
gcs("cp", f"{LOCAL}/summary.txt", f"{LOCAL}/results.json", f"{RUN}/")
