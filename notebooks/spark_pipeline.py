# %% [markdown]
# # The Spark pipeline, on one Kaggle machine
#
# The same code as [ingaleniranjan365/multimodal-single-cell-integration](https://github.com/ingaleniranjan365/multimodal-single-cell-integration),
# run with Spark in local mode on the full data of the
# [Open Problems – Multimodal Single-Cell Integration](https://www.kaggle.com/competitions/open-problems-multimodal)
# competition, which Kaggle mounts read-only. Local mode runs Spark's driver and executors in one process, using
# every core of this machine. On a cluster the same steps run unchanged.
#
# It needs **Internet on** (notebook settings), to install PySpark and to fetch the code.
#
# 1. Check the machine: cores, memory, disk and Java (Spark runs on the JVM).
# 2. Install PySpark and the HDF5 reader.
# 3. Fetch the pipeline's code.
# 4. Run it: HDF5 to sparse parquet, Spark's truncated SVD, one ridge fit for all targets, the submission file.
# 5. Show the results. `submission.csv` and `spark-results.json` are in this notebook's output.
#
# The split (the latest training day of each task held out) and the score (the competition's per-cell Pearson
# correlation) are the same as in the standard solution notebook, so the two can be compared.
# The data is the competition's, under CC BY 4.0.

# %%
import glob
import json
import os
import shutil
import subprocess
import time

T0 = time.time()


def sh(cmd, check=True):
    print(f"$ {cmd}", flush=True)
    r = subprocess.run(cmd, shell=True, text=True)
    if check and r.returncode:
        raise RuntimeError(f"failed ({r.returncode}): {cmd}")
    return r.returncode


found = glob.glob("/kaggle/input/**/evaluation_ids.csv", recursive=True)
DATA = os.environ.get("MSCI_DATA") or (os.path.dirname(found[0]) if found else "/kaggle/input/open-problems-multimodal")
OUT = os.environ.get("MSCI_OUT", "/kaggle/working")
WORK = os.environ.get("MSCI_WORK", "/tmp/msci-work")
cpus = os.cpu_count()
ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
disk = shutil.disk_usage(os.path.dirname(WORK)).free / 1e9
print(f"data: {DATA}\ncpus: {cpus}, memory: {ram:.1f} GB, free disk for the work: {disk:.0f} GB")
if not shutil.which("java"):
    print("no Java: installing one")
    if sh("apt-get install -y -qq openjdk-17-jre-headless > /dev/null 2>&1 || "
          "(apt-get update -qq > /dev/null && apt-get install -y -qq openjdk-17-jre-headless > /dev/null)", check=False):
        sh("conda install -y -q -c conda-forge openjdk=17 > /dev/null", check=False)
sh("java -version")
NEED = float(os.environ.get("MSCI_MIN_DISK_GB", 30))
assert disk > NEED, f"only {disk:.0f} GB free; the parquet and Spark's scratch files need about {NEED:.0f} GB"

# %%
import importlib.util

missing = [p for p in ("pyspark", "h5py", "hdf5plugin") if importlib.util.find_spec(p) is None]
if missing:                                   # Kaggle has PySpark already; this only adds what's missing
    sh("pip install -q " + " ".join(missing))
import pyspark
print("pyspark", pyspark.__version__)

# %%
REPO = os.environ.get("MSCI_REPO")
if not REPO:
    REPO = "/tmp/msci-code"
    shutil.rmtree(REPO, ignore_errors=True)
    sh(f"git clone -q --depth 1 -b finish-the-pipeline "
       f"https://github.com/ingaleniranjan365/multimodal-single-cell-integration {REPO}")
sh(f"cd {REPO} && git log -1 --format='code: %h %ad %s' --date=short", check=False)

# %%
env = {
    "SPARK_MASTER": f"local[{cpus}]",
    "DRIVER_MEMORY": f"{max(2, int(ram * 0.6))}g",     # the rest is for Python workers and the system
    "MEMORY_FRACTION": "0.75",
    "SHUFFLE": str(max(8, cpus * 8)),
    "WORKERS": str(max(1, min(cpus - 1, int(ram // 8)))),
    "SUBMISSION": f"{OUT}/submission.csv",
    "WHERE": f"Kaggle notebook, Spark local mode, {cpus} CPUs, {ram:.0f} GB",
}
print(env)
os.environ.update(env)
sh(f"bash {REPO}/run_all.sh full {DATA} {WORK}")

# %%
shutil.copy(f"{WORK}/results.json", f"{OUT}/spark-results.json")
print(open(f"{WORK}/summary.txt").read())
print(f"notebook: {time.time() - T0:,.0f} s")
