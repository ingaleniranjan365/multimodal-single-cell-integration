"""What every step shares: the Spark session, small files, the split and the score.

The split and the score are written once, here, and copied word for word into the standard
solution notebook, so that both solutions are judged the same way.
"""
import json
import os
import time

import numpy as np

START = time.time()
TASKS = ("cite", "multi")
MATRICES = ("train_inputs", "train_targets", "test_inputs")


def log(msg: str) -> None:
    print(f"[{time.time() - START:7.1f}s] {msg}", flush=True)


def session(name: str):
    """Local when run on a laptop. On Dataproc the cluster's own settings win, so nothing is set here."""
    from pyspark.sql import SparkSession
    b = SparkSession.builder.appName(f"msci-{name}")
    if not os.environ.get("SPARK_ENV_LOADED") and "DATAPROC_IMAGE_VERSION" not in os.environ:
        b = (b.master(os.environ.get("SPARK_MASTER", "local[*]"))
              .config("spark.driver.memory", os.environ.get("DRIVER_MEMORY", "3g"))
              .config("spark.memory.fraction", os.environ.get("MEMORY_FRACTION", "0.6"))
              .config("spark.sql.shuffle.partitions", os.environ.get("SHUFFLE", "8"))
              .config("spark.local.dir", os.environ.get("SPARK_LOCAL_DIR", "/tmp"))
              .config("spark.driver.maxResultSize", "2g")
              .config("spark.ui.enabled", "false")
              .config("spark.ui.showConsoleProgress", "false"))
    s = b.getOrCreate()
    s.sparkContext.setLogLevel("WARN")
    return s


# ---- small files, on a laptop or in a bucket -------------------------------------------------
# Big data goes through Spark. The few small things a step writes (a json, a weight matrix) go
# through Hadoop's file system, which understands both local paths and gs:// paths.

def _fs(spark, path):
    jvm = spark._jvm
    p = jvm.org.apache.hadoop.fs.Path(path)
    return p.getFileSystem(spark._jsc.hadoopConfiguration()), p


def write_text(spark, path: str, text: str) -> None:
    fs, p = _fs(spark, path)
    out = fs.create(p, True)
    out.write(bytearray(text.encode()))
    out.close()


def read_text(spark, path: str) -> str:
    fs, p = _fs(spark, path)
    stream = fs.open(p)
    reader = spark._jvm.java.io.BufferedReader(spark._jvm.java.io.InputStreamReader(stream, "UTF-8"))
    lines = []
    line = reader.readLine()
    while line is not None:
        lines.append(line)
        line = reader.readLine()
    reader.close()
    return "\n".join(lines)


def write_json(spark, path: str, obj) -> None:
    write_text(spark, path, json.dumps(obj, indent=2))


def read_json(spark, path: str):
    return json.loads(read_text(spark, path))


def exists(spark, path: str) -> bool:
    fs, p = _fs(spark, path)
    return fs.exists(p)


def rename_single_part(spark, folder: str, target: str, suffix: str) -> None:
    """Spark writes a folder of parts. With one part, move it to a plain file name."""
    fs, p = _fs(spark, folder)
    parts = [s.getPath() for s in fs.listStatus(p) if s.getPath().getName().endswith(suffix)]
    assert len(parts) == 1, f"expected one {suffix} part in {folder}, found {len(parts)}"
    _, t = _fs(spark, target)
    if fs.exists(t):
        fs.delete(t, False)
    assert fs.rename(parts[0], t), f"could not move {parts[0]} to {target}"
    fs.delete(p, True)


# ---- the split -------------------------------------------------------------------------------
# The competition's private test is a later day than any training day. So, per task, the latest
# day in the training data is held out: models are compared on it, the best one is refitted on
# every training cell, and only then are the test cells predicted.

def held_out_day(training_days) -> int:
    return int(max(training_days))


# ---- the score -------------------------------------------------------------------------------
# The competition's score: for each cell, the Pearson correlation between the predicted and the
# real values across that cell's targets; then the mean over cells. A cell whose values don't
# vary gets 0.

def per_cell_pearson(pred: np.ndarray, real: np.ndarray) -> np.ndarray:
    """One correlation per row (cell)."""
    p = pred - pred.mean(1, keepdims=True)
    r = real - real.mean(1, keepdims=True)
    num = (p * r).sum(1)
    den = np.sqrt((p * p).sum(1) * (r * r).sum(1))
    return np.where(den > 0, num / np.where(den > 0, den, 1.0), 0.0)


def per_cell_pearson_from_directions(z, y_dirs, y_sum, y_sumsq, col_sums, n_genes):
    """The same score, for predictions that are a sum of orthonormal target directions.

    A prediction for a cell is V z: V holds k target directions (genes x k, orthonormal columns),
    z is the cell's k predicted numbers. The score needs four sums across the cell's genes, and
    each one comes from k numbers instead of n_genes:

        sum(pred * real) = z . (V' real)         y_dirs  = V' real, saved for every cell
        sum(pred ** 2)   = z . z                 because V' V = I
        sum(pred)        = z . (V' 1)            col_sums = V' 1
        sum(real), sum(real ** 2)                y_sum, y_sumsq, saved for every cell

    So any number of models can be scored on the held-out day without rebuilding 23,418 genes
    per cell. fit.py checks the result against the full rebuild for the model it keeps.
    """
    n = float(n_genes)
    s_pr = (z * y_dirs).sum(1)
    s_pp = (z * z).sum(1)
    s_p = z @ col_sums
    num = s_pr - s_p * y_sum / n
    var_p = s_pp - s_p ** 2 / n
    var_r = y_sumsq - y_sum ** 2 / n
    den = np.sqrt(np.clip(var_p, 0, None) * np.clip(var_r, 0, None))
    return np.where(den > 0, num / np.where(den > 0, den, 1.0), 0.0)


# ---- ridge, for every target at once ---------------------------------------------------------
# W = (X'X + lambda I)^-1 X'Y. X'X and X'Y are sums over cells; the last column of X is a 1 for
# the intercept, which is never shrunk.

def ridge(A: np.ndarray, B: np.ndarray, lam: float) -> np.ndarray:
    R = np.eye(A.shape[0]) * lam
    R[-1, -1] = 0.0
    return np.linalg.solve(A + R, B)


def first(A: np.ndarray, B: np.ndarray, k: int):
    """X'X and X'Y for the first k input directions plus the intercept."""
    keep = list(range(k)) + [A.shape[0] - 1]
    return A[np.ix_(keep, keep)], B[keep]


LAMBDAS = [10.0 ** e for e in range(-2, 9)]   # 0.01 ... 100,000,000; widened if the best is at an edge
