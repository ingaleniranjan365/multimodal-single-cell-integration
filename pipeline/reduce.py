"""Step 2: bring each matrix down to a few dozen columns, with Spark's own truncated SVD.

For each task, the inputs of every cell, training and test, become k_in numbers per cell: the
cell written in the k directions that hold the most of the inputs. Using the test cells' inputs
here is allowed (they are given) and it is what the standard solution does too; no target ever
enters this step.

For Multiome, the 23,418 gene targets also become k_out numbers per cell, so the model predicts
k_out numbers instead of 23,418. Those target directions are found from the "fit" cells only,
never from the held-out day, so the held-out score stays honest. CITEseq's 140 proteins are
predicted as they are.

The SVD is RowMatrix.computeSVD from Spark's mllib. It finds the top k directions with ARPACK:
a few hundred passes over the data, each one a distributed multiplication, never forming the
huge matrix A'A, and never centring the data, so the zeros stay zeros. The rows are kept in the
JVM's memory between passes (see persist below); without that, every pass would ship the data
from Python to the JVM again.

    python pipeline/reduce.py --work work/sample --k-in 128 --k-out 64
"""
import argparse
import time

import numpy as np
from pyspark import StorageLevel
from pyspark.mllib.linalg import SparseVector
from pyspark.mllib.linalg.distributed import IndexedRow, IndexedRowMatrix
from pyspark.sql import functions as F
from pyspark.sql.types import ArrayType, DoubleType, IntegerType, StructField, StructType

from common import TASKS, log, read_json, session, write_json

DENSE = StructType([StructField("row", IntegerType()), StructField("v", ArrayType(DoubleType()))])


def rows_of(spark, path, cols, keep=None):
    """Parquet rows as Spark's sparse vectors, numbered by cell."""
    df = spark.read.parquet(path).select("row", "idx", "val")
    if keep is not None:
        df = df.join(F.broadcast(keep), "row", "left_semi")
    return df.rdd.map(lambda r: IndexedRow(r.row, SparseVector(cols, r.idx, r.val)))


def svd(spark, rdd, k, label):
    """The top k directions of these rows: singular values in Python, V kept in the JVM."""
    mat = IndexedRowMatrix(rdd)
    jrows = mat._java_matrix_wrapper._java_model.rows()
    jrows.persist(spark._jvm.org.apache.spark.storage.StorageLevel.MEMORY_AND_DISK())
    n = jrows.count()                                   # the one pass from Python into the JVM
    t = time.time()
    res = mat.computeSVD(k, computeU=False)
    secs = time.time() - t
    s = res.s.toArray()
    log(f"{label}: {n:,} rows, SVD with k={k} in {secs:.0f}s")
    return mat, jrows, res, s, round(secs, 1)


def project(spark, mat, jV, parts=16):
    """Every row times V: one distributed multiplication, keeping the cell numbers."""
    jP = mat._java_matrix_wrapper._java_model.multiply(jV)
    out = IndexedRowMatrix(jP).rows.map(lambda r: (int(r.index), r.vector.toArray().tolist()))
    return spark.createDataFrame(out, DENSE).coalesce(parts)


def sums(spark, path, keep=None):
    df = spark.read.parquet(path).select("row", "total", "sumsq")
    if keep is not None:
        df = df.join(F.broadcast(keep), "row", "left_semi")
    return df


def first_direction_vs_size(xdf, sizes):
    """How much the first direction is just the size of the cell's row."""
    pairs = xdf.join(sizes, "row").select(F.col("x")[0].alias("a"), F.col("total").alias("b"))
    return round(abs(float(pairs.select(F.corr("a", "b")).first()[0] or 0.0)), 4)   # a direction's sign is arbitrary


def main(a):
    spark = session("reduce")
    m = f"{a.work}/matrices"
    info = read_json(spark, f"{m}/prepare.json")
    report = {}
    for task in TASKS:
        t0 = time.time()
        cols_in = info["tasks"][task]["inputs"]
        cells = spark.read.parquet(f"{m}/{task}/cells.parquet")
        # inputs: training and test cells together
        rdd = rows_of(spark, f"{m}/{task}/train_inputs", cols_in).union(rows_of(spark, f"{m}/{task}/test_inputs", cols_in))
        mat, jrows, res, s, secs = svd(spark, rdd, a.k_in, f"{task} inputs")
        x = project(spark, mat, res._java_model.V()).withColumnRenamed("v", "x")
        x.write.mode("overwrite").parquet(f"{a.work}/reduced/{task}/inputs")
        jrows.unpersist(False)
        x = spark.read.parquet(f"{a.work}/reduced/{task}/inputs")
        size = sums(spark, f"{m}/{task}/train_inputs").union(sums(spark, f"{m}/{task}/test_inputs"))
        total_sq = float(size.agg(F.sum("sumsq")).first()[0])
        r = {"inputs": {"rows": int(x.count()), "columns": cols_in, "k": a.k_in, "svd_seconds": secs,
                        "singular_values": [round(float(v), 4) for v in s],
                        "share_held_by_the_k_directions": round(float((s ** 2).sum() / total_sq), 4),
                        "share_of_the_first_direction_among_them": round(float(s[0] ** 2 / (s ** 2).sum()), 4),
                        "first_direction_vs_row_size_correlation": first_direction_vs_size(x, size)}}

        # targets of the training cells
        cols_out = info["tasks"][task]["targets"]
        y_path = f"{m}/{task}/train_targets"
        if task == "multi":
            fit_rows = cells.where("part = 'fit'").select("row")
            fmat, fj, fres, fs, fsecs = svd(spark, rows_of(spark, y_path, cols_out, fit_rows), a.k_out, f"{task} targets (fit days)")
            V = fres.V.toArray()                                   # genes x k_out, small enough
            spark.createDataFrame([(i, V[i].tolist()) for i in range(V.shape[0])], DENSE) \
                 .coalesce(1).write.mode("overwrite").parquet(f"{a.work}/reduced/{task}/target_directions")
            fj.unpersist(False)
            all_rows = IndexedRowMatrix(rows_of(spark, y_path, cols_out))
            y = project(spark, all_rows, fres._java_model.V()).withColumnRenamed("v", "y")
            fit_sq = float(sums(spark, y_path, fit_rows).agg(F.sum("sumsq")).first()[0])
            r["targets"] = {"columns": cols_out, "k": a.k_out, "svd_seconds": fsecs,
                            "singular_values": [round(float(v), 4) for v in fs],
                            "share_held_by_the_k_directions": round(float((fs ** 2).sum() / fit_sq), 4),
                            "orthonormality_error": float(np.abs(V.T @ V - np.eye(V.shape[1])).max())}
        else:
            y = spark.read.parquet(y_path).rdd.map(
                lambda r: (r.row, SparseVector(cols_out, r.idx, r.val).toArray().tolist()))
            y = spark.createDataFrame(y, DENSE).withColumnRenamed("v", "y")
            r["targets"] = {"columns": cols_out, "k": None, "note": "predicted as they are"}
        y.join(sums(spark, y_path), "row").write.mode("overwrite").parquet(f"{a.work}/reduced/{task}/targets")
        r["seconds"] = round(time.time() - t0, 1)
        report[task] = r
        log(f"{task}: inputs keep {r['inputs']['share_held_by_the_k_directions']:.1%} of the sum of squares; "
            f"first direction vs row size r={r['inputs']['first_direction_vs_row_size_correlation']}")
    write_json(spark, f"{a.work}/reduced/reduce.json", report)
    spark.stop()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--work", default="work/full")
    p.add_argument("--k-in", type=int, default=128)
    p.add_argument("--k-out", type=int, default=64)
    main(p.parse_args())
