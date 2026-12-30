"""Step 2: bring each matrix down to a few dozen columns, with a randomized truncated SVD spread over Spark.

For each task, the inputs of every cell, training and test, become k_in numbers per cell: the
cell written in the k directions that hold the most of the inputs. Using the test cells' inputs
here is allowed (they are given) and it is what the standard solution does too; no target ever
enters this step.

For Multiome, the 23,418 gene targets also become k_out numbers per cell, so the model predicts
k_out numbers instead of 23,418. Those target directions are found from the "fit" cells only,
never from the held-out day, so the held-out score stays honest. CITEseq's 140 proteins are
predicted as they are.

The SVD is the randomized one that scikit-learn's TruncatedSVD uses (Halko, Martinsson and Tropp,
2011), with the same settings: k + 10 random directions and 5 rounds of power iteration.

1. Start with l = k + 10 random directions in the space of the columns.
2. Five times: multiply the matrix by them (A times, one pass over the rows), make the result
   orthonormal, multiply back (A' times, a second pass), and make that orthonormal. Each round
   turns the directions further toward the ones that hold the most.
3. One more pass gives Q, an orthonormal basis for the main directions of the rows, and one more
   gives A'Q: columns by l, small enough for an ordinary SVD on one machine.
4. Its singular vectors are the k directions, and each cell's k numbers are U times the singular
   values, which is what TruncatedSVD's fit_transform returns.

That is 12 passes over the data, whatever its size. Spark keeps the rows in memory between passes,
in blocks of a few thousand cells, and each pass multiplies one block at a time with scipy, one
block per core. The small matrices, l numbers per row or per column, stay on the driver.
QR keeps the numbers in range between rounds, where scikit-learn uses LU; both span the same
directions.

Why not Spark's own RowMatrix.computeSVD: it runs ARPACK until the directions are accurate to
1e-10, a tolerance that can't be changed from outside. On a 4-core Kaggle machine it took 16 minutes
on the CITEseq inputs, and just over two hours (7,462 s) on the Multiome inputs (161,877 cells by
228,942 columns). Directions for a ridge fit don't need ten digits.

    python pipeline/reduce.py --work work/sample --k-in 128 --k-out 64

--parts is how many pieces the cached blocks are spread over, so how many cores share each pass: 8 suits one
4-core machine; on a cluster, about twice its workers' cores.
"""
import argparse
import time

import numpy as np
import scipy.sparse as sp
from pyspark import StorageLevel
from pyspark.mllib.linalg import SparseVector
from pyspark.sql import functions as F
from pyspark.sql.types import ArrayType, DoubleType, IntegerType, StructField, StructType

from common import TASKS, log, read_json, session, write_json

DENSE = StructType([StructField("row", IntegerType()), StructField("v", ArrayType(DoubleType()))])
BLOCK_ROWS = 4000      # cells in one block: one scipy matrix, multiplied in one go
OVERSAMPLE = 10        # extra random directions, as in scikit-learn
POWER_ROUNDS = 5       # TruncatedSVD's default n_iter
SEED = 0


def blocks_of(spark, paths, cols, label, keep=None, parts=8):
    """The rows of these parquet folders as numbered scipy blocks, kept in memory between passes.

    Returns the cached RDD (to unpersist later) and an RDD of (block number, cell numbers, CSR matrix)."""
    df = None
    for path in paths:
        d = spark.read.parquet(path).select("row", "idx", "val")
        if keep is not None:
            d = d.join(F.broadcast(keep), "row", "left_semi")
        df = d if df is None else df.union(d)

    def make(ids, indptr, idx, val):
        X = sp.csr_matrix((np.concatenate(val), np.concatenate(idx), np.asarray(indptr, dtype=np.int64)),
                          shape=(len(ids), cols))
        return np.asarray(ids, dtype=np.int64), X

    def to_blocks(rows):
        ids, indptr, idx, val = [], [0], [], []
        for r in rows:
            ids.append(r.row)
            idx.append(np.asarray(r.idx, dtype=np.int32))
            val.append(np.asarray(r.val, dtype=np.float64))
            indptr.append(indptr[-1] + len(r.idx))
            if len(ids) == BLOCK_ROWS:
                yield make(ids, indptr, idx, val)
                ids, indptr, idx, val = [], [0], [], []
        if ids:
            yield make(ids, indptr, idx, val)

    t = time.time()
    raw = df.rdd.mapPartitions(to_blocks).coalesce(parts)
    raw.persist(StorageLevel.MEMORY_AND_DISK)
    blocks = raw.zipWithIndex().map(lambda p: (p[1], p[0][0], p[0][1]))   # numbering them fills the cache
    log(f"{label}: rows in memory as scipy blocks in {time.time() - t:.0f}s")
    return raw, blocks


def randomized_svd(spark, blocks, cols, k, label):
    """The top k directions of the rows in `blocks`, found the way TruncatedSVD finds them.

    Returns the cell numbers, each cell's k numbers (U times the singular values), the k singular
    values, the directions (cols x k) and the seconds it took."""
    sc = spark.sparkContext
    t = time.time()
    ids = sorted(blocks.map(lambda b: (b[0], b[1])).collect(), key=lambda p: p[0])
    rows = np.concatenate([p[1] for p in ids])
    off = np.cumsum([0] + [len(p[1]) for p in ids])         # where each block's cells start in `rows`
    l = min(k + OVERSAMPLE, cols)

    def times(M):
        """A M: l numbers for every cell, in the order of `rows`. One pass."""
        bm = sc.broadcast(M)
        parts = sorted(blocks.map(lambda b: (b[0], b[2] @ bm.value)).collect(), key=lambda p: p[0])
        bm.destroy()
        return np.vstack([p[1] for p in parts])

    def t_times(Q):
        """A' Q: l numbers for every column. One pass; each core sums its own blocks first."""
        bq, bo = sc.broadcast(Q), sc.broadcast(off)

        def part(it):
            acc = None
            for i, _, X in it:
                y = X.T @ bq.value[bo.value[i]:bo.value[i + 1]]
                acc = y if acc is None else acc + y
            return [] if acc is None else [acc]

        out = blocks.mapPartitions(part).treeReduce(lambda a, b: a + b, depth=2)
        bq.destroy()
        bo.destroy()
        return out

    M = np.random.default_rng(SEED).standard_normal((cols, l))
    for _ in range(POWER_ROUNDS):
        Y, _ = np.linalg.qr(times(M))
        M, _ = np.linalg.qr(t_times(Y))
    Q, _ = np.linalg.qr(times(M))
    V, s, Wt = np.linalg.svd(t_times(Q), full_matrices=False)     # A'Q = V S W', so A is about (Q W) S V'
    U = Q @ Wt.T
    secs = round(time.time() - t, 1)
    log(f"{label}: {len(rows):,} rows, randomized SVD with k={k} in {secs:.0f}s")
    return rows, U[:, :k] * s[:k], s[:k], V[:, :k], secs


def as_rows(spark, rows, mat, name, parts=16):
    """Cell numbers and a matrix of numbers per cell, as a DataFrame with one array column."""
    data = [(int(r), v.tolist()) for r, v in zip(rows, mat)]
    return spark.createDataFrame(spark.sparkContext.parallelize(data, parts), DENSE).withColumnRenamed("v", name)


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
        raw, blocks = blocks_of(spark, [f"{m}/{task}/train_inputs", f"{m}/{task}/test_inputs"], cols_in, f"{task} inputs",
                                parts=a.parts)
        rows, z, s, _, secs = randomized_svd(spark, blocks, cols_in, a.k_in, f"{task} inputs")
        raw.unpersist()
        as_rows(spark, rows, z, "x").write.mode("overwrite").parquet(f"{a.work}/reduced/{task}/inputs")
        x = spark.read.parquet(f"{a.work}/reduced/{task}/inputs")
        size = sums(spark, f"{m}/{task}/train_inputs").union(sums(spark, f"{m}/{task}/test_inputs"))
        total_sq = float(size.agg(F.sum("sumsq")).first()[0])
        r = {"inputs": {"rows": int(x.count()), "columns": cols_in, "k": a.k_in, "svd_seconds": secs,
                        "svd": f"randomized: k + {OVERSAMPLE} directions, {POWER_ROUNDS} power rounds",
                        "singular_values": [round(float(v), 4) for v in s],
                        "share_held_by_the_k_directions": round(float((s ** 2).sum() / total_sq), 4),
                        "share_of_the_first_direction_among_them": round(float(s[0] ** 2 / (s ** 2).sum()), 4),
                        "first_direction_vs_row_size_correlation": first_direction_vs_size(x, size)}}

        # targets of the training cells
        cols_out = info["tasks"][task]["targets"]
        y_path = f"{m}/{task}/train_targets"
        done = []                                                  # what to free once the targets are written
        if task == "multi":
            fit_rows = cells.where("part = 'fit'").select("row")
            fraw, fblocks = blocks_of(spark, [y_path], cols_out, f"{task} targets (fit days)", keep=fit_rows,
                                     parts=a.parts)
            _, _, fs, V, fsecs = randomized_svd(spark, fblocks, cols_out, a.k_out, f"{task} targets (fit days)")
            fraw.unpersist()
            spark.createDataFrame([(i, V[i].tolist()) for i in range(V.shape[0])], DENSE) \
                 .coalesce(1).write.mode("overwrite").parquet(f"{a.work}/reduced/{task}/target_directions")
            # every training cell's genes in those directions, the held-out day included
            araw, ablocks = blocks_of(spark, [y_path], cols_out, f"{task} targets (all days)", parts=a.parts)
            bv = spark.sparkContext.broadcast(V)
            pairs = ablocks.flatMap(lambda b: zip(b[1].tolist(), (b[2] @ bv.value).tolist()))
            y = spark.createDataFrame(pairs, DENSE).withColumnRenamed("v", "y")
            done = [araw.unpersist, bv.destroy]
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
        for free in done:
            free()
        r["seconds"] = round(time.time() - t0, 1)
        r["parts"] = a.parts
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
    p.add_argument("--parts", type=int, default=8)
    main(p.parse_args())
