"""Step 4: predict the test cells and write the submission file.

evaluation_ids lists every prediction the competition scores: 65,744,180 rows of (row_id, cell_id,
gene_id) in the real file. The rows are grouped by cell; each cell's numbers are computed once
(z = [x, 1] W, its predicted target numbers), and only the listed targets are written. For
Multiome a gene's prediction is V[gene] . z, so the 23,418 genes of a cell are never all built.

The file is sorted by row_id and written as one CSV, gzipped when the name ends in .gz.

    python pipeline/submit.py --work work/sample --out work/sample/submission.csv.gz
"""
import argparse
import json
import os
import time

import numpy as np
from pyspark.sql import functions as F

from common import TASKS, log, read_json, read_text, rename_single_part, session, write_json


def main(a):
    t0 = time.time()
    spark = session("submit")
    m = f"{a.work}/matrices"
    info = read_json(spark, f"{m}/prepare.json")
    assert info["evaluation"]["unknown_targets"] == 0, "evaluation_ids names targets that no training file has"
    ev = spark.read.parquet(f"{m}/evaluation_ids.parquet")
    report, parts = {}, []
    for code, task in enumerate(TASKS):
        multi = task == "multi"
        cols = json.loads(read_text(spark, f"{m}/{task}/columns.json"))["targets"]
        model = read_json(spark, f"{a.work}/model/{task}/weights.json")
        W, ki, ko = np.array(model["W"]), model["k_in"], model["k_out"]
        V = None
        if multi:
            V = np.array([r.v for r in spark.read.parquet(f"{a.work}/reduced/{task}/target_directions").orderBy("row").collect()])[:, :ko]
        y = spark.read.parquet(f"{a.work}/reduced/{task}/targets").select("y").rdd \
                 .map(lambda r: (np.array(r.y), 1)).reduce(lambda p, q: (p[0] + q[0], p[1] + q[1]))
        fallback = (y[0] / y[1])[:ko]                        # the average training cell, for test cells with no inputs
        genes = spark.createDataFrame(list(enumerate(cols)), "gidx int, gene_id string")
        e = ev.where(F.col("task") == code).select("row_id", "cell_id", "gene_id").join(F.broadcast(genes), "gene_id")
        e = e.groupBy("cell_id").agg(F.collect_list("row_id").alias("ids"), F.collect_list("gidx").alias("gidx"))
        test = spark.read.parquet(f"{m}/{task}/cells.parquet").where("part = 'test'").select("row", "cell_id") \
                    .join(spark.read.parquet(f"{a.work}/reduced/{task}/inputs"), "row").select("cell_id", "x")
        e = e.join(test, "cell_id", "left")
        bW, bV, bf = (spark.sparkContext.broadcast(v) for v in (W, V, fallback))

        def predict(rows):
            for r in rows:
                z = bf.value if r.x is None else np.append(np.array(r.x)[:ki], 1.0) @ bW.value
                g = np.array(r.gidx)
                vals = bV.value[g] @ z if bV.value is not None else z[g]
                yield from zip(r.ids, np.round(vals, 5).tolist())
        parts.append(spark.createDataFrame(e.rdd.mapPartitions(predict), "row_id long, target double"))
        report[task] = {"rows": info["evaluation"][task]["rows"], "cells": info["evaluation"][task]["cells"],
                        "cells_without_inputs": int(e.where(F.col("x").isNull()).count())}
        log(f"{task}: {report[task]}")
    sub = parts[0].unionByName(parts[1]).persist()
    n = sub.count()
    assert n == info["evaluation"]["rows"], f"{n:,} predictions for {info['evaluation']['rows']:,} scored rows"
    tmp = a.out + ".parts"
    gz = a.out.endswith(".gz")
    sub.orderBy("row_id").coalesce(1).write.mode("overwrite").option("header", True) \
       .option("compression", "gzip" if gz else "none").csv(tmp)
    rename_single_part(spark, tmp, a.out, ".csv.gz" if gz else ".csv")
    if "://" not in a.out:                                   # Hadoop leaves a checksum file next to local files
        crc = os.path.join(os.path.dirname(a.out) or ".", "." + os.path.basename(a.out) + ".crc")
        if os.path.exists(crc):
            os.remove(crc)
    jvm = spark._jvm
    path = jvm.org.apache.hadoop.fs.Path(a.out)
    size = path.getFileSystem(spark._jsc.hadoopConfiguration()).getFileStatus(path).getLen()
    report.update({"rows": n, "file": a.out, "bytes": int(size), "seconds": round(time.time() - t0, 1)})
    write_json(spark, f"{a.work}/model/submit.json", report)
    log(f"{n:,} predictions, {size / 1e6:.1f} MB: {a.out}")
    spark.stop()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--work", default="work/full")
    p.add_argument("--out", default="work/full/submission.csv.gz")
    main(p.parse_args())
