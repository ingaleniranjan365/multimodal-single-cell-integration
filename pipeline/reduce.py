"""Step 2: bring both matrices down to a few hundred columns, with Spark's own truncated SVD.

The first version of this project wrote its own PCA, because I didn't find a truncated SVD in Spark.
There is one: RowMatrix.computeSVD in the older mllib API. It is the right tool here, because

- the data is sparse (about 2% of the inputs are non-zero), and SVD never has to centre it, so the
  sparsity survives: centring would turn 220,000 columns of zeros into 220,000 columns of means;
- it finds the k directions that hold the most, instead of one direction per batch of columns, so the
  58 numbers of the first version, which were almost the same number 58 times, become 64 that differ.

Both matrices are reduced. The inputs become the features of the model, and the targets become the
things it predicts; step 4 turns the predicted target columns back into 23,418 genes.
"""
import argparse, json, time
from pathlib import Path

from pyspark.ml.feature import StandardScaler
from pyspark.mllib.linalg import Vectors as MLLibVectors
from pyspark.mllib.linalg.distributed import RowMatrix
from pyspark.sql import SparkSession, functions as F

from common import log, read_matrix, session, write_vectors


def fit_svd(df, k: int, label: str):
    """The top k directions of the rows, and the rows written in them."""
    rows = df.orderBy("row").select("features").rdd.map(lambda r: MLLibVectors.fromML(r.features))
    mat = RowMatrix(rows.cache())
    t = time.time()
    svd = mat.computeSVD(k, computeU=False)          # V: columns x k, s: k singular values
    log(f"{label}: SVD with k={k} in {time.time() - t:.0f}s")
    s = svd.s.toArray()
    kept = float((s ** 2).sum())
    return svd.V, s, kept


def project(df, V):
    """Every row times V: n x columns becomes n x k. One multiplication, nothing collected."""
    rows = df.orderBy("row").select("features").rdd.map(lambda r: MLLibVectors.fromML(r.features))
    out = RowMatrix(rows).multiply(V).rows.zipWithIndex().map(lambda p: (int(p[1]), p[0].toArray().tolist()))
    return out


def main(a):
    spark = session("reduce")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    report = {}
    for name, k in (("train_inputs", a.k_in), ("train_targets", a.k_out)):
        df = read_matrix(spark, f"{a.data}/{name}")
        V, s, kept = fit_svd(df, k, name)
        write_vectors(spark, project(df, V), f"{a.out}/{name}")
        spark.createDataFrame([(i, float(x)) for i, x in enumerate(s)], "i int, singular double") \
             .coalesce(1).write.mode("overwrite").parquet(f"{a.out}/{name}_singular")
        V.toArray().astype("float32").tofile(f"{a.out}/{name}_V.f32")
        report[name] = {"k": k, "columns": df.first().features.size,
                        "share_of_the_first_direction": round(float(s[0] ** 2 / kept), 4)}
        if name == "train_inputs":                   # the test cells go through the same directions
            te = read_matrix(spark, f"{a.data}/test_inputs")
            write_vectors(spark, project(te, V), f"{a.out}/test_inputs")
    (out / "reduce.json").write_text(json.dumps(report, indent=2))
    log(json.dumps(report))
    spark.stop()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="work/matrices")
    p.add_argument("--out", default="work/reduced")
    p.add_argument("--k-in", type=int, default=128)
    p.add_argument("--k-out", type=int, default=64)
    main(p.parse_args())
