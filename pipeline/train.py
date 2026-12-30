"""Step 3: all genes at once, instead of one regression per gene.

The first version trained one linear regression for each gene: about a minute each, and there are
23,418 of them, which is 16 days. It isn't the data that's slow, it's the shape of the work. Every
one of those runs reads the same features and solves the same kind of system.

Fitting m targets on the same n x d features has a closed form that does the work once:

    W = (X'X + lambda I)^-1 X'Y

X'X is d x d and X'Y is d x m, and both are sums over the rows, so Spark adds them up partition by
partition and the driver solves one small system. After step 2, d is 129 (128 directions and a one for
the intercept) and m is 64 target directions. The matrices are tiny; the data is read once.

Measured on this machine, with 105,942 cells and 59 features: one solve for all 23,418 genes took
5 seconds. The same work as 23,418 separate fits.

Ridge, not plain least squares: the directions of step 2 are nearly uncorrelated but not exactly, and
lambda keeps the solution from chasing the smallest ones. --lambdas tries several and keeps the best
on the held-out cells.
"""
import argparse, json
from pathlib import Path

import numpy as np
from pyspark.sql import functions as F

from common import log, read_arrays, session


def gram(df_x, df_y, d: int, m: int):
    """X'X and X'Y, summed over the partitions. Nothing but (d+1) x (d+1+m) numbers comes back."""
    joined = df_x.join(df_y, "row").rdd.map(lambda r: (np.array(r[1] + [1.0]), np.array(r[2])))

    def over(rows):
        A = np.zeros((d + 1, d + 1)); B = np.zeros((d + 1, m))
        for x, y in rows:
            A += np.outer(x, x); B += np.outer(x, y)
        yield (A, B)

    return joined.mapPartitions(over).reduce(lambda p, q: (p[0] + q[0], p[1] + q[1]))


def solve(A, B, lam: float):
    d = A.shape[0]
    R = np.eye(d) * lam; R[-1, -1] = 0.0            # the intercept is never shrunk
    return np.linalg.solve(A + R, B)


def main(a):
    spark = session("train")
    X, Y = read_arrays(spark, f"{a.reduced}/train_inputs"), read_arrays(spark, f"{a.reduced}/train_targets")
    d, m = len(X.first().features), len(Y.first().features)
    cells = X.count()
    hold = X.where(F.col("row") % a.folds == 0).select("row")   # every n-th cell is held out
    fit = lambda df: df.join(hold, "row", "left_anti")
    log(f"{cells:,} cells, {d} features, {m} target directions; holding out every {a.folds}th cell")

    A, B = gram(fit(X), fit(Y), d, m)
    hx = {r.row: np.array(r.features + [1.0]) for r in X.join(hold, "row").collect()}
    hy = {r.row: np.array(r.features) for r in Y.join(hold, "row").collect()}
    rows = sorted(hx)
    HX, HY = np.stack([hx[r] for r in rows]), np.stack([hy[r] for r in rows])

    scores = {}
    for lam in a.lambdas:
        W = solve(A, B, lam)
        err = float(np.mean((HX @ W - HY) ** 2))
        scores[lam] = err
        log(f"  lambda {lam:>9}: held-out error {err:.5f}")
    best = min(scores, key=scores.get)
    A_all, B_all = gram(X, Y, d, m)                  # the winner is refitted on every cell
    W = solve(A_all, B_all, best)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    W.astype("float32").tofile(f"{a.out}/weights.f32")
    (Path(a.out) / "train.json").write_text(json.dumps(
        {"cells": cells, "features": d, "targets": m, "lambda": best,
         "held_out_error": scores, "weights": list(W.shape)}, indent=2))
    log(f"lambda {best}, weights {W.shape} written")
    spark.stop()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--reduced", default="work/reduced")
    p.add_argument("--out", default="work/model")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--lambdas", type=float, nargs="+", default=[0.01, 1.0, 100.0, 10000.0])
    main(p.parse_args())
