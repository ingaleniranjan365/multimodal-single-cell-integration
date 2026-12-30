"""Step 3: one ridge fit for every target at once, chosen on the held-out day.

The first version of this project fitted one regression per gene: about a minute each, and there
are 23,418 genes. Fitting many targets on the same features has a closed form that does the work
once:

    W = (X'X + lambda I)^-1 X'Y

X'X and X'Y are sums over cells, so Spark adds them up partition by partition and the driver
solves one small system: with 128 input directions and an intercept, X'X is 129 x 129.

What is tried, on the cells of the held-out day:
    - lambda from 0.01 to 100,000,000, widened if the best one is at an edge,
    - the first 16, 32, 64 or 128 input directions (free: they are corners of the same X'X),
    - for Multiome, the first 8, 16, 32 or 64 target directions.
The best is refitted on every training cell, held-out day included, for the test predictions.

Every model is scored with the competition's score. For Multiome that would mean rebuilding
23,418 genes per held-out cell for every model tried; common.per_cell_pearson_from_directions
gets the exact same number from k values per cell, and the model that is kept is also scored the
long way, to check.

    python pipeline/fit.py --work work/sample
"""
import argparse
import time

import numpy as np
from pyspark.sql import functions as F

from common import (LAMBDAS, TASKS, first, log, per_cell_pearson, per_cell_pearson_from_directions, read_json,
                    ridge, session, write_json)

KS_IN = (16, 32, 64, 128)
KS_OUT = (8, 16, 32, 64)


def grams(df, d, m):
    """X'X and X'Y per part (fit, held), from batches of rows, summed over partitions."""
    def over(rows):
        acc, batch = {}, {}

        def flush(part):
            X = np.array([r[0] for r in batch[part]]); Y = np.array([r[1] for r in batch[part]])
            X = np.hstack([X, np.ones((len(X), 1))])
            A, B = acc.setdefault(part, (np.zeros((d + 1, d + 1)), np.zeros((d + 1, m))))
            A += X.T @ X; B += X.T @ Y
            batch[part] = []
        for r in rows:
            batch.setdefault(r.part, []).append((r.x, r.y))
            if len(batch[r.part]) == 2048:
                flush(r.part)
        for part in list(batch):
            if batch[part]:
                flush(part)
        yield acc

    def add(p, q):
        for k, (A, B) in q.items():
            if k in p:
                p[k] = (p[k][0] + A, p[k][1] + B)
            else:
                p[k] = (A, B)
        return p
    return df.select("part", "x", "y").rdd.mapPartitions(over).fold({}, add)


def lambdas_for(score_of):
    """Score every lambda; if the best is at an edge of the grid, keep going that way."""
    grid = list(LAMBDAS)
    scores = {lam: score_of(lam) for lam in grid}
    for _ in range(4):
        lo, hi = sorted(scores)[:2], sorted(scores)[-2:]
        if scores[lo[0]] > scores[lo[1]] + 1e-5:        # still rising towards less shrinkage
            new = lo[0] / 10
        elif scores[hi[1]] > scores[hi[0]] + 1e-5:      # still rising towards more
            new = hi[1] * 10
        else:
            break
        scores[new] = score_of(new)
    best = max(scores, key=scores.get)
    return best, scores


def mean_target_row(spark, path, keep, cols):
    """The average training cell, in gene space: summed from sparse rows."""
    rows = spark.read.parquet(path).join(F.broadcast(keep), "row", "left_semi").select("idx", "val")

    def over(it):
        s, n = np.zeros(cols), 0
        for r in it:
            s[np.array(r.idx, dtype=int)] += r.val; n += 1
        yield s, n
    s, n = rows.rdd.mapPartitions(over).fold((np.zeros(cols), 0), lambda p, q: (p[0] + q[0], p[1] + q[1]))
    return s / max(n, 1)


def full_gene_scores(spark, path, keep, cols, V, Z, mean=None):
    """The long way, for Multiome: rebuild every gene of every held-out cell and score it."""
    bV = spark.sparkContext.broadcast(V)
    bZ = spark.sparkContext.broadcast(Z)
    bm = spark.sparkContext.broadcast(mean)
    rows = spark.read.parquet(path).join(F.broadcast(keep), "row", "left_semi").select("row", "idx", "val")

    def over(it):
        out, real, preds, mrow = [], [], [], []
        for r in it:
            y = np.zeros(cols); y[np.array(r.idx, dtype=int)] = r.val
            real.append(y); out.append(r.row)
            preds.append(bV.value @ bZ.value[r.row] if bm.value is None else bm.value)
            if len(out) == 256:
                yield from zip(out, per_cell_pearson(np.array(preds), np.array(real)).tolist())
                out, real, preds = [], [], []
        if out:
            yield from zip(out, per_cell_pearson(np.array(preds), np.array(real)).tolist())
    return dict(rows.rdd.mapPartitions(over).collect())


def fit_task(spark, work, task, info):
    t0 = time.time()
    m = f"{work}/matrices"
    cells = spark.read.parquet(f"{m}/{task}/cells.parquet").select("row", "part", "donor")
    x = spark.read.parquet(f"{work}/reduced/{task}/inputs")
    y = spark.read.parquet(f"{work}/reduced/{task}/targets")
    k_in = len(x.first().x)
    k_out = len(y.first().y)
    multi = task == "multi"
    train = cells.join(x, "row").join(y, "row")
    G = grams(train, k_in, k_out)
    A_fit, B_fit = G["fit"]; A_held, B_held = G["held"]
    held = train.where("part = 'held'").orderBy("row").collect()
    Xh = np.array([r.x for r in held]); Yh = np.array([r.y for r in held])
    Xh1 = np.hstack([Xh, np.ones((len(Xh), 1))])
    tot = np.array([r.total for r in held]); sq = np.array([r.sumsq for r in held])
    donors = np.array([r.donor for r in held])
    n_genes = info["tasks"][task]["targets"]
    log(f"{task}: {int(A_fit[-1, -1]):,} fit cells, {len(held):,} held-out cells, {k_in} input and {k_out} target numbers")

    if multi:
        V = np.array([r.v for r in spark.read.parquet(f"{work}/reduced/{task}/target_directions").orderBy("row").collect()])
        col_sums = V.sum(0)

    def score(W, ki, ko):
        Z = Xh1[:, list(range(ki)) + [k_in]] @ W
        if multi:
            return per_cell_pearson_from_directions(Z, Yh[:, :ko], tot, sq, col_sums[:ko], n_genes)
        return per_cell_pearson(Z, Yh)

    table = []
    for ki in sorted({k for k in KS_IN if k <= k_in} | {k_in}):
        for ko in (sorted({k for k in KS_OUT if k <= k_out} | {k_out}) if multi else [k_out]):
            A, B = first(A_fit, B_fit[:, :ko], ki)
            lam, scores = lambdas_for(lambda lam: float(score(ridge(A, B, lam), ki, ko).mean()))
            table.append({"k_in": ki, "k_out": ko if multi else None, "lambda": lam, "held_out_score": round(scores[lam], 5),
                          "scores_by_lambda": {f"{k:g}": round(v, 5) for k, v in sorted(scores.items())}})
            log(f"  {ki:>3} input, {ko:>3} target directions: lambda {lam:g}, score {scores[lam]:.4f}")
    best = max(table, key=lambda r: r["held_out_score"])
    ki, ko, lam = best["k_in"], best["k_out"] or k_out, best["lambda"]
    A, B = first(A_fit, B_fit[:, :ko], ki)
    W = ridge(A, B, lam)
    per_cell = score(W, ki, ko)

    out = {"fit_cells": int(A_fit[-1, -1]), "held_out_cells": len(held), "held_out_day": info["tasks"][task]["held_out_day"],
           "grid": table, "chosen": {"k_in": ki, "k_out": ko if multi else None, "lambda": lam},
           "held_out_score": round(float(per_cell.mean()), 5),
           "held_out_score_by_donor": {str(int(d)): round(float(per_cell[donors == d].mean()), 5) for d in np.unique(donors)}}

    # the average training cell, as a floor
    fit_rows = cells.where("part = 'fit'").select("row")
    held_rows = cells.where("part = 'held'").select("row")
    if multi:
        mean = mean_target_row(spark, f"{m}/{task}/train_targets", fit_rows, n_genes)
        base = full_gene_scores(spark, f"{m}/{task}/train_targets", held_rows, n_genes, None, None, mean)
        out["baseline_average_cell"] = round(float(np.mean(list(base.values()))), 5)
        Z = {r.row: z for r, z in zip(held, Xh1[:, list(range(ki)) + [k_in]] @ W)}
        long = full_gene_scores(spark, f"{m}/{task}/train_targets", held_rows, n_genes, V[:, :ko], Z)
        out["held_out_score_rebuilt_from_all_genes"] = round(float(np.mean(list(long.values()))), 5)
        out["shortcut_minus_long_way"] = float(abs(np.mean(list(long.values())) - per_cell.mean()))
    else:
        mean = (B_fit[-1] / A_fit[-1, -1])                     # X'Y's intercept row / cells = mean target
        out["baseline_average_cell"] = round(float(per_cell_pearson(np.tile(mean, (len(Yh), 1)), Yh).mean()), 5)

    # the same model scored on the days it was fitted on: how much harder is a later day?
    fit_df = train.where("part = 'fit'").select("x", "y", "total", "sumsq")
    bW = spark.sparkContext.broadcast(W)
    sel = list(range(ki)) + [k_in]
    cs = col_sums[:ko] if multi else None

    def in_sample(it):
        rows = list(it)
        if not rows:
            return iter([])
        X = np.hstack([np.array([r.x for r in rows]), np.ones((len(rows), 1))])[:, sel]
        Yr = np.array([r.y for r in rows])
        Z = X @ bW.value
        if multi:
            s = per_cell_pearson_from_directions(Z, Yr[:, :ko], np.array([r.total for r in rows]),
                                                 np.array([r.sumsq for r in rows]), cs, n_genes)
        else:
            s = per_cell_pearson(Z, Yr)
        return iter([(float(s.sum()), len(s))])
    tot_s, n_s = fit_df.rdd.mapPartitions(in_sample).fold((0.0, 0), lambda p, q: (p[0] + q[0], p[1] + q[1]))
    out["score_on_the_fit_days"] = round(tot_s / max(n_s, 1), 5)

    # refit on every training cell, for the test predictions
    A, B = first(A_fit + A_held, (B_fit + B_held)[:, :ko], ki)
    W_all = ridge(A, B, lam)
    out["weights_shape"] = list(W_all.shape)
    out["seconds"] = round(time.time() - t0, 1)
    write_json(spark, f"{work}/model/{task}/weights.json", {"k_in": ki, "k_out": ko, "lambda": lam, "W": W_all.tolist()})
    log(f"{task}: chose {ki} input{'' if not multi else f', {ko} target'} directions, lambda {lam:g}: held-out score "
        f"{out['held_out_score']:.4f} (average cell {out['baseline_average_cell']:.4f}, fit days {out['score_on_the_fit_days']:.4f})")
    return out


def main(a):
    spark = session("fit")
    info = read_json(spark, f"{a.work}/matrices/prepare.json")
    report = {task: fit_task(spark, a.work, task, info) for task in TASKS}
    # The leaderboard averages over every scored test cell, so each task weighs as many cells as it has there.
    w = {t: info["evaluation"][t]["cells"] for t in TASKS}
    report["held_out_combined"] = round(sum(w[t] * report[t]["held_out_score"] for t in TASKS) / sum(w.values()), 5)
    report["combined_weights_scored_test_cells"] = w
    write_json(spark, f"{a.work}/model/fit.json", report)
    log(f"combined held-out score, weighted like the leaderboard: {report['held_out_combined']:.4f}")
    spark.stop()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--work", default="work/full")
    main(p.parse_args())
