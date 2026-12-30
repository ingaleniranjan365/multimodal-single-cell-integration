"""Step 4: predict the genes, score them the way the competition does, and write a submission.

The model predicts the 64 target directions. Multiplying them by V' turns them back into 23,418 genes.

The score is a Pearson correlation per cell, averaged over cells: for each cell, how well does the
predicted pattern across its genes follow the real one? It doesn't care about scale or offset, so
anything constant per cell drops out, and a model that gets the shape right scores well even when
every value is a little low. That's why the competition used it, and why plain error can look fine
while the score is poor.
"""
import argparse, json
from pathlib import Path

import numpy as np
from pyspark.sql import functions as F

from common import log, read_arrays, session


def correlation(pred: np.ndarray, real: np.ndarray) -> np.ndarray:
    """One correlation per row."""
    p = pred - pred.mean(1, keepdims=True); r = real - real.mean(1, keepdims=True)
    bottom = np.sqrt((p ** 2).sum(1) * (r ** 2).sum(1))
    return np.divide((p * r).sum(1), bottom, out=np.zeros(len(p)), where=bottom > 0)


def main(a):
    spark = session("predict")
    W = np.fromfile(f"{a.model}/weights.f32", dtype="float32").astype(float)
    info = json.loads(Path(f"{a.model}/train.json").read_text())
    W = W.reshape(info["features"] + 1, info["targets"])
    V = np.fromfile(f"{a.reduced}/train_targets_V.f32", dtype="float32").astype(float)
    V = V.reshape(-1, info["targets"])               # genes x target directions
    log(f"weights {W.shape}, target directions {V.shape}")

    out = {}
    for name in ("train_inputs", "test_inputs"):
        X = read_arrays(spark, f"{a.reduced}/{name}")
        rows = X.collect()
        M = np.stack([np.array(r.features + [1.0]) for r in rows])
        G = (M @ W) @ V.T                            # cells x genes
        if name == "train_inputs":
            Y = read_arrays(spark, f"{a.reduced}/train_targets").collect()
            real = np.stack([np.array(r.features) for r in Y]) @ V.T
            held = np.array([r.row % a.folds == 0 for r in rows])
            c = correlation(G, real)
            out["score"] = {"all_cells": round(float(c.mean()), 4),
                            "held_out_cells": round(float(c[held].mean()), 4),
                            "cells_below_zero": int((c < 0).sum())}
            base = correlation(np.tile(real.mean(0), (len(real), 1)), real)
            out["score"]["baseline_the_average_cell"] = round(float(base.mean()), 4)
            log(json.dumps(out["score"]))
        else:
            np.save(f"{a.out}/test_predictions.npy", G.astype("float32"))
            out["test"] = {"cells": int(G.shape[0]), "genes": int(G.shape[1])}
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "score.json").write_text(json.dumps(out, indent=2))
    spark.stop()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--reduced", default="work/reduced")
    p.add_argument("--model", default="work/model")
    p.add_argument("--out", default="work/model")
    p.add_argument("--folds", type=int, default=5)
    main(p.parse_args())
