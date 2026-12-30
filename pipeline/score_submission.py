"""Score a submission file the way the competition does, on the stand-in data.

The competition's own test values are not public; the stand-in's are, in data/sample/_truth. This
checks that a submission has exactly the rows evaluation_ids asks for, then scores it: for each
cell, the Pearson correlation across its scored rows, averaged over every scored cell of both
tasks, and per task.

    python pipeline/score_submission.py --data data/sample --submission work/sample/submission.csv.gz
"""
import argparse
import glob
import json

import numpy as np
import pandas as pd


def score(ev: pd.DataFrame, pred: np.ndarray, real: np.ndarray) -> pd.Series:
    """Per cell, from six sums per cell, so a 65-million-row file needs no loop."""
    d = pd.DataFrame({"cell": ev.cell_id.values, "p": pred, "r": real})
    d["pp"], d["rr"], d["pr"] = d.p * d.p, d.r * d.r, d.p * d.r
    s = d.groupby("cell", sort=False).agg(n=("p", "size"), p=("p", "sum"), r=("r", "sum"),
                                          pp=("pp", "sum"), rr=("rr", "sum"), pr=("pr", "sum"))
    num = s.pr - s.p * s.r / s.n
    den = np.sqrt((s.pp - s.p ** 2 / s.n).clip(lower=0) * (s.rr - s.r ** 2 / s.n).clip(lower=0))
    return (num / den.where(den > 0)).fillna(0.0)


def main(a):
    ev = pd.read_csv(f"{a.data}/evaluation_ids.csv")
    real = np.load(f"{a.data}/_truth/evaluation_truth.npy")
    sub = pd.read_csv(a.submission).sort_values("row_id")
    assert len(sub) == len(ev) and (sub.row_id.values == ev.row_id.values).all(), "the submission's rows don't match evaluation_ids"
    assert sub.target.notna().all(), "the submission has empty predictions"
    per_cell = score(ev, sub.target.values.astype(float), real.astype(float))
    meta = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{a.data}/metadata*.csv"))]).drop_duplicates("cell_id")
    tech = meta.set_index("cell_id").technology
    by = per_cell.groupby(tech.reindex(per_cell.index).values).mean()
    out = {"score": round(float(per_cell.mean()), 5), "cells": int(len(per_cell)),
           "cite": round(float(by.get("citeseq", np.nan)), 5), "multi": round(float(by.get("multiome", np.nan)), 5)}
    print(json.dumps(out))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/sample")
    p.add_argument("--submission", required=True)
    main(p.parse_args())
