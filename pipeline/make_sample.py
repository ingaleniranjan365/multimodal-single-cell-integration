"""A small stand-in for the competition's data, in the competition's own layout.

The real files are 28.84 GB and come from Kaggle. This writes the same files, with the same names,
the same HDF5 layout (pandas "fixed" format, blosc compression) and the same kinds of values, only
smaller, so that every step, and the standard solution notebook, can be run and checked anywhere:

    metadata.csv              cell_id, day, donor, cell_type, technology
    train_cite_inputs.h5      RNA per cell (genes), sparse, non-negative
    train_cite_targets.h5     140 surface proteins per cell, dense
    test_cite_inputs.h5
    test_cite_inputs_day_2_donor_104.h5, metadata_cite_day_2_donor_104.csv
                              more test cells, with their columns in another order, like the
                              competition's extra CITEseq test file
    train_multi_inputs.h5     open DNA per cell (peaks), very sparse, non-negative
    train_multi_targets.h5    RNA per cell (genes), sparse, non-negative
    test_multi_inputs.h5
    evaluation_ids.csv        row_id, cell_id, gene_id: which predictions are scored
    sample_submission.csv     row_id, target

Cells come from hidden factors, plus noise. The factors drift a little each day, so a later day is
harder to predict than the days a model was trained on, as in the competition. The test cells'
real values go to _truth/, which the competition doesn't have, so that a submission can be scored.

    python pipeline/make_sample.py --out data/sample
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

DONORS = (101, 102, 103, 104)          # the last one appears only in the test set
CELL_TYPES = ("HSC", "EryP", "NeuP", "MasP", "MkP", "BP", "MoP")


def cell_ids(rng, n):
    return [f"{x:012x}" for x in rng.integers(0, 2 ** 48, n)]


def to_hdf(path: Path, key: str, values: np.ndarray, rows, cols, col_name: str):
    df = pd.DataFrame(values.astype("float32"), index=pd.Index(rows, name="cell_id"),
                      columns=pd.Index(cols, name=col_name))
    df.to_hdf(path, key=key, mode="w", format="fixed", complib="blosc", complevel=1)


def cells_for(rng, days_donors, per_group):
    out = []
    for day, donor in days_donors:
        for _ in range(per_group):
            out.append((day, donor, CELL_TYPES[rng.integers(len(CELL_TYPES))]))
    return out


def simulate(rng, cells, k, n_in, n_out, fill_in, fill_out, noise, drift, dense_out):
    """Inputs and targets that share k hidden factors. Later days drift along one direction."""
    n = len(cells)
    days = np.array([c[0] for c in cells], dtype=float)
    donors = np.array([DONORS.index(c[1]) for c in cells])
    h = rng.standard_normal((n, k))
    shift = rng.standard_normal(k); shift /= np.linalg.norm(shift)
    h += np.outer((days - 2) * drift, shift)                       # the day effect
    h += rng.standard_normal((len(DONORS), k))[donors] * 0.3        # a donor effect
    a = rng.standard_normal((k, n_in)) * rng.random((k, n_in))
    b = rng.standard_normal((k, n_out))
    x = h @ a + rng.standard_normal((n, n_in)) * noise
    cut = np.quantile(x, 1 - fill_in, axis=1, keepdims=True)
    x = np.where(x > cut, np.log1p(np.maximum(x - cut, 0) + 1.0), 0.0)            # sparse, non-negative
    y = h @ b + rng.standard_normal((n, n_out)) * noise
    if not dense_out:
        cut = np.quantile(y, 1 - fill_out, axis=1, keepdims=True)
        y = np.where(y > cut, np.log1p(np.maximum(y - cut, 0) + 1.0), 0.0)
    return x.astype("float32"), y.astype("float32")


def main(a):
    rng = np.random.default_rng(a.seed)
    out = Path(a.out); (out / "_truth").mkdir(parents=True, exist_ok=True)
    meta, evals, truth = [], [], []

    plans = {
        # task: (train groups, test groups, extra test groups, inputs, targets, filled share in, out, dense targets)
        "cite": ([(d, o) for d in (2, 3, 4) for o in DONORS[:3]],
                 [(7, o) for o in DONORS] + [(d, DONORS[3]) for d in (2, 3, 4)],
                 [(2, DONORS[3])],
                 a.cite_genes, 140, 0.25, 1.0, True),
        "multi": ([(d, o) for d in (2, 3, 4, 7) for o in DONORS[:3]],
                  [(10, o) for o in DONORS] + [(d, DONORS[3]) for d in (2, 3, 4, 7)],
                  [],
                  a.peaks, a.multi_genes, 0.03, 0.3, False),
    }
    extra_meta = []
    for task, (train_g, test_g, extra_g, n_in, n_out, f_in, f_out, dense) in plans.items():
        n_extra = len(extra_g) * (a.per_group // 2)
        cells = (cells_for(rng, train_g, a.per_group) + cells_for(rng, test_g, a.per_group)
                 + cells_for(rng, extra_g, a.per_group // 2))
        n_train, n_main = len(train_g) * a.per_group, len(cells) - n_extra
        x, y = simulate(rng, cells, a.factors, n_in, n_out, f_in, f_out, a.noise, a.drift, dense)
        ids = cell_ids(rng, len(cells))
        tech = "citeseq" if task == "cite" else "multiome"
        meta += [(i, c[0], c[1], c[2], tech) for i, c in zip(ids[:n_main], cells[:n_main])]
        extra_meta += [(i, c[0], c[1], c[2], tech) for i, c in zip(ids[n_main:], cells[n_main:])]
        if task == "cite":
            in_cols = [f"ENSG{10_000_000_000 + j:011d}_G{j}" for j in range(n_in)]
            out_cols = [f"CD{j + 1}" for j in range(n_out)]
        else:
            in_cols = [f"chr{1 + j % 22}:{1000 + 600 * j}-{1500 + 600 * j}" for j in range(n_in)]
            out_cols = [f"ENSG{20_000_000_000 + j:011d}" for j in range(n_out)]
        to_hdf(out / f"train_{task}_inputs.h5", f"train_{task}_inputs", x[:n_train], ids[:n_train], in_cols, "gene_id")
        to_hdf(out / f"train_{task}_targets.h5", f"train_{task}_targets", y[:n_train], ids[:n_train], out_cols, "gene_id")
        to_hdf(out / f"test_{task}_inputs.h5", f"test_{task}_inputs", x[n_train:n_main], ids[n_train:n_main], in_cols, "gene_id")
        if n_extra:
            # Like the competition's extra CITEseq test file: more test cells, whose columns are listed in another
            # order, with a few missing and a few the training data doesn't have.
            keep = rng.permutation(n_in)[: int(n_in * 0.9)]
            cols = [in_cols[j] for j in keep] + [f"ENSG{30_000_000_000 + j:011d}_NEW{j}" for j in range(20)]
            vals = np.hstack([x[n_main:, keep], np.abs(rng.standard_normal((n_extra, 20))).astype("float32")])
            name = f"test_{task}_inputs_day_{extra_g[0][0]}_donor_{extra_g[0][1]}"
            to_hdf(out / f"{name}.h5", name, vals, ids[n_main:], cols, "gene_id")
        # Which test predictions are scored: every protein of every CITEseq test cell; for
        # Multiome, a random part of the test cells and of their genes.
        for i in range(n_train, len(cells)):
            if task == "cite":
                genes = np.arange(n_out)
            else:
                if rng.random() > 0.6:
                    continue
                genes = np.sort(rng.choice(n_out, int(n_out * 0.3), replace=False))
            evals += [(ids[i], out_cols[g]) for g in genes]
            truth.append(y[i, genes])
        print(f"{task}: {n_train} train and {len(cells) - n_train} test cells ({n_extra} in an extra file), {n_in} inputs "
              f"({(x > 0).mean():.1%} filled), {n_out} targets")

    columns = ["cell_id", "day", "donor", "cell_type", "technology"]
    pd.DataFrame(meta, columns=columns).to_csv(out / "metadata.csv", index=False)
    if extra_meta:
        d = extra_meta[0]
        pd.DataFrame(extra_meta, columns=columns).to_csv(out / f"metadata_cite_day_{d[1]}_donor_{d[2]}.csv", index=False)
    ev = pd.DataFrame(evals, columns=["cell_id", "gene_id"])
    ev.insert(0, "row_id", np.arange(len(ev)))
    ev.to_csv(out / "evaluation_ids.csv", index=False)
    pd.DataFrame({"row_id": ev.row_id, "target": 0.0}).to_csv(out / "sample_submission.csv", index=False)
    np.save(out / "_truth" / "evaluation_truth.npy", np.concatenate(truth).astype("float32"))
    print(f"{len(ev):,} scored predictions; the real values are in {out / '_truth'}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/sample")
    p.add_argument("--per-group", type=int, default=250, help="cells per day and donor")
    p.add_argument("--cite-genes", type=int, default=2000)
    p.add_argument("--peaks", type=int, default=20000)
    p.add_argument("--multi-genes", type=int, default=3000)
    p.add_argument("--factors", type=int, default=24)
    p.add_argument("--noise", type=float, default=1.5)
    p.add_argument("--drift", type=float, default=0.25)
    p.add_argument("--seed", type=int, default=0)
    main(p.parse_args())
