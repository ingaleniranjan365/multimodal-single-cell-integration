"""A small stand-in for the competition's data, so that the whole pipeline can be run and tested.

The real files are 90 GB and need a Kaggle account. This writes HDF5 files of the same shape and
kind, only smaller: cells whose DNA is open in some places, and gene activity that follows from it
through a handful of hidden factors, plus noise. A model that works should find those factors back.

    python pipeline/make_sample.py --cells 4000 --peaks 20000 --genes 3000
"""
import argparse
from pathlib import Path

import h5py
import numpy as np


def write(path: str, name: str, m: np.ndarray, first: int) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        g = f.create_group(name)
        g.create_dataset("block0_values", data=m.astype("float32"), compression="gzip", compression_opts=1)
        g.create_dataset("axis1", data=np.array([f"cell_{first + i}".encode() for i in range(len(m))]))


def main(a):
    rng = np.random.default_rng(a.seed)
    n, k = a.cells + a.test_cells, a.factors
    hidden = rng.standard_normal((n, k))                                  # the state of each cell
    peak_w = rng.standard_normal((k, a.peaks)) * rng.random((k, a.peaks))
    gene_w = rng.standard_normal((k, a.genes))

    open_dna = hidden @ peak_w + rng.standard_normal((n, a.peaks)) * a.noise
    cut = np.quantile(open_dna, 1 - a.filled)
    open_dna = np.where(open_dna > cut, np.log1p(np.abs(open_dna)), 0.0)  # sparse and non-negative
    genes = np.log1p(np.abs(hidden @ gene_w + rng.standard_normal((n, a.genes)) * a.noise))

    write(f"{a.out}/train_multi_inputs.h5", "train_multi_inputs", open_dna[:a.cells], 0)
    write(f"{a.out}/train_multi_targets.h5", "train_multi_targets", genes[:a.cells], 0)
    write(f"{a.out}/test_multi_inputs.h5", "test_multi_inputs", open_dna[a.cells:], a.cells)
    np.save(f"{a.out}/test_truth.npy", genes[a.cells:].astype("float32"))
    print(f"{a.cells} train and {a.test_cells} test cells, {a.peaks} peaks, {a.genes} genes, "
          f"{(open_dna > 0).mean():.1%} of the input values filled, {k} hidden factors")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cells", type=int, default=4000)
    p.add_argument("--test-cells", type=int, default=1000)
    p.add_argument("--peaks", type=int, default=20000)
    p.add_argument("--genes", type=int, default=3000)
    p.add_argument("--factors", type=int, default=40)
    p.add_argument("--filled", type=float, default=0.03)
    p.add_argument("--noise", type=float, default=1.5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="data/sample")
    main(p.parse_args())
