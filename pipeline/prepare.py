"""Step 1: the competition's HDF5 files become sparse vectors in parquet, one row per cell.

The files hold a dense block of float32: 105,942 cells by 228,942 peaks for the inputs, and the same
cells by 23,418 genes for the targets. About 98% of the input values are zero, so a sparse vector is
much smaller than the row it came from, and every later step reads parquet instead of HDF5.

Rows are read in slices, because the whole matrix is around 90 GB and a slice of 2,000 cells is 1.8 GB.
"""
import argparse, json
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401  the competition's files are compressed with a plugin codec
import numpy as np
from pyspark.ml.linalg import SparseVector
from pyspark.sql import SparkSession

from common import VECTORS, log, session


def block(f):
    """The name of the matrix inside one of the competition's files."""
    g = list(f.keys())[0]
    return f[g]["block0_values"], f[g]["axis1"]


def to_rows(values: np.ndarray, first: int, keep: float):
    out = []
    for i, row in enumerate(values):
        nz = np.nonzero(row)[0]
        if keep < 1.0 and nz.size:                       # drop the smallest values of the row
            cut = np.quantile(np.abs(row[nz]), 1 - keep)
            nz = nz[np.abs(row[nz]) >= cut]
        out.append((first + i, SparseVector(row.shape[0], nz.tolist(), row[nz].astype(float).tolist())))
    return out


def convert(spark, h5_path: str, out: str, slice_rows: int, keep: float) -> dict:
    with h5py.File(h5_path, "r") as f:
        m, ids = block(f)
        n, cols = m.shape
        log(f"{Path(h5_path).name}: {n:,} rows x {cols:,} columns")
        first, parts, filled = 0, [], 0
        while first < n:
            v = m[first:first + slice_rows]
            filled += int(np.count_nonzero(v))
            rows = to_rows(v, first, keep)
            spark.createDataFrame(rows, VECTORS).write.mode("append").parquet(out)
            first += slice_rows
            log(f"  {min(first, n):,}/{n:,}")
        cell_ids = [x.decode() if isinstance(x, bytes) else str(x) for x in ids[:]]
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    return {"rows": n, "columns": cols, "filled_share": round(filled / (n * cols), 4), "cell_ids": cell_ids}


def main(a):
    spark = session("prepare")
    meta = {}
    for name, path in (("train_inputs", a.train_inputs), ("train_targets", a.train_targets), ("test_inputs", a.test_inputs)):
        if path:
            meta[name] = convert(spark, path, f"{a.out}/{name}", a.slice, a.keep if "inputs" in name else 1.0)
    ids = {k: v.pop("cell_ids") for k, v in meta.items()}
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "matrices.json").write_text(json.dumps(meta, indent=2))
    (Path(a.out) / "cell_ids.json").write_text(json.dumps(ids))
    log(json.dumps(meta, indent=2))
    spark.stop()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--train-inputs", default="data/raw_data/train_multi_inputs.h5")
    p.add_argument("--train-targets", default="data/raw_data/train_multi_targets.h5")
    p.add_argument("--test-inputs", default="data/raw_data/test_multi_inputs.h5")
    p.add_argument("--out", default="work/matrices")
    p.add_argument("--slice", type=int, default=2000)
    p.add_argument("--keep", type=float, default=1.0, help="share of each input row's values to keep")
    main(p.parse_args())
