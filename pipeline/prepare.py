"""Step 1: the competition's files become sparse rows in parquet, one row per cell.

The HDF5 files hold dense blocks of float32. The biggest, the Multiome inputs, is 105,942 cells by
228,942 places on the DNA: 97 GB as a dense matrix, almost all of it zeros. Each cell becomes one
row that keeps only its non-zero values (their column numbers and their values), so every later
step reads a few GB of parquet instead of decompressing the HDF5 again.

The files are read in slices of rows, several slices at a time in separate processes, and each
slice is written as one parquet file. No Spark here: it is reading and writing, on one machine.

It also writes, per task:
    cells.parquet    row number, cell id, day, donor, cell type, and its part: fit, held or test
    columns.json     the input and target column names
and evaluation_ids.parquet, with the task of every scored prediction, and prepare.json, with the
sizes of everything it read.

    python pipeline/prepare.py --raw data/sample --out work/sample/matrices
"""
import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401  the competition's HDF5 files are compressed with blosc, a plugin filter
import numpy as np
import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

from common import TASKS, held_out_day, log

MAX_SLICE_BYTES = 1_000_000_000      # dense bytes read at once by one process
MAX_SLICE_ROWS = 2_000


def names(ds) -> list:
    return [x.decode() if isinstance(x, bytes) else str(x) for x in ds[:]]


def describe(path: Path):
    with h5py.File(path, "r") as f:
        key = list(f.keys())[0]
        g = f[key]
        return key, g["block0_values"].shape, names(g["axis1"]), names(g["axis0"])


def convert(job) -> dict:
    """One slice of rows: dense HDF5 in, sparse parquet out."""
    path, key, start, stop, keep, first_row, out, remap = job
    with h5py.File(path, "r") as f:
        v = f[key]["block0_values"][start:stop]
    if keep is not None:
        v = v[keep]
    r, c = np.nonzero(v)
    vals = v[r, c].astype(np.float32)
    if remap is not None:                     # a file whose columns differ: move each value to its training column
        found = remap[c] >= 0
        r, c, vals = r[found], remap[c[found]], vals[found]
        order = np.lexsort((c, r))
        r, c, vals = r[order], c[order], vals[order]
    n = v.shape[0]
    offsets = np.zeros(n + 1, dtype=np.int32)
    np.cumsum(np.bincount(r, minlength=n), out=offsets[1:])
    w = vals.astype(np.float64)
    table = pa.table({
        "row": pa.array(np.arange(first_row, first_row + n, dtype=np.int32)),
        "idx": pa.ListArray.from_arrays(pa.array(offsets), pa.array(c.astype(np.int32))),
        "val": pa.ListArray.from_arrays(pa.array(offsets), pa.array(vals)),
        "total": pa.array(np.bincount(r, weights=w, minlength=n)),
        "sumsq": pa.array(np.bincount(r, weights=w * w, minlength=n)),
    })
    pq.write_table(table, out, compression="zstd")
    return {"rows": int(n), "nonzero": int(len(vals)), "bytes": os.path.getsize(out)}


def slices(path: Path, key: str, shape, first_row: int, out_dir: Path, keep_mask=None, remap=None):
    """Jobs for one HDF5 file, and the row numbers they write."""
    rows, cols = shape
    step = int(max(64, min(MAX_SLICE_ROWS, MAX_SLICE_BYTES // (4 * cols))))
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs, row = [], first_row
    for start in range(0, rows, step):
        stop = min(start + step, rows)
        keep = None if keep_mask is None else keep_mask[start:stop]
        n = stop - start if keep is None else int(keep.sum())
        if n:
            jobs.append((str(path), key, start, stop, keep, row, str(out_dir / f"{path.stem}-{start:07d}.parquet"), remap))
        row += n
    return jobs, row


def metadata(raw: Path) -> dict:
    """cell id -> (day, donor, cell type), from metadata.csv and any extra metadata_*.csv."""
    out = {}
    for f in sorted(raw.glob("metadata*.csv")):
        t = pacsv.read_csv(f).to_pydict()
        for i, cid in enumerate(t["cell_id"]):
            out.setdefault(cid, (int(t["day"][i]), int(t["donor"][i]), str(t["cell_type"][i])))
    return out


def evaluation(raw: Path, out: Path, targets: dict) -> dict:
    """evaluation_ids.csv -> parquet, with the task of each scored prediction."""
    # Strings are read as dictionaries (each id once, plus a number per row), which keeps the
    # 65 million rows of the real file to a few hundred MB.
    t = pacsv.read_csv(raw / "evaluation_ids.csv",
                       convert_options=pacsv.ConvertOptions(auto_dict_encode=True, auto_dict_max_cardinality=10 ** 7,
                                                            column_types={"row_id": pa.int64()})).unify_dictionaries()

    def numbers(col):
        return np.concatenate([c.indices.to_numpy(zero_copy_only=False) for c in t[col].chunks])

    code = {g: 0 for g in targets["cite"]}
    code.update({g: 1 for g in targets["multi"]})
    genes = t["gene_id"].chunks[0].dictionary.to_pylist()
    task = np.array([code.get(g, -1) for g in genes], dtype=np.int8)[numbers("gene_id")]
    cells = numbers("cell_id")
    t = t.append_column("task", pa.array(task))
    pq.write_table(t, out / "evaluation_ids.parquet", compression="zstd")
    info = {"rows": t.num_rows, "unknown_targets": int((task == -1).sum())}
    for i, name in enumerate(TASKS):
        mask = task == i
        info[name] = {"rows": int(mask.sum()), "cells": int(np.unique(cells[mask]).size)}
    return info


def main(a):
    t0 = time.time()
    raw, out = Path(a.raw), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = metadata(raw)
    log(f"metadata: {len(meta):,} cells")
    report = {"files": {f.name: f.stat().st_size for f in sorted(raw.iterdir()) if f.is_file()}, "tasks": {}}
    jobs, plans, targets = [], {}, {}
    for task in TASKS:
        tr_key, tr_shape, tr_ids, in_cols = describe(raw / f"train_{task}_inputs.h5")
        y_key, y_shape, y_ids, out_cols = describe(raw / f"train_{task}_targets.h5")
        assert tr_ids == y_ids, f"{task}: inputs and targets list the cells in different orders"
        assert tr_shape[1] == len(in_cols) and y_shape[1] == len(out_cols)
        targets[task] = out_cols
        j, nxt = slices(raw / f"train_{task}_inputs.h5", tr_key, tr_shape, 0, out / task / "train_inputs")
        jobs += j
        j, _ = slices(raw / f"train_{task}_targets.h5", y_key, y_shape, 0, out / task / "train_targets")
        jobs += j
        # test cells: the main file, then any extra test file of the same task, without repeats. An extra
        # file may list its columns differently; they are matched to the training columns by name.
        seen, test_ids, extra = set(tr_ids), [], {}
        pos = {c: j for j, c in enumerate(in_cols)}
        for f in sorted(raw.glob(f"test_{task}_inputs*.h5")):
            key, shape, ids, cols = describe(f)
            remap = None
            if cols != in_cols:
                remap = np.array([pos.get(c, -1) for c in cols], dtype=np.int64)
            keep = np.array([i not in seen for i in ids])
            seen.update(ids)
            j, nxt = slices(f, key, shape, nxt, out / task / "test_inputs", keep if not keep.all() else None, remap)
            jobs += j
            test_ids += [i for i, k in zip(ids, keep) if k]
            if f.name != f"test_{task}_inputs.h5":
                extra[f.name] = {"cells": len(ids), "new_cells": int(keep.sum()), "columns": len(cols),
                                 "columns_matched_to_training": len(cols) if remap is None else int((remap >= 0).sum())}
                log(f"{f.name}: {len(ids):,} cells, {len(cols):,} columns, "
                    f"{extra[f.name]['columns_matched_to_training']:,} of them in the training inputs")
        days = [meta[c][0] for c in tr_ids]
        held = held_out_day(days)
        parts = ["held" if d == held else "fit" for d in days] + ["test"] * len(test_ids)
        all_ids = tr_ids + test_ids
        missing = sum(1 for c in all_ids if c not in meta)
        cells = pa.table({
            "row": pa.array(np.arange(len(all_ids), dtype=np.int32)),
            "cell_id": all_ids,
            "part": parts,
            "day": [meta.get(c, (-1, -1, ""))[0] for c in all_ids],
            "donor": [meta.get(c, (-1, -1, ""))[1] for c in all_ids],
            "cell_type": [meta.get(c, (-1, -1, ""))[2] for c in all_ids],
        })
        pq.write_table(cells, out / task / "cells.parquet")
        (out / task / "columns.json").write_text(json.dumps({"inputs": in_cols, "targets": out_cols}))
        by_day = {}
        for d, p in zip(cells["day"].to_pylist(), parts):
            by_day.setdefault(f"{p} day {d}", 0)
            by_day[f"{p} day {d}"] += 1
        plans[task] = {"train_cells": len(tr_ids), "test_cells": len(test_ids), "extra_test_files": extra, "inputs": len(in_cols),
                       "targets": len(out_cols), "training_days": sorted(set(days)), "held_out_day": held,
                       "cells_by_part_and_day": dict(sorted(by_day.items())), "cells_without_metadata": missing}
        log(f"{task}: {len(tr_ids):,} train and {len(test_ids):,} test cells, {len(in_cols):,} inputs, "
            f"{len(out_cols):,} targets; held-out day {held}")

    workers = a.workers or max(1, min((os.cpu_count() or 2) - 1, 6))
    log(f"converting {len(jobs)} slices with {workers} processes")
    done = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for job, res in zip(jobs, pool.map(convert, jobs)):
            task, matrix = Path(job[6]).parent.parent.name, Path(job[6]).parent.name
            d = done.setdefault((task, matrix), {"rows": 0, "nonzero": 0, "bytes": 0, "files": 0})
            for k in ("rows", "nonzero", "bytes"):
                d[k] += res[k]
            d["files"] += 1
    for (task, matrix), d in sorted(done.items()):
        cols = plans[task]["targets" if matrix == "train_targets" else "inputs"]
        d["columns"] = cols
        d["filled_share"] = round(d["nonzero"] / max(1, d["rows"] * cols), 5)
        plans[task][matrix] = d
        log(f"  {task} {matrix}: {d['rows']:,} rows, {d['filled_share']:.2%} filled, {d['bytes'] / 1e9:.2f} GB parquet")
    report["tasks"] = plans
    report["evaluation"] = evaluation(raw, out, targets)
    log(f"evaluation ids: {report['evaluation']}")
    report["seconds"] = round(time.time() - t0, 1)
    (out / "prepare.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--raw", default="data/raw_data", help="the folder with the competition's files")
    p.add_argument("--out", default="work/full/matrices")
    p.add_argument("--workers", type=int, default=0, help="processes; 0 picks from the machine")
    main(p.parse_args())
