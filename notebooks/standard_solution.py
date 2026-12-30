# %% [markdown]
# # The standard solution: TruncatedSVD + Ridge, on one machine
#
# This is the approach most public notebooks of the
# [Open Problems – Multimodal Single-Cell Integration](https://www.kaggle.com/competitions/open-problems-multimodal)
# competition started from, written so it can be compared, like for like, with a Spark version of the same model:
# [ingaleniranjan365/multimodal-single-cell-integration](https://github.com/ingaleniranjan365/multimodal-single-cell-integration).
#
# **What it does, for each of the two tasks**
#
# 1. Reads the inputs in slices and keeps them sparse.
# 2. Reduces them with scikit-learn's `TruncatedSVD`, fitted on the training and test inputs together.
# 3. For Multiome, reduces the 23,418 gene targets with a second `TruncatedSVD`, fitted on the training days only.
# 4. Fits `Ridge` for all targets at once, and picks the number of directions and `alpha` on a held-out day.
# 5. Refits on every training cell and writes `submission.csv` for the rows in `evaluation_ids.csv`.
#
# **The split.** The competition's private test is a later day than any training day, so the latest day of each
# task's training data is held out to choose the model.
#
# **The score.** The competition's: per cell, the Pearson correlation between predicted and real values, averaged
# over cells. The split and the score below are the same code as the Spark pipeline's `common.py`.
#
# **Credit.** Reading the files in slices, `TruncatedSVD` on the inputs and the targets, and `Ridge` follow
# AmbrosM's public notebooks: [MSCI EDA which makes sense](https://www.kaggle.com/code/ambrosm/msci-eda-which-makes-sense),
# [MSCI CITEseq Quickstart](https://www.kaggle.com/code/ambrosm/msci-citeseq-quickstart) and
# [MSCI Multiome Quickstart](https://www.kaggle.com/code/ambrosm/msci-multiome-quickstart).
# The data is the competition's, under CC BY 4.0.

# %%
import gc
import glob
import json
import os
import resource
import shutil
import subprocess
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pacsv
import scipy.sparse as sp
import tables
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import Ridge

T0 = time.time()
found = glob.glob("/kaggle/input/**/evaluation_ids.csv", recursive=True)
DATA = os.environ.get("MSCI_DATA") or (os.path.dirname(found[0]) if found else "/kaggle/input/open-problems-multimodal")
OUT = os.environ.get("MSCI_OUT", "/kaggle/working")
K_IN, K_OUT = int(os.environ.get("MSCI_K_IN", 128)), int(os.environ.get("MSCI_K_OUT", 64))
KS_IN, KS_OUT = (16, 32, 64, 128), (8, 16, 32, 64)
TASKS = ("cite", "multi")
RESULTS = {"data": DATA}


def log(msg):
    gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    print(f"[{time.time() - T0:7.1f}s, peak {gb:4.1f} GB] {msg}", flush=True)


def machine():
    java = shutil.which("java")
    lines = subprocess.run([java, "-version"], capture_output=True, text=True).stderr.splitlines() if java else []
    ver = next((l for l in lines if "version" in l), None)
    mem = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
    disk = shutil.disk_usage("/tmp").free / 1e9
    return {"cpus": os.cpu_count(), "ram_gb": round(mem, 1), "tmp_free_gb": round(disk, 1), "java": ver}


RESULTS["machine"] = machine()
log(f"data in {DATA}; machine {RESULTS['machine']}")

# %%
# The split and the score: the same code as the Spark pipeline's common.py.

def held_out_day(training_days) -> int:
    return int(max(training_days))


def per_cell_pearson(pred: np.ndarray, real: np.ndarray) -> np.ndarray:
    """One correlation per row (cell)."""
    p = pred - pred.mean(1, keepdims=True)
    r = real - real.mean(1, keepdims=True)
    num = (p * r).sum(1)
    den = np.sqrt((p * p).sum(1) * (r * r).sum(1))
    return np.where(den > 0, num / np.where(den > 0, den, 1.0), 0.0)


def per_cell_pearson_from_directions(z, y_dirs, y_sum, y_sumsq, col_sums, n_genes):
    """The same score, for predictions that are a sum of orthonormal target directions."""
    n = float(n_genes)
    s_pr = (z * y_dirs).sum(1)
    s_pp = (z * z).sum(1)
    s_p = z @ col_sums
    num = s_pr - s_p * y_sum / n
    var_p = s_pp - s_p ** 2 / n
    var_r = y_sumsq - y_sum ** 2 / n
    den = np.sqrt(np.clip(var_p, 0, None) * np.clip(var_r, 0, None))
    return np.where(den > 0, num / np.where(den > 0, den, 1.0), 0.0)


LAMBDAS = [10.0 ** e for e in range(-2, 9)]   # 0.01 ... 100,000,000; widened if the best is at an edge

# %%
def read_h5(path, sparse=True, columns=None, chunk_bytes=1_000_000_000):
    """A competition HDF5 file, in slices of rows; kept sparse unless asked otherwise.
    With columns given, a file that lists its columns differently is matched to them by name."""
    with tables.open_file(path, "r") as f:
        node = f.list_nodes("/")[0]
        rows, cols = node.block0_values.shape
    step = int(max(64, min(2000, chunk_bytes // (4 * cols))))
    parts, ids = [], []
    for start in range(0, rows, step):
        df = pd.read_hdf(path, start=start, stop=min(start + step, rows))
        if columns is not None and list(df.columns) != columns:
            df = df.reindex(columns=columns, fill_value=0.0)
        columns = list(df.columns) if columns is None else columns
        ids += list(df.index)
        v = df.values.astype(np.float32, copy=False)
        parts.append(sp.csr_matrix(v) if sparse else v.copy())
        del df, v
    m = sp.vstack(parts, format="csr") if sparse else np.vstack(parts)
    del parts
    gc.collect()
    return m, ids, columns


meta = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{DATA}/metadata*.csv"))]).drop_duplicates("cell_id")
meta = meta.set_index("cell_id")
log(f"metadata: {len(meta):,} cells")

# %%
def best_lambda(score_of):
    """Score every alpha; while the best is at an edge of the grid and still rising, keep going that way."""
    scores = {lam: score_of(lam) for lam in LAMBDAS}
    for _ in range(4):
        lo, hi = sorted(scores)[:2], sorted(scores)[-2:]
        if scores[lo[0]] > scores[lo[1]] + 1e-5:
            new = lo[0] / 10
        elif scores[hi[1]] > scores[hi[0]] + 1e-5:
            new = hi[1] * 10
        else:
            break
        scores[new] = score_of(new)
    return max(scores, key=scores.get), scores


def run_task(task):
    t0 = time.time()
    multi = task == "multi"
    X_tr, tr_ids, in_cols = read_h5(f"{DATA}/train_{task}_inputs.h5")
    X_te, te_ids, seen = [], [], set(tr_ids)
    for f in sorted(glob.glob(f"{DATA}/test_{task}_inputs*.h5")):
        m, ids, _ = read_h5(f, columns=in_cols)
        keep = np.array([i not in seen for i in ids])
        seen.update(ids)
        X_te.append(m[keep]); te_ids += [i for i, k in zip(ids, keep) if k]
    X_te = sp.vstack(X_te, format="csr")
    log(f"{task}: inputs {X_tr.shape} train, {X_te.shape} test, {X_tr.nnz / np.prod(X_tr.shape):.2%} filled")
    svd_in = TruncatedSVD(n_components=K_IN, algorithm="randomized", n_iter=5, random_state=0)
    t = time.time()
    Z = svd_in.fit_transform(sp.vstack([X_tr, X_te], format="csr"))
    svd_in_seconds = time.time() - t
    n_tr = X_tr.shape[0]
    del X_tr, X_te
    gc.collect()
    X, X_test = Z[:n_tr].astype(np.float64), Z[n_tr:].astype(np.float64)
    log(f"{task}: TruncatedSVD of the inputs, k={K_IN}, in {svd_in_seconds:.0f}s")

    Y, y_ids, out_cols = read_h5(f"{DATA}/train_{task}_targets.h5", sparse=multi)
    assert y_ids == tr_ids, "inputs and targets list the cells in different orders"
    days = meta.loc[tr_ids, "day"].values
    held = days == held_out_day(days)
    donors = meta.loc[tr_ids, "donor"].values
    if multi:
        svd_out = TruncatedSVD(n_components=K_OUT, algorithm="randomized", n_iter=5, random_state=0)
        t = time.time()
        svd_out.fit(Y[~held])                       # target directions from the training days only
        svd_out_seconds = time.time() - t
        V = svd_out.components_.T.astype(np.float64)   # genes x k_out, orthonormal columns
        Yd = np.asarray(Y @ V)                          # every training cell in those directions
        y_sum = np.asarray(Y.sum(1)).ravel()
        y_sumsq = np.asarray(Y.multiply(Y).sum(1)).ravel()
        col_sums = V.sum(0)
        log(f"{task}: TruncatedSVD of the targets, k={K_OUT}, in {svd_out_seconds:.0f}s")
    else:
        Yd = Y.astype(np.float64)

    def fit(ki, ko, lam, rows):
        return Ridge(alpha=lam).fit(X[rows][:, :ki], Yd[rows][:, :ko])

    def score(model, ki, ko, rows):
        Zp = model.predict(X[rows][:, :ki])
        if multi:
            return per_cell_pearson_from_directions(Zp, Yd[rows][:, :ko], y_sum[rows], y_sumsq[rows], col_sums[:ko], len(out_cols))
        return per_cell_pearson(Zp, Yd[rows])

    table = []
    for ki in sorted({k for k in KS_IN if k <= K_IN} | {K_IN}):
        for ko in (sorted({k for k in KS_OUT if k <= K_OUT} | {K_OUT}) if multi else [Yd.shape[1]]):
            lam, scores = best_lambda(lambda lam: float(score(fit(ki, ko, lam, ~held), ki, ko, held).mean()))
            table.append({"k_in": ki, "k_out": ko if multi else None, "lambda": lam, "held_out_score": round(scores[lam], 5)})
            log(f"  {ki:>3} input, {ko:>3} target directions: alpha {lam:g}, score {scores[lam]:.4f}")
    best = max(table, key=lambda r: r["held_out_score"])
    ki, lam = best["k_in"], best["lambda"]
    ko = best["k_out"] or Yd.shape[1]
    model = fit(ki, ko, lam, ~held)
    per_cell = score(model, ki, ko, held)
    out = {"fit_cells": int((~held).sum()), "held_out_cells": int(held.sum()), "held_out_day": held_out_day(days),
           "grid": table, "chosen": {"k_in": ki, "k_out": ko if multi else None, "lambda": lam},
           "held_out_score": round(float(per_cell.mean()), 5),
           "held_out_score_by_donor": {str(int(d)): round(float(per_cell[donors[held] == d].mean()), 5) for d in np.unique(donors[held])},
           "score_on_the_fit_days": round(float(score(model, ki, ko, ~held).mean()), 5),
           "svd_inputs_seconds": round(svd_in_seconds, 1)}
    if multi:
        out["svd_targets_seconds"] = round(svd_out_seconds, 1)
        # the long way, for the model that is kept: every gene of every held-out cell
        hi = np.where(held)[0]
        Zh = model.predict(X[hi][:, :ki])
        long, base = [], []
        mean = np.asarray(Y[np.where(~held)[0]].mean(0)).ravel()
        for s in range(0, len(hi), 2000):
            real = Y[hi[s:s + 2000]].toarray().astype(np.float64)
            long.append(per_cell_pearson(Zh[s:s + 2000] @ V[:, :ko].T, real))
            base.append(per_cell_pearson(np.tile(mean, (len(real), 1)), real))
        out["held_out_score_rebuilt_from_all_genes"] = round(float(np.concatenate(long).mean()), 5)
        out["baseline_average_cell"] = round(float(np.concatenate(base).mean()), 5)
    else:
        mean = Yd[~held].mean(0)
        out["baseline_average_cell"] = round(float(per_cell_pearson(np.tile(mean, (int(held.sum()), 1)), Yd[held]).mean()), 5)

    # refit on every training cell, for the test predictions
    final = Ridge(alpha=lam).fit(X[:, :ki], Yd[:, :ko])
    Zt = final.predict(X_test[:, :ki])
    out["seconds"] = round(time.time() - t0, 1)
    log(f"{task}: chose {ki} input{'' if not multi else f', {ko} target'} directions, alpha {lam:g}: held-out score "
        f"{out['held_out_score']:.4f} (average cell {out['baseline_average_cell']:.4f}, fit days {out['score_on_the_fit_days']:.4f})")
    pred = {"cells": {c: i for i, c in enumerate(te_ids)}, "Z": Zt, "V": V[:, :ko] if multi else None,
            "columns": {g: j for j, g in enumerate(out_cols)}, "fallback": Yd[:, :ko].mean(0)}
    del X, X_test, Y, Yd
    gc.collect()
    return out, pred


preds = {}
for task in TASKS:
    RESULTS[task], preds[task] = run_task(task)

# %%
ev = pd.read_csv(f"{DATA}/evaluation_ids.csv", dtype={"row_id": np.int64, "cell_id": "category", "gene_id": "category"})
log(f"evaluation ids: {len(ev):,} rows")
cell_codes, gene_codes = ev.cell_id.cat.codes.values, ev.gene_id.cat.codes.values
target = np.full(len(ev), np.nan, dtype=np.float32)
weights = {}
for task in TASKS:
    p = preds[task]
    g_all = np.array([p["columns"].get(g, -1) for g in ev.gene_id.cat.categories])[gene_codes]
    rows = np.where(g_all >= 0)[0]
    c_of = np.array([p["cells"].get(c, -1) for c in ev.cell_id.cat.categories])[cell_codes[rows]]
    weights[task] = int(np.unique(cell_codes[rows]).size)
    RESULTS[task]["cells_without_inputs"] = int(np.unique(cell_codes[rows][c_of < 0]).size)
    for s in range(0, len(rows), 2_000_000):
        r, c, g = rows[s:s + 2_000_000], c_of[s:s + 2_000_000], g_all[rows[s:s + 2_000_000]]
        z = np.where((c >= 0)[:, None], p["Z"][np.clip(c, 0, None)], p["fallback"])
        target[r] = np.einsum("ij,ij->i", z, p["V"][g]) if p["V"] is not None else z[np.arange(len(r)), g]
    log(f"{task}: {len(rows):,} predictions for {weights[task]:,} cells")
assert not np.isnan(target).any(), "some scored rows got no prediction"
pacsv.write_csv(pa.table({"row_id": ev.row_id.values, "target": np.round(target, 5)}), f"{OUT}/submission.csv")
RESULTS["submission_rows"] = int(len(ev))
RESULTS["held_out_combined"] = round(sum(weights[t] * RESULTS[t]["held_out_score"] for t in TASKS) / sum(weights.values()), 5)
RESULTS["combined_weights_scored_test_cells"] = weights
RESULTS["seconds"] = round(time.time() - T0, 1)
RESULTS["peak_memory_gb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 1)
with open(f"{OUT}/standard-results.json", "w") as f:
    json.dump(RESULTS, f, indent=2)
log(f"wrote {OUT}/submission.csv: {len(ev):,} rows")

# %%
summary = {t: {k: RESULTS[t][k] for k in ("held_out_score", "baseline_average_cell", "score_on_the_fit_days", "chosen", "seconds")}
           for t in TASKS}
print(json.dumps({"held_out_combined": RESULTS["held_out_combined"], **summary, "seconds": RESULTS["seconds"],
                  "peak_memory_gb": RESULTS["peak_memory_gb"], "machine": RESULTS["machine"]}, indent=1))
