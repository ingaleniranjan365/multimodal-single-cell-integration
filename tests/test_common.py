"""The claims the README makes about the split, the score and ridge, checked on random numbers.

    PYTHONPATH=pipeline python -m pytest tests -q
"""
import ast
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge

import common

ROOT = Path(__file__).resolve().parent.parent


def test_the_shortcut_gives_the_same_score_as_rebuilding_every_gene():
    rng = np.random.default_rng(0)
    genes, k, cells = 500, 12, 40
    V, _ = np.linalg.qr(rng.standard_normal((genes, k)))          # orthonormal directions
    real = np.maximum(rng.standard_normal((cells, genes)), 0)       # sparse-ish, non-negative
    z = rng.standard_normal((cells, k))
    long = common.per_cell_pearson(z @ V.T, real)
    short = common.per_cell_pearson_from_directions(z, real @ V, real.sum(1), (real ** 2).sum(1), V.sum(0), genes)
    assert np.abs(long - short).max() < 1e-12


def test_ridge_with_an_unshrunk_intercept_is_scikit_learns_ridge():
    rng = np.random.default_rng(1)
    X, Y = rng.standard_normal((300, 8)), rng.standard_normal((300, 5))
    X1 = np.hstack([X, np.ones((300, 1))])
    W = common.ridge(X1.T @ X1, X1.T @ Y, 7.0)
    sk = Ridge(alpha=7.0).fit(X, Y)
    assert np.allclose(W[:-1], sk.coef_.T) and np.allclose(W[-1], sk.intercept_)


def test_the_notebook_uses_the_same_split_and_score_code():
    nb = (ROOT / "notebooks/standard_solution.py").read_text()
    lib = (ROOT / "pipeline/common.py").read_text()

    def functions(src):                                   # the code of each function, docstring aside
        out = {}
        for n in ast.parse(src).body:
            if isinstance(n, ast.FunctionDef):
                body = n.body[1:] if isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant) else n.body
                out[n.name] = [ast.dump(x) for x in body]
        return out
    a, b = functions(nb), functions(lib)
    for name in ("held_out_day", "per_cell_pearson", "per_cell_pearson_from_directions"):
        assert a[name] == b[name], f"{name} differs between the notebook and common.py"
    assert "LAMBDAS = [10.0 ** e for e in range(-2, 9)]" in nb and "LAMBDAS = [10.0 ** e for e in range(-2, 9)]" in lib
