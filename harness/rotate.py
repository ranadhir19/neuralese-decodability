"""Orthogonal-rotation experiment primitives (E3).

A fixed random orthogonal transform Q is applied to one model's
representations (h -> hQ). Theory: any linear probe can absorb Q into its
weights, so probe accuracy should be invariant; but the *identity* of
individual dimensions is destroyed — a dimension's top-activating examples
in the rotated basis are mixtures, so per-dimension interpretations fit in
one basis should not transfer to the other. We quantify non-transfer by,
for each original dimension j, the best Jaccard overlap between its
top-k activating-example set and any rotated dimension's top-k set
(identity control: Q = I gives overlap 1.0 by construction; chance is ~k/n).
"""
from __future__ import annotations

import numpy as np


def random_orthogonal(d: int, seed: int = 0) -> np.ndarray:
    rng = np.random.RandomState(seed)
    A = rng.randn(d, d)
    Q, R = np.linalg.qr(A)
    Q *= np.sign(np.diag(R))  # Haar-ish sign correction
    return Q


def topk_sets(X: np.ndarray, k: int) -> list[set]:
    """Per-dimension set of the k row indices with the largest activation."""
    idx = np.argpartition(-X, k, axis=0)[:k]
    return [set(idx[:, j].tolist()) for j in range(X.shape[1])]


def best_jaccard_report(X_orig: np.ndarray, X_rot: np.ndarray, k: int = 20,
                        dims: np.ndarray | None = None) -> dict:
    sets_o = topk_sets(X_orig, k)
    sets_r = topk_sets(X_rot, k)
    if dims is None:
        dims = np.arange(X_orig.shape[1])
    best = []
    for j in dims:
        s = sets_o[j]
        bj = 0.0
        for t in sets_r:
            inter = len(s & t)
            if inter:
                bj = max(bj, inter / (2 * k - inter))
        best.append(bj)
    best = np.array(best)
    # max |correlation| of each original dim's activation series with any
    # rotated dim's series (how concentrated the mixing is)
    Xo = (X_orig - X_orig.mean(0))
    Xr = (X_rot - X_rot.mean(0))
    Xo /= (np.linalg.norm(Xo, axis=0) + 1e-12)
    Xr /= (np.linalg.norm(Xr, axis=0) + 1e-12)
    C = np.abs(Xo.T @ Xr)
    maxcorr = C.max(axis=1)
    return {"mean_best_jaccard": float(best.mean()),
            "median_best_jaccard": float(np.median(best)),
            "frac_dims_jaccard_ge_0.5": float((best >= 0.5).mean()),
            "mean_max_abs_corr": float(maxcorr[dims].mean()),
            "chance_jaccard_approx": float(k / X_orig.shape[0])}
