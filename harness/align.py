"""Cross-model linear alignment primitives.

Maps are fit on *anchor* pairs: the same stimuli run through both models.
  - ridge: closed-form ridge regression (with centring) from source to
    target space.
  - procrustes: orthogonal Procrustes (requires equal dims; both models
    here are 768-d).
  - distmatch (the zero-anchor condition): NO paired stimuli. Each space is
    PCA-whitened using only its own unpaired sample; components are matched
    by eigenvalue order and sign-aligned by projection skewness; the source
    sample is then unwhitened into the target geometry. This uses only
    distributional information, which is exactly the condition under which
    alignment is expected to fail or degrade sharply.
"""
from __future__ import annotations

import numpy as np


def fit_ridge(X, Y, alpha=10.0):
    mx, my = X.mean(0), Y.mean(0)
    Xc, Yc = X - mx, Y - my
    d = X.shape[1]
    W = np.linalg.solve(Xc.T @ Xc + alpha * np.eye(d), Xc.T @ Yc)
    return {"W": W, "mx": mx, "my": my, "kind": "ridge"}


def fit_procrustes(X, Y):
    mx, my = X.mean(0), Y.mean(0)
    Xc, Yc = X - mx, Y - my
    M = Xc.T @ Yc
    try:
        U, _, Vt = np.linalg.svd(M)
    except np.linalg.LinAlgError:
        # gesdd occasionally fails to converge on well-formed finite input;
        # fall back to the gesvd driver via scipy.
        from scipy.linalg import svd as _sp_svd
        U, _, Vt = _sp_svd(M, lapack_driver="gesvd")
    W = U @ Vt
    return {"W": W, "mx": mx, "my": my, "kind": "procrustes"}


def apply_map(m, X):
    return (X - m["mx"]) @ m["W"] + m["my"]


def _pca_whiten(X):
    mu = X.mean(0)
    Xc = X - mu
    cov = np.cov(Xc.T)
    evals, evecs = np.linalg.eigh(cov)
    order = np.argsort(evals)[::-1]
    evals, evecs = evals[order], evecs[:, order]
    evals = np.maximum(evals, 1e-10)
    return mu, evecs, evals


def fit_distmatch(X_unpaired, Y_unpaired):
    """Zero-anchor map: whiten X, match components to Y by eigenvalue
    order, align signs by skewness, unwhiten into Y's geometry."""
    mx, Vx, ex = _pca_whiten(X_unpaired)
    my, Vy, ey = _pca_whiten(Y_unpaired)
    Zx = (X_unpaired - mx) @ Vx / np.sqrt(ex)
    Zy = (Y_unpaired - my) @ Vy / np.sqrt(ey)
    skew_x = np.mean(Zx ** 3, axis=0)
    skew_y = np.mean(Zy ** 3, axis=0)
    signs = np.sign(skew_x * skew_y)
    signs[signs == 0] = 1.0
    # map: x -> whiten_x(x) * signs -> unwhiten_y
    W = (Vx / np.sqrt(ex)) @ np.diag(signs) @ (Vy * np.sqrt(ey)).T
    b = my - (mx @ W)
    return {"W": W, "mx": np.zeros_like(mx), "my": b, "kind": "distmatch",
            "_affine": True}


def apply_distmatch(m, X):
    return X @ m["W"] + m["my"]
