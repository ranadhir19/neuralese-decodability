"""Per-layer probes with template-family-held-out splits.

For each concept we train a logistic-regression probe (all layers) and a
small MLP probe (a layer subset) on hidden states at the concept-bearing
position. Splits hold out entire template families (synthetic corpus) so
test sentences use frames never seen in training; for the sentiment corpus
(single family) splits are random rows. We repeat over several split seeds
and report mean accuracy with a 95% t-interval across seeds, alongside the
majority-class chance rate.
"""
from __future__ import annotations

import numpy as np
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler


def family_split(families, seed, test_frac=0.30):
    rng = np.random.RandomState(seed)
    fams = np.array(sorted(set(families)))
    rng.shuffle(fams)
    n_test = max(1, int(round(len(fams) * test_frac)))
    test_fams = set(fams[:n_test].tolist())
    is_test = np.array([f in test_fams for f in families])
    return ~is_test, is_test


def random_split(n, seed, test_frac=0.30):
    rng = np.random.RandomState(seed)
    idx = rng.permutation(n)
    n_test = int(round(n * test_frac))
    is_test = np.zeros(n, dtype=bool)
    is_test[idx[:n_test]] = True
    return ~is_test, is_test


def _fit_eval(make_clf, Xtr, ytr, Xte, yte):
    scaler = StandardScaler()
    Xtr_s = scaler.fit_transform(Xtr)
    Xte_s = scaler.transform(Xte)
    clf = make_clf()
    clf.fit(Xtr_s, ytr)
    return float(clf.score(Xte_s, yte))


def _ci95(accs):
    accs = np.asarray(accs, dtype=float)
    if len(accs) < 2:
        return float(accs.mean()), 0.0
    sem = accs.std(ddof=1) / np.sqrt(len(accs))
    half = float(stats.t.ppf(0.975, len(accs) - 1) * sem)
    return float(accs.mean()), half


def probe_concept(X, y, families, seeds=(0, 1, 2, 3, 4), split_by_family=True,
                  mlp_layers=(0, 8, 12), mlp_seeds=(0, 1, 2), mlp_max_train=1500,
                  mlp=True):
    """X: [n, L, d] float array. Returns per-layer result dict."""
    y = np.asarray(y)
    classes, counts = np.unique(y, return_counts=True)
    chance = float(counts.max() / counts.sum())
    L = X.shape[1]
    layers_out = {}
    for layer in range(L):
        Xl = X[:, layer, :].astype(np.float64)
        accs = []
        for seed in seeds:
            if split_by_family:
                tr, te = family_split(families, seed)
            else:
                tr, te = random_split(len(y), seed)
            if len(set(y[tr])) < len(classes):
                continue
            accs.append(_fit_eval(
                lambda: LogisticRegression(max_iter=200, C=1.0),
                Xl[tr], y[tr], Xl[te], y[te]))
        mean, half = _ci95(accs)
        entry = {"logreg_mean": mean, "logreg_ci95": half,
                 "logreg_seeds": [round(a, 4) for a in accs]}
        if mlp and layer in mlp_layers:
            maccs = []
            for seed in mlp_seeds:
                if split_by_family:
                    tr, te = family_split(families, seed)
                else:
                    tr, te = random_split(len(y), seed)
                if len(set(y[tr])) < len(classes):
                    continue
                tr_idx = np.where(tr)[0]
                if len(tr_idx) > mlp_max_train:  # bound MLP cost; logreg uses all rows
                    tr_idx = np.random.RandomState(1000 + seed).choice(
                        tr_idx, size=mlp_max_train, replace=False)
                    tr_m = np.zeros(len(y), dtype=bool)
                    tr_m[tr_idx] = True
                else:
                    tr_m = tr
                maccs.append(_fit_eval(
                    lambda: MLPClassifier(hidden_layer_sizes=(96,),
                                          alpha=1e-3, max_iter=150,
                                          random_state=seed),
                    Xl[tr_m], y[tr_m], Xl[te], y[te]))
            mmean, mhalf = _ci95(maccs)
            entry["mlp_mean"] = mmean
            entry["mlp_ci95"] = mhalf
        layers_out[str(layer)] = entry
    return {"chance_majority": chance, "n": int(len(y)),
            "n_classes": int(len(classes)), "layers": layers_out}


def mlp_concept(X, y, families, split_by_family=True, layers=(0, 8, 12),
                seeds=(0, 1, 2), max_train=1500):
    """MLP-only pass (used as a second, mergeable stage). Returns
    {layer_str: {mlp_mean, mlp_ci95}}."""
    y = np.asarray(y)
    classes = np.unique(y)
    out = {}
    for layer in layers:
        Xl = X[:, layer, :].astype(np.float64)
        accs = []
        for seed in seeds:
            if split_by_family:
                tr, te = family_split(families, seed)
            else:
                tr, te = random_split(len(y), seed)
            if len(set(y[tr])) < len(classes):
                continue
            tr_idx = np.where(tr)[0]
            if len(tr_idx) > max_train:
                tr_idx = np.random.RandomState(1000 + seed).choice(
                    tr_idx, size=max_train, replace=False)
                tr_m = np.zeros(len(y), dtype=bool)
                tr_m[tr_idx] = True
            else:
                tr_m = tr
            accs.append(_fit_eval(
                lambda: MLPClassifier(hidden_layer_sizes=(96,), alpha=1e-3,
                                      max_iter=150, random_state=seed),
                Xl[tr_m], y[tr_m], Xl[te], y[te]))
        mean, half = _ci95(accs)
        out[str(layer)] = {"mlp_mean": mean, "mlp_ci95": half}
    return out
