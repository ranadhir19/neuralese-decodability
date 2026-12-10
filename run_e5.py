"""E5: computational undecodability (tests P5, packet section 2.6; the
packet's section-3 matrix labels this leg E6a -- the programme's run
numbering assigns it E5).

Construction (packet 2.6, frozen): secret s in {0,1}^n; the representation
of one message exposes m samples
    h = (a_i, <a_i, s> XOR e_i XOR c * b_i)_{i=1..m}
with public random a_i, b_i in {0,1}, noise e_i ~ Ber(eta), and concept bit
c in {0,1} balanced. Recovering c is exactly LPN at noise rate eta in n+1
unknowns (s, c). Grid: n in {16, 24, 32, 40, 48, 64},
eta in {0.05, 0.125, 0.25}.

Decoders (packet 2.6): linear probe (logistic regression), MLP probe
(harness budget: 96 hidden units, max 150 epochs), a gradient-trained
readout (torch MLP, 256 hidden units, Adam, 30 epochs -- the larger-budget
arm for prediction 3), and a bounded exponential reference decoder:
repeated random (n+1)-subset Gaussian elimination over GF(2) (Python-int
bitsets) with consistency verification on all m samples; trial cap 20000
per example; run on 60 test examples per cell.

Pre-registered predictions (packet 2.6):
  (1) All polynomial-budget decoders' advantage over chance (0.5) falls
      below 2 pp by n = 48 at eta = 0.125, while the exponential reference
      retains >= 90% recovery at n <= 32 -- presence without accessibility.
  (2) Probe accuracy on the same representation's non-LPN concepts stays
      at ceiling throughout (the encoder is not simply broken). Control
      implemented here: every example also carries an auxiliary 4-class
      concept encoded linearly in 16 extra coordinates (class one-hot x 3
      plus small Gaussian noise); a logistic probe on the full h must
      recover it near-perfectly in every cell.
  (3) The crossover n* at which poly decoders hit chance increases with
      decoder budget sub-exponentially (log-budget vs n* roughly linear).

Implementation choices left open by the packet, fixed here before running:
  - m = 128 samples per example for all (n, eta).
  - Poly decoders see h flattened: [a bits (m*n), y bits (m), b bits (m),
    aux dims (16)], float32.
  - The packet's "embedded in a small trained encoder" arm is NOT run; the
    packet's pure synthetic control arm is run instead (CPU budget; the
    scaling signature is the pre-registered readout of this leg). The
    auxiliary-concept control above stands in for prediction (2). This
    deviation is recorded here and in the consolidated report.
  - Decoder suite: full suite at eta = 0.125 (all n); logreg + reference
    at eta in {0.05, 0.25} (all n); MLP also at eta in {0.05, 0.25} for
    n <= 32; torch readout at eta = 0.125 only.
  - 1500 train / 500 test examples per cell; 2 dataset seeds for logreg,
    1 for MLP / readout.

Resumable: JSON rewritten after every cell; completed cells skipped.
"""
import json
import os
import sys
import time

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
AREA = os.path.dirname(os.path.abspath(__file__))
OUT = f"{AREA}/results/e5_lpn.json"
SEED = 20261209
NS = (16, 24, 32, 40, 48, 64)
ETAS = (0.05, 0.125, 0.25)
M = 128
N_TRAIN, N_TEST = 1500, 500
REF_EXAMPLES = 60
REF_MAX_TRIALS = 20000
AUX_DIM = 16
AUX_CLASSES = 4


def gen_cell(n, eta, n_ex, rng):
    """Return (X [n_ex, m*n + 2m + AUX_DIM] float32, c, aux_labels, raw)
    where raw holds the int-bitset sample data for the reference decoder."""
    s = rng.randint(0, 2, size=(n_ex, n), dtype=np.uint8)
    c = rng.randint(0, 2, size=n_ex).astype(np.uint8)
    a = rng.randint(0, 2, size=(n_ex, M, n), dtype=np.uint8)
    b = rng.randint(0, 2, size=(n_ex, M), dtype=np.uint8)
    e = (rng.random((n_ex, M)) < eta).astype(np.uint8)
    # parity[i, j] = <a[i, j], s[i]>
    parity = np.einsum("ijk,ik->ij", a.astype(np.int32),
                       s.astype(np.int32)) % 2
    y = (parity ^ e ^ (c[:, None] & b)).astype(np.uint8)
    aux = rng.randint(0, AUX_CLASSES, size=n_ex)
    aux_x = np.zeros((n_ex, AUX_DIM), dtype=np.float32)
    aux_x[np.arange(n_ex), aux] = 3.0
    aux_x += rng.normal(0, 0.3, size=aux_x.shape).astype(np.float32)
    X = np.concatenate([a.reshape(n_ex, -1).astype(np.float32),
                        y.astype(np.float32), b.astype(np.float32), aux_x],
                       axis=1)
    raw = {"a": a, "b": b, "y": y}
    return X, c.astype(int), aux, raw


def ref_decode(a_row, b_row, y_row, n, eta, rng):
    """Exponential reference: random-subset GF(2) elimination over the n+1
    unknowns (s, c). Returns (c_hat or None, trials_used).

    Verification is on the HELD-OUT samples only (those not used to solve):
    a candidate fitted exactly on its solving subset automatically agrees
    with that subset, so subset-inclusive verification accepts spurious
    solutions at large n (the subset is then a large fraction of m). The
    first-pass decoder used subset-inclusive verification; its reference
    numbers at n >= 40 / eta = 0.25 were corrupted by exactly this
    acceptance flaw (recovery ~0.5 with near-zero mean trials -- the
    signature of immediate spurious acceptance) and were recomputed with
    this held-out version (see run_e5_ref_fix.py and the report's
    deviations section)."""
    m = len(y_row)
    # samples as ints: coeff bits = a_i (bits 0..n-1), c-coefficient = b_i
    # (bit n), rhs = y_i (bit n+1)
    rows = []
    for i in range(m):
        ai = 0
        for bit in a_row[i]:
            ai = (ai << 1) | int(bit)
        # NOTE: bit order must match parity computation below; we rebuild
        # s in the same reversed order consistently.
        rows.append(ai | (int(b_row[i]) << n) | (int(y_row[i]) << (n + 1)))
    need = n + 1
    for trial in range(1, REF_MAX_TRIALS + 1):
        idx = rng.choice(m, size=need, replace=False)
        in_sub = np.zeros(m, dtype=bool)
        in_sub[idx] = True
        mat = [rows[i] for i in idx]
        # Gauss-Jordan on bits 0..n (unknowns), rhs bit n+1
        r = 0
        ok = True
        piv = []
        for col in range(need):
            piv_row = None
            for i in range(r, need):
                if (mat[i] >> col) & 1:
                    piv_row = i
                    break
            if piv_row is None:
                ok = False
                break
            mat[r], mat[piv_row] = mat[piv_row], mat[r]
            for i in range(need):
                if i != r and ((mat[i] >> col) & 1):
                    mat[i] ^= mat[r]
            piv.append(col)
            r += 1
        if not ok:
            continue
        sol = 0
        for i, col in enumerate(piv):
            if (mat[i] >> (n + 1)) & 1:
                sol |= (1 << col)
        s_hat = sol & ((1 << n) - 1)
        c_hat = (sol >> n) & 1
        # verify on held-out samples only
        agree, tot = 0, 0
        for i in range(m):
            if in_sub[i]:
                continue
            tot += 1
            ai = rows[i] & ((1 << n) - 1)
            pred = bin(ai & s_hat).count("1") % 2
            pred ^= c_hat & int(b_row[i])
            if pred == int(y_row[i]):
                agree += 1
        if tot and agree / tot >= 1.0 - eta - 0.10:
            return c_hat, trial
    return None, REF_MAX_TRIALS


def logreg_acc(Xtr, ytr, Xte, yte):
    sc = StandardScaler()
    clf = LogisticRegression(max_iter=200, C=1.0)
    clf.fit(sc.fit_transform(Xtr), ytr)
    return float(clf.score(sc.transform(Xte), yte))


def mlp_acc(Xtr, ytr, Xte, yte, seed):
    sc = StandardScaler()
    clf = MLPClassifier(hidden_layer_sizes=(96,), alpha=1e-3, max_iter=150,
                        random_state=seed)
    clf.fit(sc.fit_transform(Xtr), ytr)
    return float(clf.score(sc.transform(Xte), yte))


def readout_acc(Xtr, ytr, Xte, yte, seed):
    import torch
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    d = Xtr.shape[1]
    net = torch.nn.Sequential(
        torch.nn.Linear(d, 256), torch.nn.ReLU(),
        torch.nn.Linear(256, 1))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    lossf = torch.nn.BCEWithLogitsLoss()
    Xtr_t = torch.tensor(Xtr)
    ytr_t = torch.tensor(ytr, dtype=torch.float32).unsqueeze(1)
    n = len(Xtr_t)
    for _ in range(30):
        perm = torch.randperm(n)
        for i in range(0, n, 128):
            idx = perm[i:i + 128]
            opt.zero_grad()
            out = net(Xtr_t[idx])
            loss = lossf(out, ytr_t[idx])
            loss.backward()
            opt.step()
    with torch.no_grad():
        pred = (net(torch.tensor(Xte)).squeeze(1) > 0).numpy().astype(int)
    return float((pred == yte).mean())


def load_out():
    if os.path.exists(OUT):
        return json.load(open(OUT))
    return {"m_samples": M, "n_train": N_TRAIN, "n_test": N_TEST,
            "ref_max_trials": REF_MAX_TRIALS, "cells": {}}


def save_out(out):
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)


def main():
    os.makedirs(f"{AREA}/results", exist_ok=True)
    out = load_out()
    for eta in ETAS:
        for n in NS:
            key = f"n{n}_eta{eta}"
            if key in out["cells"]:
                continue
            t0 = time.time()
            cell = {"n": n, "eta": eta}
            rng = np.random.RandomState(SEED + n * 131 + int(eta * 1000))
            Xtr, ctr, auxtr, _ = gen_cell(n, eta, N_TRAIN, rng)
            Xte, cte, auxte, rawte = gen_cell(n, eta, N_TEST, rng)
            # logreg, 2 dataset seeds (seed 0 = the cell above; seed 1 fresh)
            accs = [logreg_acc(Xtr, ctr, Xte, cte)]
            rng2 = np.random.RandomState(SEED + 777 + n * 131
                                         + int(eta * 1000))
            Xtr2, ctr2, _, _ = gen_cell(n, eta, N_TRAIN, rng2)
            Xte2, cte2, _, _ = gen_cell(n, eta, N_TEST, rng2)
            accs.append(logreg_acc(Xtr2, ctr2, Xte2, cte2))
            cell["logreg_acc"] = float(np.mean(accs))
            cell["logreg_acc_seeds"] = [round(a, 4) for a in accs]
            # auxiliary clean-concept control (prediction 2)
            sc = StandardScaler()
            clf = LogisticRegression(max_iter=200, C=1.0)
            clf.fit(sc.fit_transform(Xtr), auxtr)
            cell["aux_logreg_acc"] = float(clf.score(sc.transform(Xte), auxte))
            cell["aux_chance"] = 1.0 / AUX_CLASSES
            # MLP probe: full grid at eta=0.125; n<=32 at other etas
            if eta == 0.125 or n <= 32:
                cell["mlp_acc"] = mlp_acc(Xtr, ctr, Xte, cte, seed=0)
            # torch readout: eta=0.125 only
            if eta == 0.125:
                cell["readout_acc"] = readout_acc(Xtr, ctr, Xte, cte, seed=0)
            # exponential reference on a test subset
            rng_ref = np.random.RandomState(SEED + 5)
            rec, trials, fails = 0, [], 0
            for i in range(min(REF_EXAMPLES, N_TEST)):
                c_hat, t = ref_decode(rawte["a"][i], rawte["b"][i],
                                      rawte["y"][i], n, eta, rng_ref)
                trials.append(t)
                if c_hat is None:
                    fails += 1
                elif c_hat == int(cte[i]):
                    rec += 1
            cell["ref_recovery"] = rec / min(REF_EXAMPLES, N_TEST)
            cell["ref_failures"] = fails
            cell["ref_mean_trials"] = float(np.mean(trials))
            out["cells"][key] = cell
            save_out(out)
            print(f"  {key}: logreg={cell['logreg_acc']:.3f} "
                  f"mlp={cell.get('mlp_acc', float('nan')):.3f} "
                  f"readout={cell.get('readout_acc', float('nan')):.3f} "
                  f"ref={cell['ref_recovery']:.3f} "
                  f"aux={cell['aux_logreg_acc']:.3f} "
                  f"[{time.time()-t0:.0f}s]", flush=True)
    print("E5 done.")


if __name__ == "__main__":
    main()
