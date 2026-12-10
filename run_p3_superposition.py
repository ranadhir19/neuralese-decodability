#!/usr/bin/env python
"""P3 SUPERPOSITION leg -- packet section 3 matrix row "E4" (tests P3).
(E1-E3 ran as run_e1/run_e2/run_e3_rotate; the E4/E5/E6 slots were taken by
run_e4 (P4), run_e5 (P5), run_e6 (P6), so the P3 leg -- packet row E4 -- runs
here under its proposition name to keep the mapping unambiguous.)

Packet P3 (section 2.4), pre-registered predictions:
  (1) The empirical 50%-recovery contour of the best decoder (Leg 1:
      synthetic Gaussian superposition, OMP / LASSO / SAE) tracks the
      Donoho-Tanner curve rho_DT(delta) with MAD <= 0.05 in k/d across the
      swept (delta, rho) grid.
  (2) In Leg 2 (SAEs trained on Pythia-160m representations of a controlled
      synthetic corpus with planted features at swept load), recovery
      correlation falls from >= 0.8 to <= 0.3 across a <= 2x change in
      effective load, and the transition location is within a factor 2 of
      the Leg-1 boundary at matched load.
  Kill/falsifier: smooth linear degradation with no trackable contour
  (Leg 1), or no transition region across an 8x load range (Leg 2),
  falsifies the phase-transition claim for P3. Leg-1 success with Leg-2
  failure falsifies only the transfer conjecture (boundary synthetic-only).

Implementation choices the packet leaves open (fixed here, before running):
  * Leg 1: n = 512; delta in {0.1,...,0.9} (d = round(delta*n)); rho = k/d
    on {0.05, 0.10, ..., 0.70}; 30 trials per cell; ONE Gaussian matrix W
    (entries N(0, 1/d)) per (n, d) shared by every decoder and trial at
    that delta (the SAE arm requires a fixed W; DT's own experiments used
    few matrices per point). z: exactly-k support, signed N(0,1) nonzeros.
    Noiseless (eta = 0): the DT curve is the noiseless l1 transition.
  * Success ("exact recovery" operationalised): relative L2 error
    ||z_hat - z|| / ||z|| <= 0.01.
  * Decoders: OMP with oracle k (sklearn OrthogonalMatchingPursuit);
    LASSO in its basis-pursuit limit -- sklearn Lasso at alpha = 3e-6 with
    least-squares debiasing on the selected support (calibration runs,
    recorded in RESULTS_P3.md, showed this tracks the exact-LP transition:
    exact recovery at rho = 0.25 and 0.36, failure at 0.42, for
    delta = 0.5 where rho_DT = 0.386). Exact basis pursuit via LP
    (scipy linprog/HiGHS, split-variable form) runs as a VALIDATION ARM
    on the cells bracketing each delta's LASSO transition, 12 trials/cell.
    SAE: m = 2n units, trained per (n, d) on a k-mixture over that delta's
    rho grid; per-feature readout = OLS on the top-2 calibration-matched
    units (fit on 600 calibration samples, evaluated on the grid trials).
    SAE variant chosen by a pre-sweep pilot at d = 256, scored at the
    recoverable operating points rho = 0.15 / 0.25, over L1 coefficients
    {3e-4, 1e-3, 3e-3} and a TopK variant (Gao et al. 2024) with
    k-hat = mean k of the training mixture, then frozen. (Calibration
    record: the plain L1 recipe did not sparsify on this signed,
    moderately dense mixture at any lambda in a 300x range -- L0 stayed
    in the hundreds of 1024 units and the learned dictionary did not
    align with the ground truth (mean best |cos| ~ 0.2); the pilot's
    measured choice governs. The per-(n, d) dictionary-recovery
    diagnostic is recorded in the results either way.)
  * rho_DT(delta): Donoho-Tanner weak threshold in its exact
    statistical-dimension form (Amelunxen et al. 2014): sd(k, n) =
    min_{tau>=0} k(1+tau^2) + (n-k) * 2[(1+tau^2) Phi_bar(tau) - tau phi(tau)];
    rho_DT solves sd(rho*delta*n, n) = delta*n. Verified scale-free
    (identical at n = 512 and n = 100,000): rho_DT = 0.189 / 0.267 /
    0.386 / 0.534 / 0.678 at delta = 0.1 / 0.25 / 0.5 / 0.75 / 0.9.
  * Empirical rho50 per (delta, decoder): linear interpolation of the
    recovery rate in rho; MAD computed over deltas where rho50 is defined
    for both the decoder and the DT curve.
  * Leg 2: planted-feature corpus on Pythia-160m (d = 768). Feature
    inventory: GPT-NeoX tokens matching ^ [a-z]{3,10}$ (leading space,
    lowercase alpha), nested across loads. Loads n in
    {384, 768, 1536, 3072} features (n/d = 0.5 .. 4, an 8x range);
    K = 16 features active per sentence (rho = K/d = 0.0208 fixed);
    sentence template "List: w1 ... w16" (comma-free, ~19 tokens).
    Supports built by repeated shuffled passes over the inventory so
    every feature appears a balanced number of times. Splits per load:
    1200 train / 300 calibration / test sized for >= 8 occurrences per
    feature. (Design revised after infrastructure failures -- an
    OOM-kill at batch 128 and forward throughput of a few tokens/s on
    the contended shared host made the original K = 32, 82-token
    template, 3500-sentence, 5-load design infeasible; the revision
    preserves the packet's structure, metric and 8x load range. Full
    record in RESULTS_P3.md.)
    Pilot A (substrate): at n = 384, multi-output ridge (alpha = 1.0)
    readouts over layer {0, 6, 8, 10} x position {last-token,
    mean-pooled}; best by mean per-feature test correlation is frozen
    for the sweep.
    SAE: dictionary size m = n (the packet's "varying dictionary size m"),
    per-coordinate standardisation, variant from Pilot B at n = 1536 --
    L1 (lambda = 1e-3) vs TopK (k-hat = K, the known per-sentence
    activity count) -- by calibration recovery, frozen for all loads. Recovery per feature = correlation of the
    calibration-matched unit (matched by |corr| on calibration, sign from
    calibration) with the feature's ground-truth activity on test.
  * Prediction (2)'s "Leg-1 boundary at matched load" is operationalised
    with a matched CONTROL arm: the identical SAE pipeline on purely
    additive mixtures h = W_emb z of the SAME features through Pythia's
    own token-embedding matrix (no transformer forward pass). The
    transition loads L* (load where mean recovery crosses 0.55) of the
    real and control arms are compared against the factor-2 clause. The
    information-theoretic DT load for Leg 2's parameters (rho = 0.0417)
    is computed and reported alongside (it lies far outside the sweep;
    see RESULTS_P3.md).
  * Verdict grading: Leg-1 MAD <= 0.05 -> prediction (1) confirmed; a
    sharp contour exists but MAD > 0.05 -> partially confirmed; no
    trackable contour -> falsified. Analogous grading for Leg 2.

Resumable: results/p3_superposition.json rewritten after every cell;
completed cells are skipped on relaunch. $0, local CPU only.
"""
import argparse
import json
import os
import sys
import time
import warnings
import zlib

import numpy as np

warnings.filterwarnings("ignore")

BASE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(BASE, "results", "p3_superposition.json")
CACHE = os.path.join(BASE, "cache")
SEED = 20261209

# ---------------- Leg 1 constants ----------------
N1 = 512
DELTAS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
RHOS = [round(0.05 * i, 2) for i in range(1, 15)]  # 0.05 .. 0.70
TRIALS1 = 30
SUCC_TOL = 0.01
LASSO_ALPHA = 3e-6
SAE1_TRAIN = 6000
SAE1_CAL = 600
SAE1_STEPS = 800

# ---------------- Leg 2 constants ----------------
# REVISED after two infrastructure failures (recorded in RESULTS_P3.md):
# the first leg2pilot run was OOM-killed (batch 128 hidden states on the
# 6 GB shared host), and forward-pass throughput on the contended host
# (load average 6-9 on a 1.5-CPU cell) made the original design
# (K = 32, comma template = 82 tokens/sentence, 3500 sentences x 5 loads
# ~ 1.4M tokens) infeasible. The design below keeps the packet's
# structure -- planted features at swept load over an 8x range, SAE
# recovery correlation as the metric -- at ~0.19M tokens total:
# K = 16 active features per sentence (rho = K/d = 0.0208), comma-free
# carrier "List: w1 ... w16" (~19 tokens/sentence), loads
# {384, 768, 1536, 3072} (n/d = 0.5 .. 4, the full 8x range), splits
# 1200 train / 300 calibration / test sized for >= 8 occurrences per
# feature. Pilot A uses a reduced sentence set at n = 384.
MODEL = "EleutherAI/pythia-160m"
LOADS = [384, 768, 1536, 3072]
K_ACTIVE = 16
N_TRAIN2, N_CAL2 = 1200, 300
PILOT_LAYERS = [6, 8, 10]


def n_test2(n_feat):
    return max(500, int(np.ceil(8 * n_feat / K_ACTIVE)))


def rng_for(key):
    return np.random.RandomState((zlib.crc32(key.encode()) ^ SEED) & 0xFFFFFFFF)


def load_state():
    if os.path.exists(RES):
        with open(RES) as f:
            return json.load(f)
    return {}


def save_state(st):
    tmp = RES + ".tmp"
    with open(tmp, "w") as f:
        json.dump(st, f, indent=1)
    os.replace(tmp, RES)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------- Donoho-Tanner curve (statistical dimension) ----------------
from scipy.stats import norm as _norm
from scipy.optimize import minimize_scalar


def _psi(tau):
    return 2.0 * ((1 + tau * tau) * (1 - _norm.cdf(tau)) - tau * _norm.pdf(tau))


def stat_dim(k, n):
    def obj(tau):
        return k * (1 + tau * tau) + (n - k) * _psi(tau)
    r = minimize_scalar(obj, bounds=(0, 6), method="bounded",
                        options={"xatol": 1e-3})
    return float(r.fun)


def rho_dt(delta, n=512):
    lo, hi = 1e-4, delta * 0.999
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if stat_dim(mid * n, n) < delta * n:
            lo = mid
        else:
            hi = mid
    return float(lo / delta)


def rho50_from_rates(rhos, rates):
    """First downward crossing of 0.5, linearly interpolated."""
    for i in range(len(rhos) - 1):
        if rates[i] >= 0.5 >= rates[i + 1]:
            if rates[i] == rates[i + 1]:
                return float(rhos[i])
            f = (rates[i] - 0.5) / (rates[i] - rates[i + 1])
            return float(rhos[i] + f * (rhos[i + 1] - rhos[i]))
    return None


# ---------------- SAE (shared) ----------------
def train_sae(X, m, lam, steps, batch, lr, seed, tag="", topk=None):
    """Vanilla L1 SAE (lam given) or TopK SAE (topk given; Gao et al. 2024
    variant). The TopK arm exists because calibration runs for this leg
    (recorded in RESULTS_P3.md) showed the L1 recipe failing to sparsify
    on the signed, moderately dense synthetic mixture across a 300x
    lambda range; the pilot selects the variant by measured recovery."""
    import torch
    torch.set_num_threads(2)
    rng = np.random.RandomState(seed)
    mu = X.mean(axis=0)
    sd = X.std(axis=0) + 1e-8
    Xs = ((X - mu) / sd).astype(np.float32)
    Xt = torch.tensor(Xs)
    N, d = Xs.shape
    g = torch.Generator().manual_seed(seed)
    W_dec = torch.randn(m, d, generator=g)
    with torch.no_grad():
        W_dec /= W_dec.norm(dim=1, keepdim=True) + 1e-8
    W_enc = W_dec.T.clone() * 0.5 if topk else torch.randn(d, m, generator=g) * (1.0 / np.sqrt(d))
    b_enc = torch.full((m,), -0.1) if topk else torch.zeros(m)
    b_dec = torch.zeros(d)
    for p in (W_enc, W_dec, b_enc, b_dec):
        p.requires_grad_(True)
    opt = torch.optim.Adam([W_enc, W_dec, b_enc, b_dec], lr=lr)
    for step in range(steps):
        idx = torch.tensor(rng.choice(N, size=min(batch, N), replace=False))
        xb = Xt[idx]
        pre = xb @ W_enc + b_enc
        if topk:
            thr = torch.topk(pre, topk, dim=1).values[:, -1:]
            a = torch.where(pre >= thr, torch.relu(pre), torch.zeros_like(pre))
            loss = ((a @ W_dec + b_dec - xb) ** 2).sum(dim=1).mean()
        else:
            a = torch.relu(pre)
            loss = ((a @ W_dec + b_dec - xb) ** 2).sum(dim=1).mean() \
                + lam * a.sum(dim=1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            W_dec /= W_dec.norm(dim=1, keepdim=True) + 1e-8
    with torch.no_grad():
        pre_all = Xt @ W_enc + b_enc
        A_t = torch.relu(pre_all)
        if topk:
            thr = torch.topk(pre_all, topk, dim=1).values[:, -1:]
            A_t = torch.where(pre_all >= thr, A_t, torch.zeros_like(A_t))
        A = A_t.numpy()
    dead = float((A.max(axis=0) <= 0).mean())
    log(f"  SAE[{tag}] m={m} lam={lam} topk={topk} steps={steps} "
        f"dead_frac={dead:.3f} final_loss={float(loss):.4f}")
    return {"W_enc": W_enc.detach().numpy(), "b_enc": b_enc.detach().numpy(),
            "W_dec": W_dec.detach().numpy(), "mu": mu, "sd": sd,
            "dead_frac": dead, "topk": topk}


def sae_encode_np(W_enc, b_enc, mu, sd, X, topk=None):
    Xs = (X - mu) / sd
    pre = Xs @ W_enc + b_enc
    A = np.maximum(pre, 0.0)
    if topk:
        idx = np.argpartition(-pre, topk, axis=1)[:, :topk]
        mask = np.zeros_like(pre, dtype=bool)
        rows = np.arange(pre.shape[0])[:, None]
        mask[rows, idx] = True
        A = np.where(mask, A, 0.0)
    return A


def sae_encode(model, X):
    return sae_encode_np(model["W_enc"], model["b_enc"], model["mu"],
                         model["sd"], X, model.get("topk"))


def corr_matrix(A, Z):
    """Pearson corr between columns of A (units) and columns of Z (features).
    Returns (m, n) array; columns of Z with zero variance give 0."""
    Az = (A - A.mean(axis=0)) / (A.std(axis=0) + 1e-12)
    Zz = (Z - Z.mean(axis=0)) / (Z.std(axis=0) + 1e-12)
    return (Az.T @ Zz) / A.shape[0]


# ---------------- Leg 1 decoders ----------------
def solve_omp(W, h, k):
    from sklearn.linear_model import OrthogonalMatchingPursuit
    m = OrthogonalMatchingPursuit(n_nonzero_coefs=k).fit(W, h)
    return m.coef_


def solve_lasso_debias(W, h):
    from sklearn.linear_model import Lasso
    las = Lasso(alpha=LASSO_ALPHA, max_iter=5000, tol=1e-7).fit(W, h)
    S = np.flatnonzero(np.abs(las.coef_) > 1e-8)
    zh = np.zeros(W.shape[1])
    if 0 < len(S) <= W.shape[0]:
        coef, *_ = np.linalg.lstsq(W[:, S], h, rcond=None)
        zh[S] = coef
    return zh


def solve_lp(W, h):
    from scipy.optimize import linprog
    from scipy import sparse
    n = W.shape[1]
    Aeq = sparse.hstack([sparse.csr_matrix(W), -sparse.csr_matrix(W)]).tocsc()
    res = linprog(np.ones(2 * n), A_eq=Aeq, b_eq=h,
                  bounds=[(0, None)] * (2 * n), method="highs")
    if not res.success:
        return None
    return res.x[:n] - res.x[n:]


def make_z(rng, n, k):
    z = np.zeros(n)
    idx = rng.choice(n, size=k, replace=False)
    z[idx] = rng.randn(k)
    return z


def leg1_W(n, d):
    return rng_for(f"W|{n}|{d}").randn(d, n) / np.sqrt(d)


def sae1_readout_fit(A_cal, Z_cal):
    """Per feature: top-2 units by |corr| on calibration; OLS coefficients."""
    C = corr_matrix(A_cal, Z_cal)  # (m, n)
    n = Z_cal.shape[1]
    fits = []
    for i in range(n):
        top = np.argsort(-np.abs(C[:, i]))[:2]
        Xc = np.column_stack([A_cal[:, top], np.ones(len(A_cal))])
        coef, *_ = np.linalg.lstsq(Xc, Z_cal[:, i], rcond=None)
        fits.append((top.tolist(), coef.tolist()))
    return fits


def sae1_predict(fits, A):
    n = len(fits)
    Z = np.zeros((A.shape[0], n))
    for i, (top, coef) in enumerate(fits):
        Z[:, i] = A[:, top] @ np.asarray(coef[:len(top)]) + coef[-1]
    return Z


def _pilot1_score(mdl, W):
    """Score an SAE variant at recoverable operating points (rho = 0.15,
    0.25 at d = 256; rho_DT(0.5) = 0.386): readout fitted on mixture
    calibration (as in the sweep), scored by exact-ish rate at tol 0.05
    plus a soft term (1 - median relative error)."""
    d = W.shape[0]
    ks = [max(1, int(round(r * d))) for r in RHOS]
    rng = rng_for("pilot1|cal")
    Z_cal = np.stack([make_z(rng, N1, int(rng.choice(ks)))
                      for _ in range(SAE1_CAL)])
    fits = sae1_readout_fit(sae_encode(mdl, Z_cal @ W.T), Z_cal)
    score, parts = 0.0, {}
    for rho in (0.15, 0.25):
        k = int(round(rho * d))
        rng = rng_for(f"pilot1|test|{k}")
        Z_te = np.stack([make_z(rng, N1, k) for _ in range(60)])
        pred = sae1_predict(fits, sae_encode(mdl, Z_te @ W.T))
        rel = np.linalg.norm(pred - Z_te, axis=1) / np.linalg.norm(Z_te, axis=1)
        parts[rho] = {"rate05": float((rel <= 0.05).mean()),
                      "med_rel": float(np.median(rel))}
        score += parts[rho]["rate05"] + (1.0 - min(parts[rho]["med_rel"], 1.0))
    return score, parts


def phase_pilot1(st):
    if "pilot1" in st and "variant" in st["pilot1"]:
        log("pilot1 done already")
        return
    d = 256
    W = leg1_W(N1, d)
    ks = [max(1, int(round(r * d))) for r in RHOS]
    rng = rng_for("pilot1|data")
    Xtr = np.stack([W @ make_z(rng, N1, int(rng.choice(ks)))
                    for _ in range(3000)])
    cands = [{"variant": "l1", "lam": lam, "topk": None}
             for lam in (3e-4, 1e-3, 3e-3)]
    cands.append({"variant": "topk", "lam": None,
                  "topk": int(np.mean(ks))})
    best = None
    for c in cands:
        mdl = train_sae(Xtr, 2 * N1, c["lam"] or 0.0, 500, 256, 2e-3, SEED,
                        tag=f"pilot1 {c['variant']}", topk=c["topk"])
        score, parts = _pilot1_score(mdl, W)
        log(f"pilot1 {c}: score={score:.3f} parts={parts}")
        if best is None or score > best[0]:
            best = (score, c, parts)
    st["pilot1"] = {"variant": best[1]["variant"], "lam": best[1]["lam"],
                    "topk": best[1]["topk"], "score": best[0],
                    "parts": {str(k): v for k, v in best[2].items()}}
    save_state(st)
    log(f"pilot1 -> frozen SAE1 variant={best[1]}")


def phase_leg1(st):
    lam = st["pilot1"]["lam"] or 0.0
    topk = st["pilot1"]["topk"]
    st.setdefault("leg1", {})
    for delta in DELTAS:
        d = int(round(delta * N1))
        key = f"delta={delta}"
        if key in st["leg1"]:
            continue
        t0 = time.time()
        W = leg1_W(N1, d)
        # SAE for this (n, d), trained on the k-mixture of this delta's grid
        ks = [max(1, int(round(r * d))) for r in RHOS]
        rng = rng_for(f"sae1train|{d}")
        Xtr = np.stack([W @ make_z(rng, N1, int(rng.choice(ks)))
                        for _ in range(SAE1_TRAIN)])
        rng = rng_for(f"sae1cal|{d}")
        Z_cal = np.stack([make_z(rng, N1, int(rng.choice(ks)))
                          for _ in range(SAE1_CAL)])
        mdl = train_sae(Xtr, 2 * N1, lam, SAE1_STEPS, 256, 2e-3, SEED,
                        tag=f"leg1 d={d}", topk=topk)
        # dictionary-recovery diagnostic: mean over true features of the
        # best |cos| between a learned decoder atom and the true W column
        Dn = mdl["W_dec"] / (np.linalg.norm(mdl["W_dec"], axis=1,
                                            keepdims=True) + 1e-12)
        Wn = W / (np.linalg.norm(W, axis=0, keepdims=True) + 1e-12)
        maxcos = np.abs(Dn @ Wn).max(axis=0)
        dict_rec = {"maxcos_mean": float(maxcos.mean()),
                    "frac_gt_09": float((maxcos > 0.9).mean())}
        fits = sae1_readout_fit(sae_encode(mdl, Z_cal @ W.T), Z_cal)
        cells = {}
        for rho in RHOS:
            k = max(1, int(round(rho * d)))
            rng = rng_for(f"leg1|{d}|{k}")
            succ = {"omp": 0, "lasso": 0, "sae": 0}
            errs = {"omp": [], "lasso": [], "sae": []}
            Zt, Ht = [], []
            for _ in range(TRIALS1):
                z = make_z(rng, N1, k)
                Zt.append(z)
                Ht.append(W @ z)
            Zt = np.stack(Zt)
            Ht = np.stack(Ht)
            A_te = sae_encode(mdl, Ht)
            Z_sae = sae1_predict(fits, A_te)
            for t in range(TRIALS1):
                z, h = Zt[t], Ht[t]
                for name, zh in (("omp", solve_omp(W, h, k)),
                                 ("lasso", solve_lasso_debias(W, h)),
                                 ("sae", Z_sae[t])):
                    e = float(np.linalg.norm(zh - z) / np.linalg.norm(z))
                    errs[name].append(e)
                    succ[name] += int(e <= SUCC_TOL)
            cells[f"rho={rho}"] = {
                "k": k,
                "rate": {nm: succ[nm] / TRIALS1 for nm in succ},
                "mean_rel_err": {nm: float(np.mean(errs[nm])) for nm in errs},
            }
            log(f"leg1 delta={delta} d={d} rho={rho} k={k}: "
                f"omp={cells[f'rho={rho}']['rate']['omp']:.2f} "
                f"lasso={cells[f'rho={rho}']['rate']['lasso']:.2f} "
                f"sae={cells[f'rho={rho}']['rate']['sae']:.2f}")
        st["leg1"][key] = {"d": d, "sae_dead_frac": mdl["dead_frac"],
                           "sae_dict_recovery": dict_rec,
                           "cells": cells, "secs": round(time.time() - t0, 1)}
        save_state(st)
        log(f"leg1 delta={delta} done in {time.time() - t0:.0f}s")


def phase_lp(st):
    st.setdefault("lp", {})
    for delta in DELTAS:
        d = int(round(delta * N1))
        cells = st["leg1"][f"delta={delta}"]["cells"]
        rates = [cells[f"rho={r}"]["rate"]["lasso"] for r in RHOS]
        bracket = [i for i, rt in enumerate(rates) if 0.02 < rt < 0.98]
        if not bracket:
            continue
        lo = max(0, min(bracket) - 1)
        hi = min(len(RHOS) - 1, max(bracket) + 1)
        for i in range(lo, hi + 1):
            rho = RHOS[i]
            key = f"delta={delta}|rho={rho}"
            if key in st["lp"]:
                continue
            k = max(1, int(round(rho * d)))
            W = leg1_W(N1, d)
            rng = rng_for(f"lp|{d}|{k}")
            succ, tot = 0, 0
            for _ in range(12):
                z = make_z(rng, N1, k)
                zh = solve_lp(W, W @ z)
                if zh is None:
                    continue
                tot += 1
                succ += int(np.linalg.norm(zh - z) / np.linalg.norm(z) <= SUCC_TOL)
            st["lp"][key] = {"k": k, "rate": succ / max(tot, 1), "trials": tot}
            save_state(st)
            log(f"lp delta={delta} rho={rho}: rate={st['lp'][key]['rate']:.2f}")


# ---------------- Leg 2 ----------------
def feature_inventory(tok, need):
    # Fast path: convert_ids_to_tokens is a table lookup; the per-id
    # tok.decode loop cost ~11 min and is equivalent (token "Ġword" <->
    # decoded " word").
    words = []
    for s in tok.convert_ids_to_tokens(list(range(tok.vocab_size))):
        if s.startswith("Ġ"):
            body = s[1:]
            if body.isalpha() and body.islower() and 3 <= len(body) <= 10:
                words.append(body)
    rng = np.random.RandomState(SEED)
    rng.shuffle(words)
    assert len(words) >= need, f"inventory too small: {len(words)}"
    return words[:need]


def balanced_supports(rng, n_feat, total, k):
    """Sentence supports via shuffled passes over the inventory: every
    feature appears a balanced number of times across the split."""
    supports = []
    while len(supports) < total:
        perm = rng.permutation(n_feat)
        for j in range(0, n_feat - k + 1, k):
            supports.append(np.sort(perm[j:j + k]))
            if len(supports) >= total:
                break
    return supports[:total]


def sentences_for(words, supports):
    return ["List: " + " ".join(words[i] for i in s) for s in supports]


def extract_reps(model, tok, sents, layers):
    import torch
    torch.set_num_threads(2)
    dev = "cpu"
    # Base transformer only: skips the lm_head GEMM (~25% of forward FLOPs).
    base = getattr(model, "gpt_neox", None) or getattr(model, "model", None) \
        or model
    reps = {L: {"last": [], "mean": []} for L in layers}
    B = 32  # small batches: the 6 GB shared host OOM-killed a B=128 run
    for i in range(0, len(sents), B):
        batch = sents[i:i + B]
        enc = tok(batch, return_tensors="pt", padding=True).to(dev)
        with torch.no_grad():
            out = base(**enc, output_hidden_states=True)
        hs = out.hidden_states
        mask = enc["attention_mask"]
        last_idx = mask.sum(dim=1) - 1
        for L in layers:
            H = hs[L]
            for b in range(len(batch)):
                reps[L]["last"].append(H[b, last_idx[b]].numpy())
                m = mask[b].bool()
                reps[L]["mean"].append(H[b, m].mean(dim=0).numpy())
        del out, hs, enc
        if (i // B) % 20 == 0:
            log(f"  extract {i + len(batch)}/{len(sents)}")
    return {L: {p: np.stack(v).astype(np.float32) for p, v in d.items()}
            for L, d in reps.items()}


def leg2_data(n_feat, words_full, model, tok):
    """Returns (splits) with reps at all pilot layers for n=384; for larger
    loads only the frozen substrate is kept (decided by caller via npz).
    Extraction is checkpointed in 320-sentence chunks under cache/ --
    the shared host restarts often enough that an uncheckpointed
    2000-sentence extraction does not survive."""
    path = os.path.join(CACHE, f"p3_leg2_data_n{n_feat}.npz")
    words = words_full[:n_feat]
    if os.path.exists(path):
        z = np.load(path, allow_pickle=True)
        return {k: z[k] for k in z.files}
    rng = np.random.RandomState(SEED + n_feat)
    splits = {}
    sizes = (("train", N_TRAIN2), ("cal", N_CAL2), ("test", n_test2(n_feat)))
    for name, total in sizes:
        sup = balanced_supports(rng, n_feat, total, K_ACTIVE)
        sents = sentences_for(words, sup)
        Z = np.zeros((total, n_feat), dtype=np.float32)
        for r, s in enumerate(sup):
            Z[r, s] = 1.0
        splits[name] = (sents, Z)
    all_sents = splits["train"][0] + splits["cal"][0] + splits["test"][0]
    CH = 320
    chunk_reps = []
    for j0 in range(0, len(all_sents), CH):
        cpath = os.path.join(CACHE, f"p3_leg2_n{n_feat}_c{j0}.npz")
        if os.path.exists(cpath):
            cz = np.load(cpath)
            chunk_reps.append({k: cz[k] for k in cz.files})
            log(f"  chunk {j0} cached")
            continue
        reps = extract_reps(model, tok, all_sents[j0:j0 + CH],
                            PILOT_LAYERS + [0])
        flat = {f"R{L}_{p}": reps[L][p] for L in PILOT_LAYERS + [0]
                for p in ("last", "mean")}
        np.savez_compressed(cpath, **flat)
        chunk_reps.append(flat)
        log(f"  chunk {j0} extracted + cached")
    reps = {L: {p: np.concatenate([c[f"R{L}_{p}"] for c in chunk_reps])
                for p in ("last", "mean")} for L in PILOT_LAYERS + [0]}
    out = {}
    off = 0
    for name, total in sizes:
        out[f"Z_{name}"] = splits[name][1]
        for L in PILOT_LAYERS + [0]:
            for p in ("last", "mean"):
                out[f"R{L}_{p}_{name}"] = reps[L][p][off:off + total]
        off += total
    np.savez_compressed(path, **out)
    return out


def matched_recovery(A_cal, Z_cal, A_te, Z_te):
    """Per-feature matched-unit correlation on test; returns stats dict.
    Features with <3 positives in calibration are unmatchable (excluded,
    counted)."""
    C = corr_matrix(A_cal, Z_cal)
    n = Z_cal.shape[1]
    corrs = np.full(n, np.nan)
    ok = 0
    for i in range(n):
        if Z_cal[:, i].sum() < 3:
            continue
        j = int(np.argmax(np.abs(C[:, i])))
        sgn = np.sign(C[j, i]) or 1.0
        a = A_te[:, j] * sgn
        zt = Z_te[:, i]
        if zt.std() < 1e-9 or a.std() < 1e-9:
            corrs[i] = 0.0
        else:
            corrs[i] = float(np.corrcoef(a, zt)[0, 1])
        ok += 1
    v = corrs[~np.isnan(corrs)]
    return {"mean": float(v.mean()), "median": float(np.median(v)),
            "frac_ge_08": float((v >= 0.8).mean()),
            "frac_le_03": float((v <= 0.3).mean()),
            "n_matched": int(ok), "n_features": int(n)}


def phase_leg2pilot(st):
    if "leg2_pilot" in st:
        log("leg2 pilot done already")
        return
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL)
    model.eval()
    words_full = feature_inventory(tok, max(LOADS))
    st["leg2_words_head"] = words_full[:50]
    data = leg2_data(384, words_full, model, tok)
    from sklearn.linear_model import Ridge
    results = {}
    for L in [0] + PILOT_LAYERS:
        for p in ("last", "mean"):
            rg = Ridge(alpha=1.0).fit(data[f"R{L}_{p}_train"], data["Z_train"])
            pred = rg.predict(data[f"R{L}_{p}_test"])
            Zt = data["Z_test"]
            cs = []
            for i in range(Zt.shape[1]):
                if Zt[:, i].std() < 1e-9 or pred[:, i].std() < 1e-9:
                    cs.append(0.0)
                else:
                    cs.append(np.corrcoef(pred[:, i], Zt[:, i])[0, 1])
            results[f"L{L}_{p}"] = float(np.mean(cs))
            log(f"pilotA L{L} {p}: ridge mean corr = {results[f'L{L}_{p}']:.3f}")
    best = max(results, key=results.get)
    layer = int(best.split("_")[0][1:])
    pos = best.split("_")[1]
    # Pilot B: SAE lambda at n=1536 on the frozen substrate
    data2 = leg2_data(1536, words_full, model, tok)
    Xtr = data2[f"R{layer}_{pos}_train"]
    Xcal = data2[f"R{layer}_{pos}_cal"]
    Zcal = data2["Z_cal"]
    best, best_score = None, -1
    cands = [{"variant": "l1", "lam": 1e-3, "topk": None},
             {"variant": "topk", "lam": None, "topk": K_ACTIVE}]
    for c in cands:
        mdl = train_sae(Xtr, 1536, c["lam"] or 0.0, 400, 256, 2e-3, SEED,
                        tag=f"pilotB {c['variant']}", topk=c["topk"])
        rec = matched_recovery(sae_encode(mdl, Xcal), Zcal,
                               sae_encode(mdl, Xcal), Zcal)
        log(f"pilotB {c}: calib self-recovery mean={rec['mean']:.3f}")
        if rec["mean"] > best_score:
            best, best_score = c, rec["mean"]
    st["leg2_pilot"] = {"ridge": results, "layer": layer, "position": pos,
                        "sae_variant": best["variant"],
                        "sae_lam": best["lam"], "sae_topk": best["topk"],
                        "pilotB_cal_mean": best_score}
    save_state(st)
    log(f"leg2 pilot -> substrate L{layer}/{pos}, SAE variant={best}")


def phase_leg2(st):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL)
    model.eval()
    words_full = feature_inventory(tok, max(LOADS))
    layer = st["leg2_pilot"]["layer"]
    pos = st["leg2_pilot"]["position"]
    lam = st["leg2_pilot"]["sae_lam"] or 0.0
    topk2 = st["leg2_pilot"]["sae_topk"]
    W_emb = model.get_input_embeddings().weight.detach().numpy()
    tok_id = {}
    for i, w in enumerate(words_full):
        # A few inventory tokens are unreachable by the BPE encoder as a
        # single token (vocab/merge quirk); store the full token list --
        # the control arm uses the mean of the constituent embeddings.
        tok_id[i] = tok(" " + w, add_special_tokens=False)["input_ids"]
    st.setdefault("leg2", {})
    for n_feat in LOADS:
        key = f"n={n_feat}"
        if key in st["leg2"]:
            continue
        t0 = time.time()
        data = leg2_data(n_feat, words_full, model, tok)
        Xtr = data[f"R{layer}_{pos}_train"]
        Xcal = data[f"R{layer}_{pos}_cal"]
        Xte = data[f"R{layer}_{pos}_test"]
        Ztr, Zcal, Zte = data["Z_train"], data["Z_cal"], data["Z_test"]
        steps = 800 if n_feat <= 768 else (600 if n_feat == 1536 else 400)
        mdl = train_sae(Xtr, n_feat, lam, steps, 256, 2e-3, SEED,
                        tag=f"leg2 n={n_feat}", topk=topk2)
        rec_real = matched_recovery(sae_encode(mdl, Xcal), Zcal,
                                    sae_encode(mdl, Xte), Zte)
        # Control arm: purely additive mixtures through the embedding matrix
        We = np.stack([W_emb[np.asarray(tok_id[i])].mean(axis=0)
                       for i in range(n_feat)], axis=1)  # (768, n_feat)
        def mix(Z):
            return (Z @ We.T) / (Z.sum(axis=1, keepdims=True) + 1e-9)
        mdl_c = train_sae(mix(Ztr), n_feat, lam, steps, 256, 2e-3, SEED,
                          tag=f"leg2-ctrl n={n_feat}", topk=topk2)
        rec_ctrl = matched_recovery(sae_encode(mdl_c, mix(Zcal)), Zcal,
                                    sae_encode(mdl_c, mix(Zte)), Zte)
        st["leg2"][key] = {
            "load_n_over_d": n_feat / 768.0,
            "real": rec_real, "control": rec_ctrl,
            "sae_dead_frac": mdl["dead_frac"],
            "ctrl_dead_frac": mdl_c["dead_frac"],
            "secs": round(time.time() - t0, 1)}
        save_state(st)
        log(f"leg2 n={n_feat}: real mean={rec_real['mean']:.3f} "
            f"ctrl mean={rec_ctrl['mean']:.3f} ({time.time() - t0:.0f}s)")


def transition_load(loads, means):
    """Load where mean recovery crosses 0.55 downward (interp in log-load)."""
    for i in range(len(loads) - 1):
        if means[i] >= 0.55 >= means[i + 1]:
            f = (means[i] - 0.55) / (means[i] - means[i + 1])
            return float(np.exp(np.log(loads[i]) +
                                f * (np.log(loads[i + 1]) - np.log(loads[i]))))
    return None


def phase_analyse(st):
    out = {}
    # Leg 1 contours
    dt = {delta: rho_dt(delta) for delta in DELTAS}
    out["rho_DT"] = {str(k): v for k, v in dt.items()}
    contours = {}
    for dec in ("omp", "lasso", "sae"):
        devs, per = [], {}
        for delta in DELTAS:
            cells = st["leg1"][f"delta={delta}"]["cells"]
            rates = [cells[f"rho={r}"]["rate"][dec] for r in RHOS]
            r50 = rho50_from_rates(RHOS, rates)
            per[str(delta)] = r50
            if r50 is not None:
                devs.append(abs(r50 - dt[delta]))
        contours[dec] = {"rho50": per,
                         "MAD": float(np.mean(devs)) if devs else None,
                         "n_defined": len(devs)}
    # best-of contour
    devs, per = [], {}
    for delta in DELTAS:
        cells = st["leg1"][f"delta={delta}"]["cells"]
        rates = [max(cells[f"rho={r}"]["rate"][d2]
                     for d2 in ("omp", "lasso", "sae")) for r in RHOS]
        r50 = rho50_from_rates(RHOS, rates)
        per[str(delta)] = r50
        if r50 is not None:
            devs.append(abs(r50 - dt[delta]))
    contours["best"] = {"rho50": per,
                        "MAD": float(np.mean(devs)) if devs else None,
                        "n_defined": len(devs)}
    out["leg1_contours"] = contours
    # LP validation summary
    if "lp" in st:
        lp_devs = []
        for key, v in st["lp"].items():
            delta = float(key.split("|")[0].split("=")[1])
            rho = float(key.split("|")[1].split("=")[1])
            lp_devs.append({"cell": key, "rate": v["rate"], "rho_DT": dt[delta]})
        out["lp_validation"] = lp_devs
    # Leg 2 transitions (tolerant of a partial sweep)
    if "leg2" in st and st["leg2"]:
        done = sorted(int(k.split("=")[1]) for k in st["leg2"])
        loads = [n / 768.0 for n in done]
        mr = [st["leg2"][f"n={n}"]["real"]["mean"] for n in done]
        mc = [st["leg2"][f"n={n}"]["control"]["mean"] for n in done]
        out["leg2_summary"] = {
            "loads": loads, "real_means": mr, "control_means": mc,
            "L_star_real": transition_load(loads, mr),
            "L_star_control": transition_load(loads, mc)}
    st["analysis"] = out
    save_state(st)
    log(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["pilot1", "leg1", "lp", "leg2pilot",
                                      "leg2", "analyse"])
    a = ap.parse_args()
    st = load_state()
    {"pilot1": phase_pilot1, "leg1": phase_leg1, "lp": phase_lp,
     "leg2pilot": phase_leg2pilot, "leg2": phase_leg2,
     "analyse": phase_analyse}[a.phase](st)
    log(f"phase {a.phase} complete")


if __name__ == "__main__":
    main()
