"""E4: information destruction (tests P4, packet section 2.5; the packet's
section-3 matrix labels this leg E5 -- the programme's run numbering assigns
it E4, following the E1/E2/E3 file sequence).

Design (packet 2.5, frozen): post-hoc transforms of frozen Pythia-160m
representations -- uniform per-coordinate quantization at
b in {16, 8, 6, 4, 3, 2, 1} bits and additive Gaussian noise at sigma
spanning 0.01x-2x the representation RMS. Probes are REFIT at each setting
(logistic regression, template-family-held-out splits, 3 seeds). Readout is
the decodability margin Delta = accuracy - majority-chance, per concept, at
the concept's E1 best layer.

Pre-registered predictions (packet 2.5):
  (1) Delta(b) flat (within 1 pp of the b=16 margin) down to a
      concept-dependent knee b* in [2, 6], then collapses to within 2 pp of
      chance by b = 1 for at least the fine-grained concepts.
  (2) A single-parameter (effective-subspace-dimension r) Gaussian-channel
      fit explains >= 90% of variance (R^2 >= 0.9) of Delta(sigma) across
      the battery. Kill line: R^2 < 0.75 falsifies the channel-model claim.
  (3) DPI direction check: no transform increases any margin by > 1 pp
      (noise band); > 2 pp reproducibly = setup unsound, halt for audit.

Implementation choices left open by the packet, fixed here before running:
  - Concepts: noun_class, animal_identity, colour, number,
    negation_at_last, sentiment (spans coarse/fine-grained, synthetic/real).
    Each at its E1 best layer for Pythia-160m (noun_class L0,
    animal_identity L0, colour L0, number L2, negation_at_last L1,
    sentiment L8).
  - Quantizer: per-coordinate uniform over the coordinate's observed
    [min, max] on the full frozen matrix (a post-hoc transform of the
    representation, not fitted to labels).
  - Channel model: Delta(sigma) = Delta0 * (1 + r * sigma^2 / P)^(-1/2),
    where Delta0 is the measured clean margin, P is the measured concept
    signal power (trace of the between-class covariance of the frozen
    representations), sigma is in representation units, and r -- the
    effective concept-subspace dimension -- is the SINGLE fitted parameter
    per concept. R^2 is reported per concept, pooled across the battery
    (per-concept r), and for a shared-r variant.
  - Supplementary (NOT pre-registered, reported as exploratory): a PCA
    bottleneck arm, reconstructing from the top-k principal components,
    k in {384, 128, 32, 8}.

Resumable: the results JSON is rewritten after every (concept, arm,
setting) cell; completed cells are skipped on relaunch.
"""
import json
import os
import sys
import time

import numpy as np
from scipy.optimize import minimize_scalar

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from harness import corpus as C
from harness.probes import family_split, random_split, _fit_eval, _ci95
from sklearn.linear_model import LogisticRegression

AREA = os.path.dirname(os.path.abspath(__file__))
SEED = 20261209
OUT = f"{AREA}/results/e4_information_destruction.json"
SEEDS = (0, 1, 2)
QUANT_BITS = (16, 8, 6, 4, 3, 2, 1)
NOISE_MULTS = (0.01, 0.03, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0)
BOTTLENECK_KS = (384, 128, 32, 8)
FINE_GRAINED = ("colour", "animal_identity")


def concept_data(acts, sents, senti_items):
    """name -> (X [n, d] float32 at E1 best layer, y, families, by_family)"""
    fams = np.array([C.split_family(s) for s in sents])
    anim = np.array([s.labels["noun_class"] == "animal" for s in sents])
    prog_anim = np.array([s.family.endswith(":prog") and a
                          for s, a in zip(sents, anim)])
    lab = lambda key: np.array([s.labels[key] for s in sents])
    spec = [
        ("noun_class", "noun", 0, lab("noun_class"),
         np.ones(len(sents), bool), fams, True),
        ("animal_identity", "noun", 0, lab("noun"), anim, fams, True),
        ("colour", "adj", 0, lab("colour"),
         np.ones(len(sents), bool), fams, True),
        ("number", "noun", 2, lab("number"),
         np.ones(len(sents), bool), fams, True),
        ("negation_at_last", "last", 1, lab("negation"), prog_anim, fams, True),
    ]
    out = {}
    for name, pos, layer, labels, mask, fm, byfam in spec:
        X = acts[pos][mask][:, layer, :].astype(np.float32)
        out[name] = (X, labels[mask], fm[mask], byfam)
    y_s = np.array([it["label"] for it in senti_items])
    fams_s = np.array([it["family"] for it in senti_items])
    Xs = acts["senti_last"][:, 8, :].astype(np.float32)
    out["sentiment"] = (Xs, y_s, fams_s, len(set(fams_s.tolist())) > 1)
    return out


def probe_margin(X, y, fams, by_family):
    classes, counts = np.unique(y, return_counts=True)
    chance = float(counts.max() / counts.sum())
    accs = []
    for seed in SEEDS:
        if by_family:
            tr, te = family_split(fams, seed)
        else:
            tr, te = random_split(len(y), seed)
        if len(set(y[tr])) < len(classes):
            continue
        accs.append(_fit_eval(
            lambda: LogisticRegression(max_iter=200, C=1.0),
            X[tr].astype(np.float64), y[tr], X[te].astype(np.float64), y[te]))
    mean, half = _ci95(accs)
    return {"acc": mean, "acc_ci95": half, "chance": chance,
            "margin": mean - chance, "n": int(len(y))}


def quantize(X, b):
    if b >= 16:
        return X
    lo = X.min(axis=0, keepdims=True)
    hi = X.max(axis=0, keepdims=True)
    span = np.maximum(hi - lo, 1e-12)
    levels = 2 ** b
    q = np.round((X - lo) / span * (levels - 1)) / (levels - 1)
    return (q * span + lo).astype(np.float32)


def add_noise(X, sigma, rng):
    return (X + rng.normal(0.0, sigma, size=X.shape)).astype(np.float32)


def bottleneck(X, k):
    Xc = X - X.mean(axis=0, keepdims=True)
    # top-k PCA via SVD on the centred matrix (d=768, cheap)
    _, _, vt = np.linalg.svd(Xc, full_matrices=False)
    Vk = vt[:k]
    return (Xc @ Vk.T @ Vk + X.mean(axis=0, keepdims=True)).astype(np.float32)


def signal_power(X, y):
    """Trace of the between-class covariance (total concept signal power)."""
    mu = X.mean(axis=0)
    P = 0.0
    for c in np.unique(y):
        Xc = X[y == c]
        P += len(Xc) / len(y) * float(((Xc.mean(axis=0) - mu) ** 2).sum())
    return P


def channel_fit(sigmas, deltas, delta0, P):
    """Fit the single parameter r; return (r, R^2)."""
    sigmas = np.asarray(sigmas, dtype=float)
    deltas = np.asarray(deltas, dtype=float)

    def sse(r):
        pred = delta0 * (1.0 + r * sigmas ** 2 / P) ** -0.5
        return float(((deltas - pred) ** 2).sum())

    res = minimize_scalar(sse, bounds=(1e-3, 20000.0), method="bounded")
    pred = delta0 * (1.0 + res.x * sigmas ** 2 / P) ** -0.5
    ss_res = float(((deltas - pred) ** 2).sum())
    ss_tot = float(((deltas - deltas.mean()) ** 2).sum())
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return float(res.x), r2, pred.tolist()


def load_out():
    if os.path.exists(OUT):
        return json.load(open(OUT))
    return {"model": "pythia-160m", "seeds": list(SEEDS),
            "quant_bits": list(QUANT_BITS),
            "noise_mults": list(NOISE_MULTS),
            "bottleneck_ks": list(BOTTLENECK_KS),
            "concepts": {}}


def save_out(out):
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)


def main():
    os.makedirs(f"{AREA}/results", exist_ok=True)
    sents = C.load_synthetic(f"{AREA}/data/synthetic.jsonl")
    senti_items, senti_meta = C.load_sentiment()
    acts = np.load(f"{AREA}/cache/acts_pythia-160m.npz", allow_pickle=True)
    data = concept_data(acts, sents, senti_items)
    out = load_out()
    out["sentiment_meta"] = senti_meta

    for name, (X, y, fams, byfam) in data.items():
        cent = out["concepts"].setdefault(name, {})
        rms = float(np.sqrt((X.astype(np.float64) ** 2).mean()))
        cent.setdefault("meta", {"rms": rms, "signal_power": signal_power(X, y),
                                 "n": int(len(y))})
        # arm: clean baseline
        if "clean" not in cent:
            t0 = time.time()
            cent["clean"] = probe_margin(X, y, fams, byfam)
            save_out(out)
            print(f"  {name} clean: margin={cent['clean']['margin']:.3f} "
                  f"[{time.time()-t0:.0f}s]", flush=True)
        # arm: quantization
        cent.setdefault("quant", {})
        for b in QUANT_BITS:
            key = str(b)
            if key in cent["quant"]:
                continue
            t0 = time.time()
            cent["quant"][key] = probe_margin(quantize(X, b), y, fams, byfam)
            save_out(out)
            print(f"  {name} quant b={b}: margin={cent['quant'][key]['margin']:.3f} "
                  f"[{time.time()-t0:.0f}s]", flush=True)
        # arm: Gaussian noise
        cent.setdefault("noise", {})
        for i, mult in enumerate(NOISE_MULTS):
            key = str(mult)
            if key in cent["noise"]:
                continue
            t0 = time.time()
            rng = np.random.RandomState(SEED + 1000 * i + 17)
            Xn = add_noise(X, mult * rms, rng)
            r = probe_margin(Xn, y, fams, byfam)
            r["sigma"] = mult * rms
            cent["noise"][key] = r
            save_out(out)
            print(f"  {name} noise {mult}xRMS: margin={r['margin']:.3f} "
                  f"[{time.time()-t0:.0f}s]", flush=True)
        # arm: PCA bottleneck (exploratory, not pre-registered)
        cent.setdefault("bottleneck", {})
        for k in BOTTLENECK_KS:
            key = str(k)
            if key in cent["bottleneck"]:
                continue
            t0 = time.time()
            cent["bottleneck"][key] = probe_margin(bottleneck(X, k), y, fams, byfam)
            save_out(out)
            print(f"  {name} bottleneck k={k}: "
                  f"margin={cent['bottleneck'][key]['margin']:.3f} "
                  f"[{time.time()-t0:.0f}s]", flush=True)

    # ---- channel fits (packet prediction 2) ----
    fits = {}
    pooled_pred, pooled_true = [], []
    for name, cent in out["concepts"].items():
        delta0 = cent["clean"]["margin"]
        P = cent["meta"]["signal_power"]
        sig, dlt = [], []
        for mult in NOISE_MULTS:
            e = cent["noise"][str(mult)]
            sig.append(e["sigma"])
            dlt.append(e["margin"])
        r, r2, pred = channel_fit(sig, dlt, delta0, P)
        fits[name] = {"r": r, "r2": r2, "delta0": delta0, "P": P}
        pooled_pred += pred
        pooled_true += dlt
        print(f"  fit {name}: r={r:.1f} R2={r2:.3f}", flush=True)
    pooled_pred = np.array(pooled_pred)
    pooled_true = np.array(pooled_true)
    ss_res = float(((pooled_true - pooled_pred) ** 2).sum())
    ss_tot = float(((pooled_true - pooled_true.mean()) ** 2).sum())
    pooled_r2 = 1.0 - ss_res / ss_tot
    # shared-r variant: one r for the whole battery
    def shared_sse(r):
        tot = 0.0
        for name, cent in out["concepts"].items():
            delta0 = cent["clean"]["margin"]
            P = cent["meta"]["signal_power"]
            for mult in NOISE_MULTS:
                e = cent["noise"][str(mult)]
                pred = delta0 * (1.0 + r * e["sigma"] ** 2 / P) ** -0.5
                tot += (e["margin"] - pred) ** 2
        return tot
    res = minimize_scalar(shared_sse, bounds=(1e-3, 20000.0), method="bounded")
    shared_pred = []
    for name, cent in out["concepts"].items():
        delta0 = cent["clean"]["margin"]
        P = cent["meta"]["signal_power"]
        for mult in NOISE_MULTS:
            e = cent["noise"][str(mult)]
            shared_pred.append(delta0 * (1.0 + res.x * e["sigma"] ** 2 / P) ** -0.5)
    shared_pred = np.array(shared_pred)
    shared_r2 = 1.0 - float(((pooled_true - shared_pred) ** 2).sum()) / ss_tot
    out["channel_fit"] = {"per_concept": fits, "pooled_r2": pooled_r2,
                          "shared_r": float(res.x), "shared_r2": shared_r2}
    save_out(out)
    print(f"E4 done. pooled R2={pooled_r2:.3f} shared-r R2={shared_r2:.3f}",
          flush=True)


if __name__ == "__main__":
    main()
