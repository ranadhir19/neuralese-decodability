"""E2: cross-model decodability transfer — linear alignment anchor sweep.

For paired stimuli (same sentences through both models) we train a probe in
model A's space and test it on model B's representations mapped into A's
space. The map is fit on k anchor pairs, k in {0, 10, 50, 100, 500, all}.
k=0 has two no-pair conditions: raw cross-application (no map) and
distmatch (distribution matching only). Both directions (pythia->gpt2 and
gpt2->pythia) are run. Ceilings: probes trained and tested within each
model on the same split.
"""
import json
import os
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from harness import corpus as C
from harness import align as A
from harness.probes import family_split, random_split

AREA = os.path.dirname(os.path.abspath(__file__))
LAYERS = [2, 4, 6, 8, 10, 12]
ANCHORS = [10, 50, 100, 500]


def fit_probe(X, y):
    sc = StandardScaler()
    clf = LogisticRegression(max_iter=300, C=1.0)
    clf.fit(sc.fit_transform(X), y)
    return sc, clf


def score(sc, clf, X, y):
    return float(clf.score(sc.transform(X), y))


def transfer(src, tgt, y, tr, te, layer, rng):
    """Probe trained on src train; evaluated on tgt test under each map.
    src/tgt: [n, L, d] activation arrays (float)."""
    Xs_tr, Xs_te = src[tr, layer].astype(np.float64), src[te, layer].astype(np.float64)
    Xt_tr, Xt_te = tgt[tr, layer].astype(np.float64), tgt[te, layer].astype(np.float64)
    Xs_full, Xt_full = src[:, layer].astype(np.float64), tgt[:, layer].astype(np.float64)
    sc, clf = fit_probe(Xs_tr, y[tr])
    res = {"ceiling_src": score(sc, clf, Xs_te, y[te])}
    sc_t, clf_t = fit_probe(Xt_tr, y[tr])
    res["ceiling_tgt"] = score(sc_t, clf_t, Xt_te, y[te])
    res["cross_raw"] = score(sc, clf, Xt_te, y[te])
    dm = A.fit_distmatch(Xt_tr, Xs_tr)
    res["anchors_0_distmatch"] = score(sc, clf, A.apply_distmatch(dm, Xt_te), y[te])
    pool = np.where(tr)[0]
    for k in ANCHORS + [len(pool)]:
        kk = min(k, len(pool))
        idx = rng.choice(pool, size=kk, replace=False)
        lab = "all" if kk == len(pool) else str(kk)
        mr = A.fit_ridge(Xt_full[idx], Xs_full[idx])
        res[f"anchors_{lab}_ridge"] = score(sc, clf, A.apply_map(mr, Xt_te), y[te])
        mp = A.fit_procrustes(Xt_full[idx], Xs_full[idx])
        res[f"anchors_{lab}_procrustes"] = score(sc, clf, A.apply_map(mp, Xt_te), y[te])
    return res


def main():
    sents = C.load_synthetic(f"{AREA}/data/synthetic.jsonl")
    senti_items, senti_meta = C.load_sentiment()
    acts = {m: np.load(f"{AREA}/cache/acts_{m}.npz", allow_pickle=True)
            for m in ("pythia-160m", "gpt2")}
    fams = np.array([C.split_family(s) for s in sents])
    anim = np.array([s.labels["noun_class"] == "animal" for s in sents])
    lab = lambda key: np.array([s.labels[key] for s in sents])

    tasks = []  # (name, pos_key, labels, mask, split_by_family, items)
    tasks.append(("animal_identity", "noun", lab("noun"), anim, True))
    tasks.append(("colour", "adj", lab("colour"), np.ones(len(sents), bool), True))
    tasks.append(("number", "noun", lab("number"), np.ones(len(sents), bool), True))
    y_s = np.array([it["label"] for it in senti_items])
    fams_s = np.array([it["family"] for it in senti_items])
    tasks.append(("sentiment", "senti_last", y_s, None,
                  len(set(fams_s.tolist())) > 1))

    out_path = f"{AREA}/results/e2_alignment.json"
    if os.path.exists(out_path):
        with open(out_path) as f:
            out = json.load(f)
        print("resuming from existing e2_alignment.json", flush=True)
    else:
        out = {"layers": LAYERS, "sentiment_meta": senti_meta, "directions": {}}
    for direction, (sm, tm) in {"pythia->gpt2": ("pythia-160m", "gpt2"),
                                "gpt2->pythia": ("gpt2", "pythia-160m")}.items():
        out["directions"].setdefault(direction, {})
        for name, pos, labels, mask, by_fam in tasks:
            prev = out["directions"][direction].get(name)
            if prev and len(prev.get("layers", {})) == len(LAYERS):
                print(f"skip {direction} {name} (already complete)", flush=True)
                continue
            if name == "sentiment":
                Xs_all, Xt_all = acts[sm]["senti_last"], acts[tm]["senti_last"]
                yy, ff = labels, fams_s
                idx_all = np.arange(len(yy))
            else:
                Xs_all, Xt_all = acts[sm][pos][mask], acts[tm][pos][mask]
                yy, ff = labels[mask], fams[mask]
                idx_all = np.arange(len(yy))
            if by_fam:
                tr, te = family_split(ff, seed=0)
            else:
                tr, te = random_split(len(yy), seed=0)
            rng = np.random.RandomState(123)
            per_layer = {}
            for layer in LAYERS:
                per_layer[str(layer)] = transfer(Xs_all, Xt_all, yy, tr, te, layer, rng)
                r = per_layer[str(layer)]
                print(f"{direction} {name} L{layer}: ceil_src={r['ceiling_src']:.3f} "
                      f"ceil_tgt={r['ceiling_tgt']:.3f} raw={r['cross_raw']:.3f} "
                      f"dm0={r['anchors_0_distmatch']:.3f} "
                      f"r500={r['anchors_500_ridge']:.3f} rall={r['anchors_all_ridge']:.3f}",
                      flush=True)
            out["directions"][direction][name] = {
                "n": int(len(yy)), "n_train": int(tr.sum()), "n_test": int(te.sum()),
                "layers": per_layer}
            with open(out_path, "w") as f:
                json.dump(out, f, indent=1)
            print(f"saved {direction} {name}", flush=True)
    print("E2 done.")


if __name__ == "__main__":
    main()
