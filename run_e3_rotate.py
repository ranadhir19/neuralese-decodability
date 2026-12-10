"""E3 (bonus, cheap on cached activations): orthogonal rotation of
Pythia-160m layer-8 noun-position representations.
(i) linear-probe accuracy should be invariant; (ii) per-dimension
top-activating-example interpretations should NOT transfer."""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from harness import corpus as C
from harness import rotate as R
from harness.probes import probe_concept

AREA = os.path.dirname(os.path.abspath(__file__))
LAYER = 8


def main():
    sents = C.load_synthetic(f"{AREA}/data/synthetic.jsonl")
    acts = np.load(f"{AREA}/cache/acts_pythia-160m.npz", allow_pickle=True)
    fams = np.array([C.split_family(s) for s in sents])
    X = acts["noun"][:, LAYER, :].astype(np.float64)   # [n, d]
    Q = R.random_orthogonal(X.shape[1], seed=42)
    Xr = X @ Q
    out = {"layer": LAYER, "n": int(len(X)), "probes": {}, "transfer": {}}
    for concept in ("noun_class", "number", "colour"):
        y = np.array([s.labels[concept] if concept != "colour" else s.labels["colour"]
                      for s in sents])
        pos = "adj" if concept == "colour" else "noun"
        Xo = acts[pos][:, LAYER, :].astype(np.float64)
        res_o = probe_concept(Xo[:, None, :], y, fams, seeds=(0, 1, 2))
        res_r = probe_concept((Xo @ Q)[:, None, :], y, fams, seeds=(0, 1, 2))
        out["probes"][concept] = {
            "original": res_o["layers"]["0"]["logreg_mean"],
            "rotated": res_r["layers"]["0"]["logreg_mean"],
            "chance_majority": res_o["chance_majority"]}
        print(f"rotate {concept}: orig={out['probes'][concept]['original']:.3f} "
              f"rot={out['probes'][concept]['rotated']:.3f}", flush=True)
    rep = R.best_jaccard_report(X, Xr, k=20)
    out["transfer"] = rep
    print(f"rotate transfer: {rep}", flush=True)
    with open(f"{AREA}/results/e3_rotate.json", "w") as f:
        json.dump(out, f, indent=1)
    print("E3 done.")


if __name__ == "__main__":
    main()
