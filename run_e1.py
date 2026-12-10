"""E1: within-model decodability — per-layer probes on Pythia-160m and GPT-2
over the synthetic concept battery + sentiment.

Two stages, with the results JSON rewritten after EVERY concept so a
killed run loses nothing and a relaunch resumes where it stopped:
  stage A: logistic-regression probes for all concepts;
  stage B: MLP probes for the headline concepts, merged into the same JSON.
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from harness import corpus as C
from harness import extract as E
from harness.probes import probe_concept, mlp_concept

AREA = os.path.dirname(os.path.abspath(__file__))
SEED = 20261209
MLP_HEADLINE = ("animal_identity", "colour", "number", "negation_at_last",
                "sentiment")


def concept_specs(sents):
    fams = np.array([C.split_family(s) for s in sents])
    anim = np.array([s.labels["noun_class"] == "animal" for s in sents])
    obj = ~anim
    prog_anim = np.array([s.family.endswith(":prog") and a
                          for s, a in zip(sents, anim)])
    lab = lambda key: np.array([s.labels[key] for s in sents])
    return [
        # name, position key, labels, row mask
        ("noun_class", "noun", lab("noun_class"), np.ones(len(sents), bool), fams),
        ("animal_identity", "noun", lab("noun"), anim, fams),
        ("object_identity", "noun", lab("noun"), obj, fams),
        ("colour", "adj", lab("colour"), np.ones(len(sents), bool), fams),
        ("number", "noun", lab("number"), np.ones(len(sents), bool), fams),
        ("tense", "verb", lab("tense"), anim, fams),
        # negation/tense are realised AFTER the noun and (for negation)
        # after the auxiliary, so noun/aux positions are causal controls
        # (must be ~chance in a causal LM); the last-token position is the
        # first position that can encode them.
        ("negation", "verb", lab("negation"), prog_anim, fams),
        ("negation_at_noun", "noun", lab("negation"), prog_anim, fams),
        ("negation_at_last", "last", lab("negation"), prog_anim, fams),
        ("tense_at_last", "last", lab("tense"), prog_anim, fams),
    ]


def load_out(path, model_key, senti_meta, n_syn):
    if os.path.exists(path):
        return json.load(open(path))
    return {"model": model_key, "sentiment_meta": senti_meta,
            "n_synthetic": n_syn, "concepts": {}}


def save_out(out, path):
    with open(path, "w") as f:
        json.dump(out, f, indent=1)


def main():
    os.makedirs(f"{AREA}/data", exist_ok=True)
    os.makedirs(f"{AREA}/cache", exist_ok=True)
    os.makedirs(f"{AREA}/results", exist_ok=True)
    syn_path = f"{AREA}/data/synthetic.jsonl"
    if os.path.exists(syn_path):
        sents = C.load_synthetic(syn_path)
    else:
        sents = C.generate_synthetic(seed=SEED)
        C.save_synthetic(sents, syn_path)
    senti_items, senti_meta = C.load_sentiment()
    print(f"synthetic: {len(sents)} sentences; sentiment: {senti_meta}", flush=True)

    specs = concept_specs(sents)
    y_s = np.array([it["label"] for it in senti_items])
    fams_s = np.array([it["family"] for it in senti_items])
    senti_by_fam = len(set(fams_s.tolist())) > 1

    for model_key in ("pythia-160m", "gpt2"):
        cache = f"{AREA}/cache/acts_{model_key}.npz"
        path = f"{AREA}/results/e1_{model_key}.json"
        out = load_out(path, model_key, senti_meta, len(sents))
        print(f"== {model_key} (stage A: logreg) ==", flush=True)
        acts = E.extract(model_key, sents, cache, senti_items=senti_items)
        todo = [(n, p, l, m, f) for (n, p, l, m, f) in specs
                if n not in out["concepts"]]
        for name, pos, labels, mask, fams in todo:
            t0 = time.time()
            res = probe_concept(acts[pos][mask], labels[mask], fams[mask],
                                mlp=False)
            out["concepts"][name] = res
            save_out(out, path)
            best = max(res["layers"].items(), key=lambda kv: kv[1]["logreg_mean"])
            print(f"  {model_key} {name}: n={res['n']} chance={res['chance_majority']:.3f} "
                  f"best L{best[0]} logreg={best[1]['logreg_mean']:.3f} "
                  f"[{time.time()-t0:.0f}s]", flush=True)
        if "pos_token" not in out["concepts"]:
            t0 = time.time()
            pos_fams = np.array([C.split_family(sents[i])
                                 for i in acts["pos_sent_idx"]])
            res = probe_concept(acts["pos_rows"], acts["pos_labels"], pos_fams,
                                mlp=False)
            out["concepts"]["pos_token"] = res
            save_out(out, path)
            best = max(res["layers"].items(), key=lambda kv: kv[1]["logreg_mean"])
            print(f"  {model_key} pos_token: n={res['n']} chance={res['chance_majority']:.3f} "
                  f"best L{best[0]} logreg={best[1]['logreg_mean']:.3f} "
                  f"[{time.time()-t0:.0f}s]", flush=True)
        if "sentiment" not in out["concepts"]:
            t0 = time.time()
            res = probe_concept(acts["senti_last"], y_s, fams_s,
                                split_by_family=senti_by_fam, mlp=False)
            out["concepts"]["sentiment"] = res
            save_out(out, path)
            best = max(res["layers"].items(), key=lambda kv: kv[1]["logreg_mean"])
            print(f"  {model_key} sentiment: n={res['n']} chance={res['chance_majority']:.3f} "
                  f"best L{best[0]} logreg={best[1]['logreg_mean']:.3f} "
                  f"[{time.time()-t0:.0f}s]", flush=True)
        # stage B: MLP on headline concepts, merged in
        print(f"== {model_key} (stage B: MLP headline) ==", flush=True)
        spec_by_name = {n: (p, l, m, f) for (n, p, l, m, f) in specs}
        for name in MLP_HEADLINE:
            entry = out["concepts"].get(name)
            if entry is None or "0" not in entry["layers"] or \
                    "mlp_mean" in entry["layers"]["0"]:
                continue
            t0 = time.time()
            if name == "sentiment":
                mres = mlp_concept(acts["senti_last"], y_s, fams_s,
                                   split_by_family=senti_by_fam)
            else:
                pos, labels, mask, fams = spec_by_name[name]
                mres = mlp_concept(acts[pos][mask], labels[mask], fams[mask])
            for layer, vals in mres.items():
                entry["layers"][layer].update(vals)
            save_out(out, path)
            print(f"  {model_key} MLP {name} merged [{time.time()-t0:.0f}s]",
                  flush=True)
        del acts
    print("E1 done.")


if __name__ == "__main__":
    main()
