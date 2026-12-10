#!/usr/bin/env python
"""Leg-2 rematch: uniform matching protocol across loads.

The sweep as run matched each feature to its SAE unit on the CALIBRATION
split (300 sentences). At n = 3072 that split gives every feature only
1-2 occurrences, so no feature met the >= 3-occurrence matching floor
and recovery came out NaN. This script recomputes recovery for ALL
loads with matching on the TRAINING split (1200 sentences; >= 6
occurrences per feature at every load), evaluation on the held-out
test split -- one uniform protocol. SAE trainings are re-run with the
identical calls/seeds as phase_leg2 (train_sae is fully seeded), so the
models are the same ones the sweep evaluated. The original
calibration-matched values are preserved in the state file under
real_calmatched / control_calmatched. Post-hoc protocol repair,
recorded in RESULTS_P3.md.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import importlib.util

spec = importlib.util.spec_from_file_location(
    "p3", os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "run_p3_superposition.py"))
p3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p3)


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    st = p3.load_state()
    tok = AutoTokenizer.from_pretrained(p3.MODEL)
    tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(p3.MODEL)
    model.eval()
    words_full = p3.feature_inventory(tok, max(p3.LOADS))
    layer = st["leg2_pilot"]["layer"]
    pos = st["leg2_pilot"]["position"]
    lam = st["leg2_pilot"]["sae_lam"] or 0.0
    topk2 = st["leg2_pilot"]["sae_topk"]
    W_emb = model.get_input_embeddings().weight.detach().numpy()
    tok_id = {i: tok(" " + w, add_special_tokens=False)["input_ids"]
              for i, w in enumerate(words_full)}
    for n_feat in p3.LOADS:
        key = f"n={n_feat}"
        entry = st["leg2"][key]
        if "real_calmatched" not in entry:
            entry["real_calmatched"] = entry["real"]
            entry["control_calmatched"] = entry["control"]
        data = p3.leg2_data(n_feat, words_full, model, tok)
        Xtr = data[f"R{layer}_{pos}_train"]
        Xte = data[f"R{layer}_{pos}_test"]
        Ztr, Zte = data["Z_train"], data["Z_test"]
        steps = 800 if n_feat <= 768 else (600 if n_feat == 1536 else 400)
        mdl = p3.train_sae(Xtr, n_feat, lam, steps, 256, 2e-3, p3.SEED,
                           tag=f"rematch n={n_feat}", topk=topk2)
        rec_real = p3.matched_recovery(p3.sae_encode(mdl, Xtr), Ztr,
                                       p3.sae_encode(mdl, Xte), Zte)
        We = np.stack([W_emb[np.asarray(tok_id[i])].mean(axis=0)
                       for i in range(n_feat)], axis=1)

        def mix(Z):
            return (Z @ We.T) / (Z.sum(axis=1, keepdims=True) + 1e-9)
        mdl_c = p3.train_sae(mix(Ztr), n_feat, lam, steps, 256, 2e-3,
                             p3.SEED, tag=f"rematch-ctrl n={n_feat}",
                             topk=topk2)
        rec_ctrl = p3.matched_recovery(p3.sae_encode(mdl_c, mix(Ztr)), Ztr,
                                       p3.sae_encode(mdl_c, mix(Zte)), Zte)
        entry["real"] = rec_real
        entry["control"] = rec_ctrl
        entry["matching"] = "training split (uniform rematch; see header)"
        p3.save_state(st)
        print(f"rematch n={n_feat}: real mean={rec_real['mean']:.3f} "
              f"ctrl mean={rec_ctrl['mean']:.3f}", flush=True)
    print("rematch complete")


if __name__ == "__main__":
    main()
