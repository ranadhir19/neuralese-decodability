"""Recompute ONLY the reference-decoder fields of results/e5_lpn.json with
the held-out-verification decoder (run_e5.ref_decode, fixed version).

Why: the first-pass reference decoder verified candidates on ALL samples
including the solving subset, which accepts spurious solutions at large n
(subset = up to 65 of 128 samples). Its recovery numbers at n >= 40 and
eta = 0.25 were corrupted (recovery ~0.5, mean trials collapsing -- the
signature of immediate spurious acceptance). The polynomial-decoder and
auxiliary-control numbers are unaffected and are NOT touched.

Method: each cell's test set is regenerated with run_e5.main's exact RNG
stream (RandomState(SEED + n*131 + int(eta*1000)); train cell generated
first, then the test cell), which reproduces the original test data
bit-for-bit (verified: the same replication reproduces the recorded
full-h auxiliary accuracies exactly). The fixed decoder is then run on
the same 60 test examples with the same rng_ref seed. The original
first-pass values are preserved under ref_*_firstpass keys.
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import importlib.util
spec = importlib.util.spec_from_file_location("e5", "run_e5.py")
e5 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e5)

AREA = os.path.dirname(os.path.abspath(__file__))
OUT = f"{AREA}/results/e5_lpn.json"
SEED = 20261209


def main():
    out = json.load(open(OUT))
    for eta in e5.ETAS:
        for n in e5.NS:
            key = f"n{n}_eta{eta}"
            cell = out["cells"].get(key)
            if cell is None or cell.get("ref_decoder") == "heldout-v2":
                continue
            t0 = time.time()
            rng = np.random.RandomState(SEED + n * 131 + int(eta * 1000))
            e5.gen_cell(n, eta, e5.N_TRAIN, rng)          # train (discard)
            _, cte, _, rawte = e5.gen_cell(n, eta, e5.N_TEST, rng)
            rng_ref = np.random.RandomState(SEED + 5)
            rec, trials, fails = 0, [], 0
            k = min(e5.REF_EXAMPLES, e5.N_TEST)
            for i in range(k):
                c_hat, t = e5.ref_decode(rawte["a"][i], rawte["b"][i],
                                         rawte["y"][i], n, eta, rng_ref)
                trials.append(t)
                if c_hat is None:
                    fails += 1
                elif c_hat == int(cte[i]):
                    rec += 1
            cell["ref_recovery_firstpass"] = cell["ref_recovery"]
            cell["ref_failures_firstpass"] = cell["ref_failures"]
            cell["ref_mean_trials_firstpass"] = cell["ref_mean_trials"]
            cell["ref_recovery"] = rec / k
            cell["ref_failures"] = fails
            cell["ref_mean_trials"] = float(np.mean(trials))
            cell["ref_decoder"] = "heldout-v2"
            json.dump(out, open(OUT, "w"), indent=1)
            print(f"  {key}: ref {cell['ref_recovery_firstpass']:.3f} -> "
                  f"{cell['ref_recovery']:.3f} (fail {fails}/{k}, mean "
                  f"trials {cell['ref_mean_trials']:.0f}) "
                  f"[{time.time()-t0:.0f}s]", flush=True)
    print("E5 ref fix done.")


if __name__ == "__main__":
    main()
