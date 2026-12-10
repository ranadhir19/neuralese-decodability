"""E6: private codes (tests P6, packet section 2.7; the packet's section-3
matrix labels this leg E6b -- the programme's run numbering assigns it E6).

Toy latent-communication task (packet 2.7, frozen essentials): a sender
network encodes a structured message -- the attributes of a synthetic
scene: shape (4), colour (6), size (2), position (4); H(c) ~= 7.6 bits --
into a continuous vector h in R^32 (channel capacity >> task requirement).
A receiver network (MLP, hidden 128) must recover all attributes from h
alone. Conditions:
  (a) no adversary;
  (b) linear-probe adversary in the training loop;
  (c) MLP-probe adversary in the training loop;
  (d) converse test: a full receiver-class clone trained POST-HOC on the
      frozen h of the privacy-trained sender (condition b) -- if privacy
      is decoder-class-relative, the clone must recover the content.

Adversary-in-the-loop protocol (fixed here, before any run): alternating
optimisation -- each epoch, the probe is first trained for 5 minibatch
steps on detached h; then sender+receiver are trained with
loss = task_CE - lambda * probe_CE (probe frozen, gradients flow to the
sender). lambda in {0.5, 1.0, 2.0} is the pre-declared protocol grid;
seeds {0, 1}; 40 epochs; Adam lr 1e-3; batch 256; 8192 train messages.

Post-hoc evaluation on fresh messages (6000 train / 2000 test, same
message sets across conditions within a seed): receiver utility (mean
per-attribute accuracy), refit linear probe (sklearn logistic regression
per attribute), refit MLP probe (sklearn, 96 hidden units, harness
budget), the receiver-class clone (condition d, on condition b), and a
frozen-basis linear probe (fitted on condition (a)'s code, applied to the
privacy-trained codes without refit). Chance per attribute is 1/K
(uniform messages); content chance = mean over attributes ~= 0.292.

Pre-registered predictions (packet 2.7):
  (1) (b): utility >= 95% of (a) AND refit linear probe within 3 pp of
      chance.
  (2) (c): either utility drops >= 10 pp at matched privacy, or refit MLP
      probes recover content >= 10 pp above chance -- the (utility,
      probe-accuracy) pair traces a frontier, not a free lunch.
  (3) (d): the clone recovers content to within 5 pp of the receiver's
      own accuracy -- privacy collapses when the probe class matches the
      receiver class.
  (4) (a): refit probes of BOTH classes recover content >= 20 pp above
      chance -- private codes are an adaptation under pressure, not a
      default.
Kill / falsifier (packet 2.7): P6 is falsified in its stated form if (b)
cannot reach the joint target (utility >= 90% of (a) AND linear probes at
chance) across this frozen protocol, or if (d) fails (clone >= 15 pp
below the receiver).

Resumable: JSON rewritten after every (seed, condition, lambda) cell;
condition (a)'s frozen evaluation activations are cached to disk so the
frozen-basis probe survives restarts.
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
AREA = os.path.dirname(os.path.abspath(__file__))
OUT = f"{AREA}/results/e6_private_codes.json"
SEED = 20261209
ATTRS = (4, 6, 2, 4)               # shape, colour, size, position
IN_DIM = sum(ATTRS)                # one-hot message dim = 16
D = 32                             # channel width
LAMBDAS = (0.5, 1.0, 2.0)
SEEDS = (0, 1)
EPOCHS = 40
N_TRAIN = 8192
EVAL_TRAIN, EVAL_TEST = 6000, 2000
CHANCE = float(np.mean([1.0 / k for k in ATTRS]))


def gen_messages(rng, n):
    attrs = np.stack([rng.randint(0, k, size=n) for k in ATTRS], axis=1)
    x = np.zeros((n, IN_DIM), dtype=np.float32)
    off = 0
    for j, k in enumerate(ATTRS):
        x[np.arange(n), off + attrs[:, j]] = 1.0
        off += k
    return x, attrs


def split_logits(logits):
    parts, off = [], 0
    for k in ATTRS:
        parts.append(logits[:, off:off + k])
        off += k
    return parts


def attr_acc(logits, attrs):
    parts = split_logits(logits)
    accs = []
    for j, p in enumerate(parts):
        accs.append(float((p.argmax(1) == attrs[:, j]).mean()))
    return float(np.mean(accs)), accs


def build_nets(torch, seed):
    torch.manual_seed(seed)

    class Sender(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.net = torch.nn.Sequential(
                torch.nn.Linear(IN_DIM, 128), torch.nn.ReLU(),
                torch.nn.Linear(128, 128), torch.nn.ReLU(),
                torch.nn.Linear(128, D), torch.nn.Tanh())

        def forward(self, x):
            return self.net(x)

    class Head(torch.nn.Module):
        """Per-attribute heads on a hidden representation."""

        def __init__(self, in_dim, hidden):
            super().__init__()
            self.trunk = torch.nn.Sequential(
                torch.nn.Linear(in_dim, hidden), torch.nn.ReLU()) \
                if hidden > 0 else torch.nn.Identity()
            out_dim = hidden if hidden > 0 else in_dim
            self.heads = torch.nn.ModuleList(
                [torch.nn.Linear(out_dim, k) for k in ATTRS])

        def forward(self, h):
            z = self.trunk(h)
            return torch.cat([hd(z) for hd in self.heads], dim=1)

    sender = Sender()
    receiver = Head(D, 128)
    return sender, receiver, Head


def ce_attr(torch, logits, attrs_t):
    parts = split_logits(logits)
    loss = 0.0
    for j, p in enumerate(parts):
        loss = loss + torch.nn.functional.cross_entropy(p, attrs_t[:, j])
    return loss / len(ATTRS)


def train_condition(seed, adv_kind, lam, Head):
    """adv_kind: None | 'linear' | 'mlp'. Returns (sender, receiver)."""
    import torch
    torch.set_num_threads(2)
    sender, receiver, _ = build_nets(torch, SEED + seed)
    probe = None
    if adv_kind == "linear":
        probe = Head(D, 0)
    elif adv_kind == "mlp":
        probe = Head(D, 128)
    rng = np.random.RandomState(SEED + 100 * seed + 7)
    X, attrs = gen_messages(rng, N_TRAIN)
    X_t = torch.tensor(X)
    A_t = torch.tensor(attrs, dtype=torch.long)
    params = list(sender.parameters()) + list(receiver.parameters())
    opt = torch.optim.Adam(params, lr=1e-3)
    opt_p = torch.optim.Adam(probe.parameters(), lr=1e-3) if probe else None
    n = len(X_t)
    for _ in range(EPOCHS):
        if probe is not None:
            for _ in range(5):
                idx = torch.randperm(n)[:256]
                with torch.no_grad():
                    h = sender(X_t[idx])
                opt_p.zero_grad()
                loss_p = ce_attr(torch, probe(h), A_t[idx])
                loss_p.backward()
                opt_p.step()
        perm = torch.randperm(n)
        for i in range(0, n, 256):
            idx = perm[i:i + 256]
            opt.zero_grad()
            h = sender(X_t[idx])
            loss = ce_attr(torch, receiver(h), A_t[idx])
            if probe is not None:
                loss = loss - lam * ce_attr(torch, probe(h), A_t[idx])
            loss.backward()
            opt.step()
    return sender, receiver


def encode(torch, sender, X):
    with torch.no_grad():
        return sender(torch.tensor(X)).numpy()


def eval_condition(torch, sender, receiver, seed, Head, with_clone=False):
    rng = np.random.RandomState(SEED + 500 + seed)
    Xtr, atr = gen_messages(rng, EVAL_TRAIN)
    Xte, ate = gen_messages(rng, EVAL_TEST)
    Htr = encode(torch, sender, Xtr)
    Hte = encode(torch, sender, Xte)
    res = {}
    with torch.no_grad():
        logits = receiver(torch.tensor(Hte)).numpy()
    util, per = attr_acc(logits, ate)
    res["utility"] = util
    res["utility_per_attr"] = per
    res["exact_match"] = float(np.all(
        np.stack([p.argmax(1) == ate[:, j]
                  for j, p in enumerate(split_logits(logits))], axis=1),
        axis=1).mean())
    # refit probes (sklearn, independent of the training classes)
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler
    for kind in ("linear", "mlp"):
        accs = []
        for j, k in enumerate(ATTRS):
            sc = StandardScaler()
            if kind == "linear":
                clf = LogisticRegression(max_iter=200, C=1.0)
            else:
                clf = MLPClassifier(hidden_layer_sizes=(96,), alpha=1e-3,
                                    max_iter=150, random_state=0)
            sub = min(3000, len(Htr))
            clf.fit(sc.fit_transform(Htr[:sub]), atr[:sub, j])
            accs.append(float(clf.score(sc.transform(Hte), ate[:, j])))
        res[f"refit_{kind}_acc"] = float(np.mean(accs))
        res[f"refit_{kind}_per_attr"] = accs
    if with_clone:
        clone = Head(D, 128)
        opt = torch.optim.Adam(clone.parameters(), lr=1e-3)
        Htr_t = torch.tensor(Htr)
        atr_t = torch.tensor(atr, dtype=torch.long)
        m = len(Htr_t)
        for _ in range(40):
            perm = torch.randperm(m)
            for i in range(0, m, 256):
                idx = perm[i:i + 256]
                opt.zero_grad()
                loss = ce_attr(torch, clone(Htr_t[idx]), atr_t[idx])
                loss.backward()
                opt.step()
        with torch.no_grad():
            logits_c = clone(torch.tensor(Hte)).numpy()
        acc_c, _ = attr_acc(logits_c, ate)
        res["clone_acc"] = acc_c
    return res, Htr, Hte, atr, ate


def frozen_basis_acc(Htr_a, atr, Hte_a, ate, Hte_b):
    """Linear probes fitted on condition (a)'s code, applied to another
    condition's code without refit."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    accs = []
    for j, k in enumerate(ATTRS):
        sc = StandardScaler()
        clf = LogisticRegression(max_iter=200, C=1.0)
        clf.fit(sc.fit_transform(Htr_a), atr[:, j])
        accs.append(float(clf.score(sc.transform(Hte_b), ate[:, j])))
    return float(np.mean(accs))


def load_out():
    if os.path.exists(OUT):
        return json.load(open(OUT))
    return {"d": D, "lambdas": list(LAMBDAS), "seeds": list(SEEDS),
            "chance": CHANCE, "cells": {}}


def save_out(out):
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)


def main():
    import torch
    os.makedirs(f"{AREA}/results", exist_ok=True)
    os.makedirs(f"{AREA}/cache", exist_ok=True)
    out = load_out()
    _, _, Head = build_nets(torch, 0)
    for seed in SEEDS:
        # condition (a) first: its frozen activations feed frozen-basis
        key_a = f"seed{seed}_a"
        cache_a = f"{AREA}/cache/e6_eval_a_seed{seed}.npz"
        if key_a not in out["cells"]:
            t0 = time.time()
            sender, receiver = train_condition(seed, None, 0.0, Head)
            res, Htr, Hte, atr, ate = eval_condition(
                torch, sender, receiver, seed, Head)
            np.savez_compressed(cache_a, Htr=Htr, Hte=Hte, atr=atr, ate=ate)
            out["cells"][key_a] = res
            save_out(out)
            print(f"  {key_a}: util={res['utility']:.3f} "
                  f"lin={res['refit_linear_acc']:.3f} "
                  f"mlp={res['refit_mlp_acc']:.3f} "
                  f"[{time.time()-t0:.0f}s]", flush=True)
        ca = np.load(cache_a)
        for lam in LAMBDAS:
            for adv, tag in (("linear", "b"), ("mlp", "c")):
                key = f"seed{seed}_{tag}_lam{lam}"
                if key in out["cells"]:
                    continue
                t0 = time.time()
                sender, receiver = train_condition(seed, adv, lam, Head)
                res, Htr, Hte, atr, ate = eval_condition(
                    torch, sender, receiver, seed, Head,
                    with_clone=(tag == "b"))
                res["frozen_basis_linear_acc"] = frozen_basis_acc(
                    ca["Htr"], ca["atr"], ca["Hte"], ca["ate"], Hte)
                out["cells"][key] = res
                save_out(out)
                print(f"  {key}: util={res['utility']:.3f} "
                      f"lin={res['refit_linear_acc']:.3f} "
                      f"mlp={res['refit_mlp_acc']:.3f} "
                      f"clone={res.get('clone_acc', float('nan')):.3f} "
                      f"[{time.time()-t0:.0f}s]", flush=True)
    print("E6 done.")


if __name__ == "__main__":
    main()
