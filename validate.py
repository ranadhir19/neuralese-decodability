#!/usr/bin/env python3
"""Validate the headline numbers of 'The Decodability Boundary of Neuralese'.

Recomputes / re-derives every checked value FROM the deposited results JSONs
(deposit/results/*.json) and asserts it matches the value stated in the
manuscript (paper/manuscript.md) / consolidated results record
(RESULTS_E1E6.md, deposited alongside this file).

Stated values below are transcribed from the manuscript/RESULTS text, each
with its source noted. Tolerances: values stated to 3 decimal places are
checked by rounding the recomputed value to 3 dp and comparing exactly
(round3), unless a check states a looser, manuscript-stated bound (e.g.
"the corrected 5.5 band claims", whose derivation is recorded at the E5 checks).

Prints one PASS/FAIL line per check and exits non-zero if any check fails.
Stdlib only. Run:  python3 validate.py
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")

CHECKS = []  # (name, ok, detail)


def check(name, ok, detail=""):
    CHECKS.append((name, bool(ok), detail))


def load(name):
    with open(os.path.join(RES, name)) as f:
        return json.load(f)


def r3(x):
    return round(float(x), 3)


def close3(name, recomputed, stated, detail=""):
    check(name, r3(recomputed) == r3(stated),
          f"recomputed={recomputed:.6f} (rounds to {r3(recomputed):.3f}); stated={stated:.3f} {detail}")


def best_layer(model, concept):
    layers = model["concepts"][concept]["layers"]
    layer, vals = max(layers.items(), key=lambda kv: kv[1]["logreg_mean"])
    return int(layer), vals["logreg_mean"]


# --------------------------------------------------------------------- E1
# Manuscript abstract + section 5.1; RESULTS_E1E6.md E1 table.
E1_STATED = {
    # model file -> {concept: (best layer, best logreg mean)} as stated
    "e1_pythia-160m.json": {
        "negation": (5, 0.525), "negation_at_noun": (2, 0.516),
        "number": (2, 0.984), "sentiment": (8, 0.743),
    },
    "e1_gpt2.json": {
        "negation": (9, 0.539), "negation_at_noun": (6, 0.513),
        "number": (2, 0.984), "sentiment": (9, 0.780),
    },
}
SURFACE_CEILING = ["noun_class", "animal_identity", "object_identity",
                   "colour", "tense"]  # stated best-layer logreg = 1.000, both models

for fname, stated in E1_STATED.items():
    model = load(fname)
    tag = model["model"]
    neg = model["concepts"]["negation"]
    close3(f"E1[{tag}] negation chance level = 0.505",
           neg["chance_majority"], 0.505)
    for concept, (layer, value) in stated.items():
        bl, bv = best_layer(model, concept)
        check(f"E1[{tag}] {concept} best layer = L{layer}",
              bl == layer, f"recomputed best layer=L{bl}")
        close3(f"E1[{tag}] {concept} best-layer logreg = {value:.3f}", bv, value)
    # Causal boundary: sentence-level negation at every layer lies in the
    # manuscript abstract's stated band 0.51-0.54 (chance 0.505).
    vals = [v["logreg_mean"] for v in neg["layers"].values()]
    check(f"E1[{tag}] negation at chance at EVERY layer (all in 0.51-0.54)",
          all(0.505 <= v <= 0.545 for v in vals),
          f"recomputed layer range = {min(vals):.3f}..{max(vals):.3f}")
    # Noun position (also causally pre-negator in the battery design):
    # section 5.1 states it stays "within a few points of chance" at every
    # layer; checked as |accuracy - chance| <= 0.04 at every layer.
    noun = model["concepts"]["negation_at_noun"]
    vals = [v["logreg_mean"] for v in noun["layers"].values()]
    check(f"E1[{tag}] negation_at_noun within 0.04 of chance at every layer",
          all(abs(v - noun["chance_majority"]) <= 0.04 for v in vals),
          f"recomputed layer range = {min(vals):.3f}..{max(vals):.3f}, chance={noun['chance_majority']:.3f}")
    # First position that can see the negator: negation_at_last = 1.000.
    last = model["concepts"]["negation_at_last"]["layers"]
    if tag == "pythia-160m":
        # Manuscript 5.1: 1.000 from layer 1 onward; layer 0 is 0.497 (~chance).
        ok = all(r3(last[str(l)]["logreg_mean"]) == 1.000 for l in range(1, 13))
        check("E1[pythia-160m] negation_at_last = 1.000 at layers 1-12", ok,
              "recomputed: " + ", ".join(f"L{l}={last[str(l)]['logreg_mean']:.3f}" for l in range(0, 3)) + ", ...")
        close3("E1[pythia-160m] negation_at_last layer 0 = 0.497",
               last["0"]["logreg_mean"], 0.497)
    else:
        ok = all(r3(v["logreg_mean"]) == 1.000 for v in last.values())
        check("E1[gpt2] negation_at_last = 1.000 at every layer (from layer 0)", ok,
              "recomputed: " + ", ".join(f"L{l}={last[str(l)]['logreg_mean']:.3f}" for l in range(0, 3)) + ", ...")
    # Surface-concept ceilings: 1.000 at best layer, both models.
    for concept in SURFACE_CEILING:
        _, bv = best_layer(model, concept)
        close3(f"E1[{tag}] surface ceiling {concept} best-layer logreg = 1.000", bv, 1.000)

# --------------------------------------------------------------------- E3
# Manuscript 5.2 / RESULTS E3: Pythia-160m layer 8, noun position, n=4200.
e3 = load("e3_rotate.json")
check("E3 rotation layer = 8", e3["layer"] == 8, f"recomputed layer={e3['layer']}")
check("E3 rotation n = 4200", e3["n"] == 4200, f"recomputed n={e3['n']}")
for concept, stated_orig in [("noun_class", 1.000), ("number", 0.979), ("colour", 1.000)]:
    p = e3["probes"][concept]
    close3(f"E3 probe {concept} original accuracy = {stated_orig:.3f}", p["original"], stated_orig)
    check(f"E3 probe {concept} exactly invariant under rotation (original == rotated)",
          p["original"] == p["rotated"],
          f"original={p['original']:.6f} rotated={p['rotated']:.6f}")
t = e3["transfer"]
close3("E3 mean best Jaccard = 0.509", t["mean_best_jaccard"], 0.509)
close3("E3 median best Jaccard = 0.481", t["median_best_jaccard"], 0.481)
close3("E3 fraction of dims with best Jaccard >= 0.5 = 0.427", t["frac_dims_jaccard_ge_0.5"], 0.427)
close3("E3 mean max |corr| to any rotated dim = 0.722", t["mean_max_abs_corr"], 0.722)
close3("E3 chance Jaccard approx = 0.005", t["chance_jaccard_approx"], 0.005)

# --------------------------------------------------------------------- E2
# Manuscript 5.3: raw transfer fails; ~50 supervised anchors saturate the
# synthetic concepts; sentiment needs near-complete anchor sets.
e2 = load("e2_alignment.json")
RAW_RANGES = {  # stated in manuscript 5.3 text
    "animal_identity": (0.000, 0.304), "colour": (0.16, 0.34),
    "number": (0.35, 0.60), "sentiment": (0.46, 0.54),
}
for concept, (lo, hi) in RAW_RANGES.items():
    vals = [v["cross_raw"] for d in e2["directions"].values()
            for v in d[concept]["layers"].values()]
    check(f"E2 raw cross-model transfer range for {concept} within stated {lo}-{hi}",
          min(vals) >= lo - 0.005 and max(vals) <= hi + 0.005,
          f"recomputed range = {min(vals):.3f}..{max(vals):.3f}")
# Anchor saturation at 50 anchors for synthetic concepts: manuscript states
# 50 anchors "already reach the within-model ceiling ... at nearly every
# layer in both directions". Checked as: every synthetic cell within 0.01
# of its target ceiling AND at least 90% of cells at the ceiling (<=0.001).
syn_cells = []
for dname, directions in e2["directions"].items():
    for concept in ("animal_identity", "colour", "number"):
        for layer, v in directions[concept]["layers"].items():
            syn_cells.append((dname, concept, layer,
                              v["anchors_50_ridge"], v["ceiling_tgt"]))
n_at = sum(1 for *_x, a, c in syn_cells if abs(a - c) <= 0.001)
check("E2 50-anchor ridge within 0.01 of target ceiling in ALL synthetic cells "
      "(animal_identity, colour, number; both directions, all layers)",
      all(abs(a - c) <= 0.01 for *_x, a, c in syn_cells),
      f"{len(syn_cells)} cells; worst gap = {max(abs(a-c) for *_x, a, c in syn_cells):.3f}")
check("E2 50-anchor ridge at ceiling (<=0.001) in >=90% of synthetic cells ('nearly every layer')",
      n_at / len(syn_cells) >= 0.90,
      f"{n_at}/{len(syn_cells)} cells at ceiling")
# Worked sentiment example, manuscript 5.3: Pythia->GPT-2, layer 8.
s = e2["directions"]["pythia->gpt2"]["sentiment"]["layers"]["8"]
close3("E2 sentiment pythia->gpt2 L8 raw transfer = 0.524", s["cross_raw"], 0.524)
close3("E2 sentiment pythia->gpt2 L8 anchors_100 ridge = 0.722", s["anchors_100_ridge"], 0.722)
close3("E2 sentiment pythia->gpt2 L8 anchors_all ridge = 0.748", s["anchors_all_ridge"], 0.748)
# Sentiment does NOT saturate at 50 anchors (contrast with synthetic):
# at least one direction/layer must still be >0.05 below ceiling at 50.
sent_gaps = [v["ceiling_tgt"] - v["anchors_50_ridge"]
             for d in e2["directions"].values() for v in d["sentiment"]["layers"].values()]
check("E2 sentiment not saturated at 50 anchors (max gap to ceiling > 0.05)",
      max(sent_gaps) > 0.05, f"max gap = {max(sent_gaps):.3f}")

# --------------------------------------------------------------------- E4
# Manuscript 5.4 / RESULTS E4: pooled channel fit R^2 = 0.994.
e4 = load("e4_information_destruction.json")
fit = e4["channel_fit"]
close3("E4 pooled Gaussian-channel fit R^2 = 0.994", fit["pooled_r2"], 0.994)
close3("E4 shared-r channel fit R^2 = 0.989", fit["shared_r2"], 0.989)
for concept, stated_r2 in [("number", 0.928), ("negation_at_last", 0.919), ("sentiment", 0.922)]:
    close3(f"E4 per-concept channel fit R^2 [{concept}] = {stated_r2:.3f}",
           fit["per_concept"][concept]["r2"], stated_r2)
# Quantisation collapse falsified for token-identity concepts: margins flat
# from b=16 down to b=1 (margin at b=1 equals the clean margin).
for concept in ("noun_class", "animal_identity", "colour", "number", "negation_at_last"):
    c = e4["concepts"][concept]
    check(f"E4 quantisation margin flat to b=1 [{concept}] (b=1 margin == clean margin)",
          r3(c["quant"]["1"]["margin"]) == r3(c["clean"]["margin"]),
          f"clean={c['clean']['margin']:.3f} b=1={c['quant']['1']['margin']:.3f}")
close3("E4 sentiment margin at b=1 = 0.127",
       e4["concepts"]["sentiment"]["quant"]["1"]["margin"], 0.127)

# --------------------------------------------------------------------- E5
# Manuscript 5.5 / RESULTS E5: 18 cells (eta x n); polynomial-budget decoders
# at chance in all cells; bounded exponential reference decoder recovers.
e5 = load("e5_lpn.json")
cells = e5["cells"]
check("E5 cell count = 18", len(cells) == 18, f"recomputed cells={len(cells)}")
check("E5 grid dimensions (m=128, train=1500, test=500, ref cap=20000)",
      (e5["m_samples"], e5["n_train"], e5["n_test"], e5["ref_max_trials"]) == (128, 1500, 500, 20000),
      f"recomputed m={e5['m_samples']} train={e5['n_train']} test={e5['n_test']} cap={e5['ref_max_trials']}")
# DERIVATION OF THIS BAND CHECK (recorded 2026-12-10, fold-in pass).
# The deposit-time check asserted the manuscript's ORIGINAL sentence --
# "Every polynomial-budget decoder is within +/-5 points of chance in all
# eighteen cells" -- as a two-sided bound |advantage| <= 0.05 per cell, and
# it FAILED on exactly two cells (n16_eta0.05 MLP -0.086; n32_eta0.25 MLP
# -0.052), both BELOW chance. The sentence was factually wrong; the JSONs
# were always the record. The manuscript text has been corrected (never
# the data, never the check to fit uncorrected text). The corrected
# sentence (manuscript 5.5) claims exactly three things:
#   (i)   no polynomial-budget decoder EXCEEDS chance by more than
#         5 points in any cell -- a one-sided positive bound -- with the
#         maximum positive advantage stated as +4.8 points;
#   (ii)  the largest absolute deviation is 8.6 points BELOW chance;
#   (iii) only two of the thirty-six decoder values fall outside
#         +/-5 points, both of them below chance.
# The checks below are re-derived from those three claims and nothing else.
all_advs = []
for key in sorted(cells):
    v = cells[key]
    advs = {"logreg": v["logreg_acc"] - 0.5}
    if "mlp_acc" in v:
        advs["mlp"] = v["mlp_acc"] - 0.5
    if "readout_acc" in v:
        advs["readout_acc"] = v["readout_acc"] - 0.5
    all_advs.extend(advs.values())
    check(f"E5[{key}] no polynomial decoder exceeds chance by > +0.05 (corrected manuscript 5.5 claim)",
          all(a <= 0.05 for a in advs.values()),
          "advantages: " + ", ".join(f"{k}={a:+.3f}" for k, a in advs.items()))
check("E5 max positive advantage over all decoder values = +0.048 (manuscript 5.5)",
      r3(max(all_advs)) == 0.048, f"recomputed max = {max(all_advs):+.3f}")
check("E5 largest absolute deviation = -0.086, below chance (manuscript 5.5)",
      r3(min(all_advs)) == -0.086, f"recomputed min = {min(all_advs):+.3f}")
_outside = [a for a in all_advs if abs(a) > 0.05]
check("E5 exactly 2 of 36 decoder values outside +/-0.05, both negative (manuscript 5.5)",
      len(all_advs) == 36 and len(_outside) == 2 and all(a < 0 for a in _outside),
      f"n values = {len(all_advs)}; outside = {[f'{a:+.3f}' for a in _outside]}")
# Registered test point (prediction 1, polynomial clause): n=48, eta=0.125,
# all advantages < +0.02.
v = cells["n48_eta0.125"]
advs = [v["logreg_acc"] - 0.5, v["mlp_acc"] - 0.5, v["readout_acc"] - 0.5]
check("E5 registered test point n=48 eta=0.125: all poly advantages < +0.02 and match stated "
      "(-0.013, -0.042, -0.014)",
      all(a < 0.02 for a in advs) and [r3(a) for a in advs] == [-0.013, -0.042, -0.014],
      "recomputed advantages: " + ", ".join(f"{a:+.3f}" for a in advs))
# Reference decoder recovery curve at eta=0.125, n=16..64 (manuscript 5.5).
for n, stated_rec in [(16, 1.000), (24, 1.000), (32, 0.883), (40, 0.850), (48, 0.567), (64, 0.200)]:
    close3(f"E5 reference recovery eta=0.125 n={n} = {stated_rec:.3f}",
           cells[f"n{n}_eta0.125"]["ref_recovery"], stated_rec)

# --------------------------------------------------------------------- E6
# Manuscript 5.6 / RESULTS E6: refit probes recover content at 1.000 in every
# configuration; advantage +0.708 over the 0.292 content chance level.
e6 = load("e6_private_codes.json")
close3("E6 content chance level = 0.292", e6["chance"], 0.292)
check("E6 cell count = 14 (2 seeds x conditions a, b x 3 lambdas, c x 3 lambdas)",
      len(e6["cells"]) == 14, f"recomputed cells={len(e6['cells'])}")
for key in sorted(e6["cells"]):
    v = e6["cells"][key]
    check(f"E6[{key}] refit linear AND refit MLP probe accuracy = 1.000 "
          f"(advantage +0.708 over chance)",
          r3(v["refit_linear_acc"]) == 1.000 and r3(v["refit_mlp_acc"]) == 1.000
          and r3(v["refit_linear_acc"] - e6["chance"]) == 0.708,
          f"refit_linear={v['refit_linear_acc']:.3f} refit_mlp={v['refit_mlp_acc']:.3f} "
          f"advantage={v['refit_linear_acc'] - e6['chance']:+.3f}")
# Condition (a) utility and clone recovery in condition (b).
for seed in (0, 1):
    close3(f"E6 seed{seed} condition (a) utility = 1.000",
           e6["cells"][f"seed{seed}_a"]["utility"], 1.000)
    for lam in ("0.5", "1.0", "2.0"):
        close3(f"E6 seed{seed} condition (b) lam={lam} clone accuracy = 1.000 "
               f"(= receiver utility, gap 0.000)",
               e6["cells"][f"seed{seed}_b_lam{lam}"]["clone_acc"], 1.000)

# --------------------------------------------------------------------- P3
# Manuscript 5.7. The P3 leg landed 2026-12-10; the provisional stub that
# used to sit here checked well-formedness only, because the manuscript
# then made no empirical P3 claim. It now does, so the headline numbers
# of 5.7 are checked against the final results files.
p3 = load("p3_superposition.json")
ora = load("p3_oracle_diag.json")
ana = p3["analysis"]
close3("P3 Leg 1 best-decoder contour MAD vs Donoho-Tanner = 0.019 (manuscript 5.7)",
       ana["leg1_contours"]["best"]["MAD"], 0.019)
close3("P3 Leg 1 LASSO contour MAD = 0.032 (manuscript 5.7)",
       ana["leg1_contours"]["lasso"]["MAD"], 0.032)
close3("P3 Leg 1 OMP contour MAD = 0.061 (manuscript 5.7)",
       ana["leg1_contours"]["omp"]["MAD"], 0.061)
# LP validation arm: rho50 per bracketed delta by linear interpolation of
# the recovery rate; manuscript: within 0.026 of the curve at every
# bracketed delta (0.242 vs 0.243 at delta=0.2; 0.500 vs 0.499 at 0.7).
from collections import defaultdict
_lp_pts = defaultdict(list)
for _e in ana["lp_validation"]:
    _dl, _rho = _e["cell"].split("|")
    _lp_pts[_dl.split("=")[1]].append((float(_rho.split("=")[1]), _e["rate"]))
_lp_r50 = {}
for _dl, _pts in _lp_pts.items():
    _pts.sort()
    for (_r1, _a), (_r2, _b) in zip(_pts, _pts[1:]):
        if _a >= 0.5 >= _b:
            _lp_r50[_dl] = _r1 + (0.5 - _a) * (_r2 - _r1) / (_b - _a)
            break
_lp_diffs = {dl: abs(_lp_r50[dl] - ana["rho_DT"][dl]) for dl in _lp_r50}
check("P3 LP arm rho50 within 0.026 of Donoho-Tanner at every bracketed delta (manuscript 5.7)",
      bool(_lp_diffs) and max(_lp_diffs.values()) <= 0.026 + 1e-9,
      "diffs: " + ", ".join(f"d={dl}: {v:.3f}" for dl, v in sorted(_lp_diffs.items())))
close3("P3 LP rho50 at delta=0.2 = 0.242 (manuscript 5.7)", _lp_r50["0.2"], 0.242)
close3("P3 LP rho50 at delta=0.7 = 0.500 (manuscript 5.7)", _lp_r50["0.7"], 0.500)
# Leg 1 SAE arm: exact recovery 0 in all 126 cells; dictionary never forms.
_sae_rates = [c["rate"]["sae"] for _dc in p3["leg1"].values() for c in _dc["cells"].values()]
_dict_frac = [_dc["sae_dict_recovery"]["frac_gt_09"] for _dc in p3["leg1"].values()]
check("P3 Leg 1 trained-SAE exact recovery = 0 in all 126 cells (manuscript 5.7)",
      len(_sae_rates) == 126 and all(r == 0.0 for r in _sae_rates),
      f"cells = {len(_sae_rates)}; max rate = {max(_sae_rates)}")
check("P3 Leg 1 SAE dictionary alignment frac(|cos|>0.9) = 0.000 at every delta (manuscript 5.7)",
      all(f == 0.0 for f in _dict_frac), f"fracs = {_dict_frac}")
# Leg 2: trained-SAE recovery by load, real and control arms.
for _n, _sr, _sc in [(384, 0.176, 0.222), (768, 0.092, 0.128),
                     (1536, 0.059, 0.080), (3072, 0.028, 0.034)]:
    close3(f"P3 Leg 2 SAE recovery at n={_n} (real) = {_sr:.3f} (manuscript 5.7)",
           p3["leg2"][f"n={_n}"]["real"]["mean"], _sr)
    close3(f"P3 Leg 2 SAE recovery at n={_n} (control) = {_sc:.3f} (manuscript 5.7)",
           p3["leg2"][f"n={_n}"]["control"]["mean"], _sc)
# Oracle diagnostic: localises the failure to dictionary learning.
close3("P3 oracle-dictionary recovery (control, n=384) mean = 0.975 (manuscript 5.7)",
       ora["control_n384_oracle_topk_recovery"]["mean"], 0.975)
close3("P3 oracle-dictionary recovery (control, n=384) median = 0.983 (manuscript 5.7)",
       ora["control_n384_oracle_topk_recovery"]["median"], 0.983)
close3("P3 trained-SAE recovery (control, n=384) = 0.166 (manuscript 5.7)",
       ora["control_n384_trained_sae_recovery_mean"], 0.166)
close3("P3 ridge ceiling on real representations (n=384) = 0.793 (manuscript 5.7)",
       ora["real_n384_ridge_ceiling_L6_mean"], 0.793)

# ------------------------------------------------- E2 delta leg (P2, 5.3)
# Follow-on leg (LEGS_P2DELTA_BREADTH_2026-12-11): delta measured on three
# pairs; two-term law fitted per cell; verdicts T1-T5 as pre-registered.
_dv = load("e2_delta_values.json")
_dc = load("e2_delta_curves.json")
_df = load("e2_delta_fits.json")


def _pair_mean_delta(pair):
    vals = [c["delta_D5"] for dn in _dv[pair].values()
            for cn in dn.values() for c in cn["layers"].values()]
    return sum(vals) / len(vals)


for _p, _stated in [("i", 0.047), ("ii", 0.174), ("iii", 0.044)]:
    close3(f"E2-delta pair ({_p}) mean delta (D5) = {_stated:.3f} "
           f"(manuscript 5.3)", _pair_mean_delta(_p), _stated)
for _p, _stated in [("i", 0.000), ("ii", 0.009), ("iii", 0.004)]:
    close3(f"E2-delta pair ({_p}) mean fitted kappa = {_stated:.3f} "
           f"(manuscript 5.3/6.2)", _df["by_pair"][_p]["mean_kappa_all"],
           _stated)
close3("E2-delta Spearman rho(delta, kappa) = 0.348 (manuscript 5.3)",
       _df["T1"]["spearman_rho"], 0.348)
check("E2-delta Spearman one-sided p < 0.001 (manuscript 5.3: 3e-5)",
      _df["T1"]["p_one_sided"] < 0.001,
      f"p = {_df['T1']['p_one_sided']:.2e}")
check("E2-delta K-C ordering clause fails (manuscript 5.3/6.2): "
      "delta order != kappa order",
      _df["T1"]["ordering_match"] is False,
      f"by delta {_df['T1']['pair_order_by_delta']}; "
      f"by kappa {_df['T1']['pair_order_by_kappa']}")
check("E2-delta T2 kappa(0)=0: pair (i) mean kappa <= 0.02 (manuscript 5.3)",
      _df["T2"]["pass"] is True and _df["by_pair"]["i"]["mean_kappa_all"]
      <= 0.02, f"mean kappa = {_df['by_pair']['i']['mean_kappa_all']:.5f}")
check("E2-delta T3 prediction (1): pair (i) >= 90% of ceiling by 500 "
      "anchors (manuscript 5.3: 99.8%)",
      _df["T3"]["pass"] is True and _df["T3"]["mean_ratio_500"] >= 0.99,
      f"ratio = {_df['T3']['mean_ratio_500']:.4f}")
check("E2-delta T4 prediction (2) falsified: pair (iii) mean kappa < 0.10 "
      "(manuscript 5.3: 0.004)",
      _df["T4"]["pass"] is False and _df["by_pair"]["iii"]["mean_kappa_all"]
      < 0.01, f"mean kappa = {_df['by_pair']['iii']['mean_kappa_all']:.4f}")
_senti_ii = [c["kappa"] for c in _df["cells"] if c["pair"] == "ii"
             and c["concept"] == "sentiment"]
close3("E2-delta pair (ii) sentiment mean kappa = 0.035 (manuscript 5.3)",
       sum(_senti_ii) / len(_senti_ii), 0.035)
check("E2-delta P2(a) kill line does not fire (manuscript 6.2)",
      _df["P2a_kill_line"]["kill_line_fires"] is False,
      f"ratio = {_df['P2a_kill_line']['ratio_all_overall']:.3f}")
check("E2-delta T5: exactly 6 P2(b) kill-line cells, all ceiling-saturated "
      "(manuscript 5.3/6.2)",
      _df["T5"]["n_kill_cells"] == 6 and all(
          k["distmatch"] >= 0.98 for k in _df["T5"]["kill_cells"]),
      f"cells = {_df['T5']['n_kill_cells']}")

# --------------------------------------- E5 trained-encoder arm (P5, 5.5)
_enc = load("e5_lpn_encoder.json")
_ctl = load("e5_lpn.json")
check("E5-enc inverse readout bit-accuracy = 1.000 in all 12 cells "
      "(manuscript 5.5)",
      len(_enc["cells"]) == 12 and all(
          abs(c["recon_bit_acc_inv"] - 1.0) < 1e-9
          for c in _enc["cells"].values()),
      f"cells = {len(_enc['cells'])}")
close3("E5-enc trained-head reconstruction minimum = 0.527 "
       "(manuscript 5.5: 0.53-0.68)",
       min(c["recon_bit_acc"] for c in _enc["cells"].values()), 0.527)
close3("E5-enc trained-head reconstruction maximum = 0.675 "
       "(manuscript 5.5: 0.53-0.68)",
       max(c["recon_bit_acc"] for c in _enc["cells"].values()), 0.675)
check("E5-enc aux concept from h >= 0.95 in all 12 cells (manuscript 5.5: "
      "0.988-1.000)",
      all(c["aux_logreg_h"] >= 0.95 for c in _enc["cells"].values()),
      f"min = {min(c['aux_logreg_h'] for c in _enc['cells'].values()):.3f}")
for _k in ["n16_eta0.125", "n24_eta0.125", "n32_eta0.125", "n40_eta0.125",
           "n16_eta0.05", "n32_eta0.05", "n16_eta0.25", "n32_eta0.25"]:
    check(f"E5-enc reference-through-encoder = control at {_k} "
          f"(manuscript 5.5)",
          abs(_enc["cells"][_k]["ref_recovery_recon"]
              - _ctl["cells"][_k]["ref_recovery"]) < 1e-9,
          f"enc = {_enc['cells'][_k]['ref_recovery_recon']:.3f}; "
          f"ctl = {_ctl['cells'][_k]['ref_recovery']:.3f}")
_c48 = _enc["cells"]["n48_eta0.125"]
check("E5-enc prediction (1) at n=48, eta=0.125: all advantages < 2pp "
      "(manuscript 5.5)",
      all(abs(_c48[f] - 0.5) < 0.02
          for f in ("logreg_h", "mlp_h", "readout_h")),
      f"advs = {[round(_c48[f] - 0.5, 3) for f in ('logreg_h', 'mlp_h', 'readout_h')]}")
_c64 = _enc["cells"]["n64_eta0.125"]
check("E5-enc kill line does not fire at n=64, eta=0.125: max advantage "
      "< 10pp (manuscript 5.5: +4.4pp)",
      max(_c64[f] - 0.5 for f in ("logreg_h", "mlp_h", "readout_h")) < 0.10,
      f"max adv = {max(_c64[f] - 0.5 for f in ('logreg_h', 'mlp_h', 'readout_h')):.3f}")
_maxadv = max(c[f] - 0.5 for c in _enc["cells"].values()
              for f in ("logreg_h", "mlp_h", "readout_h"))
check("E5-enc no decoder exceeds +5pp advantage in any cell (manuscript "
      "5.5/6.1)", _maxadv <= 0.05, f"max adv = {_maxadv:.3f}")

# ------------------------------------------------------------------ report
fails = 0
for name, ok, detail in CHECKS:
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" -- {detail}" if detail else ""))
    fails += (not ok)
print(f"\n{len(CHECKS) - fails}/{len(CHECKS)} checks passed; {fails} failed.")
sys.exit(1 if fails else 0)
