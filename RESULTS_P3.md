# RESULTS — P3 superposition leg (packet §3 matrix row "E4"; run as run_p3_superposition.py)

Executed 2026-12-10, after E1–E6. Driver: `run_p3_superposition.py`;
machine-readable results: `results/p3_superposition.json`; run logs:
`results/run_p3_all.log`, `run_p3_all2.log` (Leg 1 + LP),
`run_p3_all5.log` (Leg 2). $0 spend, local CPU only, no pushes.
All verdicts graded against the packet's pre-registered criteria as written.

## Leg 1 — synthetic superposition grid: PREDICTION (1) CONFIRMED

Design (packet §2.4 Leg 1, implementation choices in the driver docstring):
n = 512 features; δ = d/n ∈ {0.1, …, 0.9}; ρ = k/d ∈ {0.05, …, 0.70};
30 trials/cell; one Gaussian W (entries N(0, 1/d)) per (n, d) shared by all
decoders; z exactly-k sparse with signed Gaussian nonzeros; noiseless.
Success = relative L2 error ≤ 0.01. Decoders: OMP (oracle k), LASSO in its
basis-pursuit limit (α = 3e-6 + least-squares debias on the selected
support), a trained SAE (m = 2n; variant selected by a pre-sweep pilot),
and exact basis pursuit by LP (HiGHS) as a validation arm on the cells
bracketing each δ's transition (12 trials/cell). ρ_DT(δ) is the
Donoho–Tanner weak threshold in its exact statistical-dimension form
(Amelunxen et al.), verified scale-free (identical at n = 512 and
n = 100,000).

**Empirical 50%-recovery contour ρ50 vs ρ_DT:**

| δ | ρ_DT | best-of ρ50 | dev | LASSO ρ50 | OMP ρ50 | LP ρ50 |
|---|---|---|---|---|---|---|
| 0.1 | 0.189 | 0.235 | 0.046 | 0.082 | 0.235 | — (no crossing in bracket) |
| 0.2 | 0.243 | 0.275 | 0.032 | 0.183 | 0.275 | 0.242 |
| 0.3 | 0.291 | 0.317 | 0.026 | 0.259 | 0.317 | 0.293 |
| 0.4 | 0.337 | 0.344 | 0.007 | 0.321 | 0.344 | 0.350 |
| 0.5 | 0.386 | 0.379 | 0.007 | 0.371 | 0.379 | 0.378 |
| 0.6 | 0.438 | 0.433 | 0.005 | 0.433 | 0.405 | 0.464 |
| 0.7 | 0.499 | 0.493 | 0.006 | 0.493 | 0.432 | 0.500 |
| 0.8 | 0.573 | 0.569 | 0.004 | 0.569 | 0.443 | 0.575 |
| 0.9 | 0.678 | 0.639 | 0.039 | 0.639 | 0.475 | 0.686 |

**MAD of the best-of contour = 0.019 ≤ 0.05 → prediction (1) CONFIRMED.**
The contour is sharp at every δ (rates move from ≥ 0.9 to ≤ 0.1 within
Δρ ≈ 0.1–0.15 for the ℓ1-family decoders) — a phase transition, not a
graceful degradation; the falsifier (smooth linear degradation, no
trackable contour) does not obtain. The exact-LP arm tracks ρ_DT to
within 0.026 at every δ where a crossing was bracketed, i.e. the
transition is the Donoho–Tanner transition, not an artefact of the
cheaper decoders. Per-decoder MADs: LASSO (debiased) 0.032 — within
tolerance except at δ = 0.1–0.2, where a support-overflow guard in the
debias step (|S| > d returns zero) depresses its contour; the LP arm
supersedes it there. OMP 0.061 — outside tolerance: the greedy decoder
tracks the boundary at low δ and falls increasingly inside it at high
δ (0.475 vs 0.678 at δ = 0.9), the expected greedy-vs-ℓ1 gap.

**The SAE arm is a clean negative.** The trained SAE's exact-recovery
rate is 0.00 in all 126 cells, its mean relative error is ≈ 1.00 at
every cell (its readout carries no signal about z), and its learned
dictionary does not align with the ground truth at any δ (mean best
|cos| between learned decoder atoms and true W columns 0.20–0.46;
fraction of features matched at |cos| > 0.9 is 0.000 everywhere).
This was not for want of tuning: the calibration record behind the
pilot covers L1 coefficients across a 300× range (1e-4 … 3e-2, plus
0.03–0.3 in diagnostics), a TopK variant, tied-weight initialisation,
negative encoder-bias initialisation, and 500–3000 training steps;
no variant sparsified on this signed, moderately dense mixture
(L0 stayed in the hundreds of 1024 units) or recovered the dictionary.
The pre-sweep pilot therefore tied at score 0 for all variants and the
first (L1, λ = 3e-4) was frozen. Reading: in this regime the DT
boundary is achieved by *optimisation* decoders (ℓ1/greedy run per
instance), not by the *learned dictionary* decoder trained by gradient
descent at this scale and budget. P3's statement claims the boundary
for decoders in general (its impossibility side) and names the SAE
only on the recovery side ("and empirically, a trained SAE dictionary
recovers z") — that recovery-side SAE clause is **falsified in this
regime**; the boundary claim itself is confirmed by the decoders that
do achieve it.

## Leg 2 — SAE recovery on Pythia-160m representations at swept load: PREDICTION (2) NOT CONFIRMED — transfer conjecture falsified

Design as executed (revised under infrastructure failures — an OOM kill
at batch 128 and forward throughput of a few tokens/s on the contended
shared host; revision preserves the packet's structure, metric and 8×
load range; full record in the driver docstring): planted features are
single-token words from the GPT-NeoX vocabulary; loads
n ∈ {384, 768, 1536, 3072} (n/d = 0.5, 1, 2, 4 at d = 768); K = 16
features active per sentence (ρ = K/d = 0.0208); carrier "List: w1 …
w16" (~19 tokens); balanced supports; splits 1200 train / 300
calibration / test sized for ≥ 8 occurrences per feature. Substrate
frozen by Pilot A (ridge readouts at n = 384): **layer 6, mean-pooled**
(mean ridge correlation 0.793; layer 0 mean 0.699; all last-token
substrates ≤ 0.304) — the planted signal is strongly decodable from the
representations by a supervised readout at the lowest load. SAE frozen
by Pilot B at n = 1536: **TopK SAE, m = n, k̂ = 16** (calibration
self-recovery 0.576 vs 0.275 for the L1 variant). Recovery = per-feature
correlation of the matched unit (matched on the training split — the
uniform rematch protocol of run_p3_rematch.py; the original
calibration-matching produced NaN at n = 3072, where 300 calibration
sentences give each feature only 1–2 occurrences, and is preserved in
the JSON under `*_calmatched` — it tells the same story:
0.130 / 0.036 / 0.013 real). Control arm: identical SAE pipeline on
purely additive mixtures of the same features through Pythia's own
embedding matrix (no transformer forward pass).

**Measured recovery (mean per-feature correlation, test split):**

| load n | n/d | real reps | control mixtures |
|---|---|---|---|
| 384 | 0.5 | 0.176 | 0.222 |
| 768 | 1.0 | 0.092 | 0.128 |
| 1536 | 2.0 | 0.059 | 0.080 |
| 3072 | 4.0 | 0.028 | 0.034 |

Medians track the means down (real: 0.125 / 0.066 / −0.006 / −0.002);
the fraction of features recovered at ≥ 0.8 never exceeds 0.026 in any
cell. **There is no transition of the registered form**: recovery never
reaches ≥ 0.8 at any load, so the predicted fall from ≥ 0.8 to ≤ 0.3
across a ≤ 2× load change does not occur, and no transition location
exists to compare against the Leg-1 boundary. What occurs instead is a
low, monotone decline across the full 8× range, in both arms alike.
Prediction (2) is **not confirmed**, and under the packet's grading the
Leg-2 result falsifies the *transfer conjecture* — the claim that the
synthetic boundary predicts trained-SAE feature-recovery failure on a
real model — because the trained SAE fails at *every* load, including
loads deep inside the region where the information is present and
other decoders recover it.

**The failure is localised to dictionary learning, by two controls.**
(i) A supervised ridge readout on the same representations at the
lowest load recovers the planted features at mean correlation 0.793
(Pilot A) — the information is in the representations. (ii) A post-hoc
oracle diagnostic (results/p3_oracle_diag.json; same status as E5's
aux diagnostic): an SAE whose encoder is the matched filter against
the *true* embedding dictionary, run through the identical TopK
encode + matched-recovery pipeline on the control mixtures at
n = 384, recovers at mean correlation **0.975** (median 0.983; 100% of
features ≥ 0.8), where the gradient-trained SAE scores 0.222. The
pipeline measures recovery correctly when the dictionary is right;
gradient training from random initialisation does not find that
dictionary, at any load, in either arm — the same failure Leg 1's SAE
arm showed against the known ground truth W. (One inventory artefact
recorded: 1 of the 3072 "words" is a Unicode byte-BPE token, 'âľĵ',
that the encoder never emits as a single token; the control arm uses
the mean of its constituent token embeddings for that feature. It
cannot move any reported mean materially.)

## Verdict on P3

**P3: PARTIALLY CONFIRMED.** Prediction (1) — the empirical
50%-recovery contour tracks the Donoho–Tanner curve with MAD ≤ 0.05 —
is **confirmed**: best-of MAD 0.019, exact-LP arm within 0.026 of
ρ_DT at every bracketed δ, sharp contours at all nine δ values. The
proposition's own kill line (Leg-1 MAD > 0.10, or smooth degradation
with no sharp contour) is **not triggered**. Prediction (2) — the
transfer of the boundary to trained-SAE recovery on a real model — is
**not confirmed**; per the packet's pre-registration this falsifies
only the transfer conjecture, and the boundary stands as a
synthetic/optimisation-decoder result: it locates where *decoders that
solve the sparse-recovery problem* fail, and trained SAEs at this
scale are not such decoders — they fail inside the boundary
everywhere, for a different reason (dictionary learning, not
information). The recovery-side SAE clause inside P3's statement
("a trained SAE dictionary recovers z") is falsified in this regime
in both legs.

**Kill-criteria accounting.** K-B tally **unchanged at 1 of 3**: P3's
stated kill line is its Leg-1 criterion and was not triggered; the
Leg-2 transfer falsification carries no programme-level kill line of
its own under the packet (§2.4: "P3's transfer claim (not the
proposition itself)"). L3 therefore remains re-scoped by P6 alone,
exactly as the E1–E6 accounting left it. K-A and K-C unaffected.

