# Area 27 — The Decodability Boundary of Neuralese

## Stage-0 Research Design Packet

- **Commissioned:** directly by Ranadhir, 2026-12-09 ("do some research via
  experiments to understand the fundamental problem of decoding for
  neuralese, how much is possible presently, on what condition we won't be
  able to do that — run real experiments for a technical paper"; follow-up
  the same day: "need some mathematical construct also as a support").
- **Status:** STAGE-0 PACKET AUTHORED 2026-12-09 on Ranadhir's direct
  commission; experiments starting (harness is a sibling task).
- **Area folder:** `~/workspace/research-orchestration/areas/neuralese-decodability/`
  (this packet also lives there as `PACKET.md`).
- **Spend:** $0 throughout. Small open models on CPU only (Pythia-70m /
  160m / 410m, GPT-2; HuggingFace downloads permitted). No paid APIs.
- **Intake verdicts (full records in §5):** reviewer model **67.00/100 —
  Advance**; research filter **WATCH** (taxonomy classification unavailable
  in this environment — joblib/sklearn not importable; adjacency and
  register checks ran live); G2 counterexample register — **no entry binds**
  (R-08 and R-13 noted as method cautions, §5.1).

---

## 0. The question, stated precisely

A trained model maps inputs to internal vectors — "neuralese." Practitioners
routinely *decode* such vectors: probes recover parts of speech, facts,
sentiment; sparse autoencoders recover named features; stitching layers
translate between models. Yet other results say the coordinates themselves
have no intrinsic meaning, that independently trained models' geometries can
fail to align, and that two models can in principle communicate in codes no
third party can read.

This programme asks the boundary question, in both directions:

> **For which (concept, representation, decoder-class, side-information)
> combinations is decoding possible, and for which is it provably or
> measurably impossible — and where exactly does the boundary run?**

The deliverable is not another probe or another SAE. It is (i) a single
formal framework in which the known positive and negative results become
special cases of six boundary conditions, and (ii) a measured *phase
diagram* — on small open models, under pre-registered predictions — showing
where each boundary actually sits. The framework is the spine; the
experiments exist to test the framework, not to decorate it.

### 0.1 Claims ladder (what the eventual paper asserts, by strength)

- **L1 (formal):** decodability is a property of a quadruple
  (concept distribution, representation map, decoder class, side
  information) — never of a representation alone; six propositions
  (P1–P6, §2) give sufficient and/or necessary boundary conditions.
- **L2 (measured):** on Pythia-family and GPT-2 representations, the
  empirically measured boundaries (anchor-count curves, superposition
  phase transition, bits-vs-decodability curves, adversarial-probe
  equilibrium) fall where the framework predicts, within pre-registered
  tolerances (§3).
- **L3 (interpretive):** "neuralese is undecodable" is never a property of
  the code alone; every observed undecodability in the matrix is
  attributable to exactly one of five named mechanisms — symmetry (P1),
  missing anchors / non-isomorphism (P2), superposition overload (P3),
  information destruction (P4), computational hardness (P5), adversarial
  privacy (P6). L3 is asserted only to the extent L1+L2 survive their
  falsifiers.

Each rung can fail independently; a falsified rung is reported as a
certified boundary result, never re-run to escape the verdict, and no
threshold in this packet is edited after a result is seen.

---

## 1. Setup and notation

- **Encoder / model.** A model (or model prefix) $f_\theta : \mathcal{X}
  \to \mathbb{R}^d$ maps an input $x$ (a token in context, a sentence, an
  internal message) to a representation $h = f_\theta(x)$. Layer index
  $\ell$ is part of the definition of $f$ where relevant:
  $h^{(\ell)}$ is the residual-stream (or block-output) vector at layer
  $\ell$.
- **Concept variable.** $c \in \mathcal{C}$ is a human-understandable
  property of $x$ (or of the situation $x$ describes): a part of speech, a
  semantic class, a factual attribute, a feature in a ground-truth
  generative model, or the content of a transmitted message. $c$ has a
  distribution $p(c \mid x)$; in synthetic settings $c$ is known exactly,
  in natural settings $c$ is given by deterministic annotation (never by
  an LLM judge — register caution R-08, §5.1).
- **Decoder class.** $\mathcal{D}$ is a stated family of maps
  $g : \mathbb{R}^d \to \mathcal{C}$: e.g. $\mathcal{D}_{\text{lin}}$
  (affine maps), $\mathcal{D}_{\text{MLP},w}$ (MLPs of width/depth budget
  $w$), $\mathcal{D}_{\text{SAE},m}$ (sparse-autoencoder feature
  dictionaries of size $m$), $\mathcal{D}_{\text{poly},t}$ (all decoders
  computable in time $t$). Every decodability claim in this programme names
  its $\mathcal{D}$.
- **Side information / anchors.** An anchor set
  $A = \{(h_i, c_i)\}_{i=1}^{|A|}$ of paired examples available to fit the
  decoder, and, for cross-model work, paired representations
  $A_{AB} = \{(h^A_i, h^B_i)\}$ of the *same* inputs under two models.
  $|A|$ is a variable of the theory, not a nuisance: P2 is about how
  decodability scales with it.
- **Map class.** For cross-model decoding, $\mathcal{M}$ is the class of
  translation maps $m : \mathbb{R}^{d_A} \to \mathbb{R}^{d_B}$ (default:
  affine maps; orthogonal/Procrustes maps as the restricted case).
- **Risk.** For a decoder $g$, $R(g) = \Pr[g(h) \neq c]$ (classification)
  or $\mathbb{E}\,\|g(h) - c\|^2$ (regression/feature recovery). $R_0$ is
  the chance risk (best constant predictor).

---

## 2. The formal framework — definitions and propositions P1–P6

### 2.1 Definitions

**D1 — $(\varepsilon, \mathcal{D})$-decodability.** Concept $c$ is
$(\varepsilon, \mathcal{D})$-decodable from $h$ (given side information
$S$) if there exists $g \in \mathcal{D}$, fittable from $S$, with
$R(g) \le R_0 - \varepsilon$. Decodability is always relative to
$(\mathcal{D}, S)$; an unqualified claim "c is in h" is ill-formed in this
framework. The *decodability margin* is $\Delta = R_0 - \inf_{g \in
\mathcal{D}} R(g)$.

**D2 — Coordinate identifiability.** Coordinate $j$ is *identifiable* for
concept $c$ if every encoder $f'$ that (a) achieves the same training loss
as $f$ and (b) induces the same input–output behaviour assigns the same
functional role to coordinate $j$ with respect to $c$. If two loss- and
behaviour-equivalent encoders differ in which coordinates carry $c$,
coordinate-level semantics for $c$ is *non-identifiable*.

**D3 — Basis-relative semantics.** A semantic statement about $h$ is
*basis-relative* if it is a statement about the pair $(h, B)$ where $B$ is
a basis (or dictionary) of $\mathbb{R}^d$ supplied from outside the
representation itself (a probe's weight vector, an SAE dictionary, an
anchor-fitted map). The framework's working claim: all decodable semantics
of trained representations is basis-relative; the basis is part of the
decoder's side information.

**D4 — Cross-model decodability.** Concept $c$ is
$(\varepsilon, \mathcal{M}, \mathcal{D}, |A|)$-cross-decodable from model
$A$ to model $B$ if there is $m \in \mathcal{M}$ fitted on $|A|$ paired
anchors and $g \in \mathcal{D}$ fitted on $B$-side data with
$R(g \circ m) \le R_0 - \varepsilon$ on held-out inputs.

**D5 — Representational isomorphism (working form).** Two representation
spaces are *$\delta$-isomorphic on a concept set* $\mathcal{C}$ if there
exists an affine $m$ with, for all $c \in \mathcal{C}$, the $c$-conditional
geometry preserved up to distortion $\delta$: pairwise distances between
class-conditional means and within-class covariance spectra match within
relative error $\delta$ after applying $m$. $\delta$ is estimated
empirically (Procrustes residual + covariance-spectrum distance) in E2.

### 2.2 P1 — Symmetry non-identifiability

**Statement.** Let the training objective $L$ and the model's downstream
computation be invariant under a group $G$ acting on $h$: for every
$T \in G$ there is a reparametrisation of the downstream weights making
the composed function $x \mapsto \text{output}$ identical when $h$ is
replaced by $T h$. (Canonical case: $G = O(d)$, the orthogonal group,
absorbed by an unconstrained linear next layer; permutations and
coordinate sign flips are subgroups.) Then coordinate-level semantics of
$h$ is non-identifiable up to $G$: for any decoder $g$ reading a
coordinate-level semantic from $h$, and any $T \in G$, the encoder
$f' = T \circ f$ is loss- and behaviour-equivalent to $f$, while the
coordinate-level reading transforms to $g \circ T^{-1}$. Hence **no
procedure using only $(x, h)$ pairs and the training objective can recover
absolute coordinate semantics; every coordinate-level decoding is
basis-relative (D3), and the symmetry is broken only by side information
that is not itself $G$-invariant** (anchors, a fixed downstream, weight
tying, non-invariant regularisers).

**Proof sketch.** Behavioural equivalence is by construction of the
reparametrisation (for a linear downstream $W$, $W T^{-1} \cdot T h = W h$;
for an MLP downstream, absorb $T^{-1}$ into the first layer). Any estimator
of a coordinate-semantic functional $\phi(f)$ from $(x,h)$ data alone
satisfies $\phi(T \circ f) = \phi(f)$ whenever the data distribution is
unchanged — but the true coordinate semantics transforms non-trivially
under $T$ unless $\phi$ is $G$-invariant; so a non-invariant $\phi$ is not
estimable. This is the standard identifiability argument (cf.
non-identifiability of latent factors up to the invariance group of the
model class); the work is in verifying which $G$ each architecture +
objective actually has (LayerNorm restricts $O(d)$ to the subspace
orthogonal to the all-ones direction composed with scale; attention and
residual structure restrict further — the packet treats the *empirical*
invariance group as the object to measure, E3).

**Empirical signature (E3).** Apply a random orthogonal $Q$ to a layer's
representations. Predictions: (i) linear-probe accuracy for every concept
is unchanged (within noise), because $\mathcal{D}_{\text{lin}}$ is closed
under precomposition with $Q^{-1}$; (ii) any *fixed* basis-relative
reading fitted before the transform — an SAE dictionary's named features,
a probe's coordinate attribution — collapses to chance when applied to
$Qh$ without refitting, and recovers fully on refitting; (iii) mutual
information $I(h; c)$ is unchanged. P1 is the proposition that (i)–(iii)
hold *jointly*: information is preserved, coordinates are meaningless,
semantics lives in the fitted basis.

**Pre-registered prediction.** On Pythia-160m layer-6 representations,
for the E1 concept battery: probe accuracy after random-$Q$ transform
differs from before by ≤ 1.0 pp (paired, same probe class refit);
pre-fitted SAE feature–concept alignment (max-correlation matching)
applied to $Qh$ without refit drops to within 2 pp of the chance matching
rate; refit recovers ≥ 95% of the original alignment.

**Kill / falsifier.** P1's empirical leg is falsified if a pre-fitted,
non-refit coordinate-level reading retains concept alignment materially
above chance under random $Q$ (that would exhibit a $G$-invariant
coordinate semantics the proposition says cannot exist for the measured
$G$), or if refit linear-probe accuracy degrades by > 3 pp (that would
mean the transform destroyed information, contradicting the invariance
premise and re-scoping P1 to a smaller actual symmetry group — recorded as
a revision of the measured $G$, not a silent re-run).


### 2.3 P2 — The anchor condition for cross-model decodability

**Statement.** Let models $A$, $B$ have representation maps $f_A, f_B$ and
let $c$ be linearly decodable from each model's own representations with
margin $\Delta_A, \Delta_B > 0$. Cross-model decoding via an affine map
$m$ fitted on $|A|$ paired anchors has excess risk governed by two terms:

$$R(g \circ \hat m) - R^* \;\lesssim\; \underbrace{\kappa(\delta)}_{\text{non-isomorphism}} \;+\; \underbrace{O\!\left(\sqrt{\tfrac{d_A d_B}{|A|}}\right)}_{\text{anchor estimation}},$$

where $\delta$ is the D5 distortion between the two geometries on the
concept-relevant subspace and $\kappa$ is increasing in $\delta$ with
$\kappa(0) = 0$. Two consequences are the proposition's content:

- **(a) Anchor scaling.** When $\delta \approx 0$ (near-isomorphic
  geometries — e.g. same architecture, different seed), cross-decoding
  error decreases with $|A|$ and approaches the within-model ceiling;
  the anchors needed scale with the effective dimension of the
  concept-relevant subspace, not with $d$ itself.
- **(b) Zero-anchor failure.** With $|A| = 0$ (unsupervised alignment —
  distribution matching, adversarial alignment, orthogonal Procrustes on
  unmatched samples), the fitted map is identifiable only up to the
  symmetries of the *marginal* geometries; whenever the two geometries are
  non-isomorphic ($\delta$ above a threshold $\delta_0$ set by the
  concept's margin) **or** the marginal distributions share a symmetry the
  concept breaks, unsupervised alignment fails: cross-decoding stays at
  chance even though each model individually decodes $c$ perfectly. No
  amount of unlabelled data repairs this, because the missing information
  is *which* points correspond — a labelling, not a statistic.

**Proof strategy.** (a) is a perturbation + sample-complexity argument:
least-squares/Procrustes estimation of an affine map on the
concept-relevant subspace, with the residual decomposed into estimation
error (standard, $\sqrt{\text{params}/|A|}$) and approximation error from
$\delta$-distortion (bounded via the probe's Lipschitz constant on the
subspace). (b) is an identifiability counterexample construction: exhibit
two encoders whose marginal representation distributions are identical
under a nontrivial permutation of concept classes (e.g. a rotated copy in
which two class means are swapped by a symmetry of the marginal mixture);
any unsupervised criterion invariant to that symmetry cannot distinguish
the true correspondence from the swapped one, so worst-case (and, for
symmetric mixtures, average-case) cross-decoding of the swapped classes is
at chance. This mirrors known failures of unsupervised cross-lingual
embedding alignment under non-isomorphism; the packet's contribution is
stating the threshold in terms of the concept margin and testing it.

**Empirical signature (E2).** Stitching / affine-map cross-decoding
accuracy as a function of $|A| \in \{0, 8, 32, 128, 512, 2048, \text{full}\}$,
for model pairs ordered by expected $\delta$: (i) Pythia-160m seed-1 vs
seed-2 (same arch, different seed — small $\delta$); (ii) Pythia-70m vs
Pythia-410m (same family, different size — moderate $\delta$, map between
different $d$ via the affine class); (iii) Pythia-160m vs GPT-2 (different
family and tokenizer — large $\delta$). $\delta$ measured independently
(D5) so the curve can be plotted against it.

**Pre-registered predictions.** (1) Pair (i): cross-decoding reaches ≥ 90%
of the within-model ceiling by $|A| = 512$. (2) Pair (iii): the
$|A|$-curve's asymptote sits ≥ 10 pp below the within-model ceiling
(the $\kappa(\delta)$ floor made visible). (3) At $|A| = 0$, unsupervised
alignment (distribution-matching + orthogonal Procrustes on unmatched
samples) is within 3 pp of chance on pair (iii) and at least 15 pp below
the $|A| = 512$ supervised map on pair (i).

**Kill / falsifier.** P2(b) is falsified if zero-anchor unsupervised
alignment on the different-family pair (iii) recovers cross-decoding
within 5 pp of the supervised-anchor map at $|A| = 512$ (that would show
correspondence information present in the marginals beyond the stated
symmetry condition — the condition, not just the constant, would need
revision). P2(a) is falsified if pair (i) fails to reach 75% of ceiling by
$|A| = 2048$ despite measured small $\delta$ (the estimation-term form
would be wrong).

### 2.4 P3 — The superposition bound (a phase transition)

**Statement.** Suppose $n$ ground-truth features $z \in \mathbb{R}^n$ are
$k$-sparse ($\|z\|_0 \le k$) and are encoded near-linearly in
$h = W z + \eta \in \mathbb{R}^d$, $d \ll n$ (superposition). Then:

- **(Recovery side)** If $W$ satisfies a restricted-isometry-type
  condition at sparsity $2k$, sparse recovery (and empirically, a trained
  SAE dictionary) recovers $z$ up to noise with $d \gtrsim C \cdot k
  \log(n/k)$ dimensions sufficing.
- **(Impossibility side)** Below the Donoho–Tanner-type boundary — in the
  proportional regime, roughly when $k/d$ exceeds the phase-transition
  curve $\rho_{\text{DT}}(\delta = d/n)$ — **no decoder whatsoever**
  (any measurable function of $h$, any compute budget) recovers $z$
  exactly with non-vanishing probability: worst-case (and typical-case,
  for random $W$) feature-recovery error is bounded away from zero,
  because distinct $k$-sparse $z, z'$ collide ($Wz = Wz'$) or are
  information-theoretically confusable under $\eta$.

So feature-level decodability has a *sharp* boundary in the
$(d/n,\ k/d)$ plane, not a graceful degradation — and the boundary's
location is a property of the load $(n, k, d)$, not of decoder
ingenuity.

**Proof strategy.** The synthetic leg is a direct instantiation of
compressed-sensing theory: null-space property ⇔ exact sparse recovery;
the Donoho–Tanner phase transition gives the asymptotic boundary for
Gaussian $W$; the packet proves nothing new here — it *imports* the
theorem and derives the testable prediction for representation decoding.
The non-trivial step, stated honestly as a conjecture-to-test rather than
a theorem: trained representations under superposition pressure behave
like the random-$W$ model closely enough that the same boundary predicts
SAE feature-recovery failure on a real small model (E4, second leg).

**Empirical signature (E4).** Leg 1 (synthetic, ground truth exact):
sweep $(n, k, d)$ on a grid; measure exact-recovery rate of the best of
{OMP, LASSO, trained SAE} decoders; locate the empirical 50%-recovery
contour and compare with $\rho_{\text{DT}}$. Leg 2 (real model): train /
fit SAEs of varying dictionary size $m$ on Pythia-160m representations of
a controlled synthetic-language corpus with known ground-truth features
planted at controlled sparsity; measure per-feature recovery (correlation
of the matched SAE feature with ground truth) as load increases.

**Pre-registered predictions.** (1) Leg 1: the empirical 50%-recovery
contour in the $(d/n, k/d)$ plane tracks the Donoho–Tanner curve with
mean absolute deviation ≤ 0.05 in $k/d$ across the swept grid. (2) Leg 2:
ground-truth feature recovery shows a transition — recovery correlation
falls from ≥ 0.8 to ≤ 0.3 across a ≤ 2× change in effective load
(features-per-dimension at fixed sparsity) — rather than a linear decline;
the transition's location is within a factor 2 of the Leg-1 boundary at
matched load.

**Kill / falsifier.** The phase-transition claim is falsified if recovery
degrades smoothly and linearly across the full swept range with no
contour trackable to within the stated tolerance (Leg 1), or if Leg 2
shows no transition region at any load (recovery either always ≥ 0.8 or
always ≤ 0.3 across a 8× load range). A Leg-1 pass with a Leg-2 failure
falsifies only the transfer conjecture, and the paper then reports the
boundary as synthetic-only — that outcome is pre-registered as a
publishable negative, not a defect to be repaired by re-design.

### 2.5 P4 — Information destruction (the data-processing cap)

**Statement.** For any post-processing $g$ applied to $h$ — $b$-bit
quantization, additive noise, a bottleneck layer, pooling — forming the
Markov chain $c \to h \to g(h)$, decodable information obeys the
data-processing inequality

$$I(g(h);\, c) \;\le\; I(h;\, c),$$

and every decoder's margin is capped by the left-hand side. Quantitative
caps to be instantiated and tested:

- **Quantization.** A $b$-bit-per-coordinate quantiser emits at most
  $d \cdot b$ bits total, and for a concept carried in fine-grained
  magnitude structure the cap binds much earlier: decodability of a
  concept whose probe direction has signal-to-quantisation-noise ratio
  $\text{SQNR}$ falls as if the representation had passed a Gaussian
  channel of that SNR.
- **Gaussian noise.** For $h' = h + \sigma \xi$, $\xi \sim
  \mathcal{N}(0, I)$, the channel $h \to h'$ has capacity
  $\tfrac{d}{2}\log_2(1 + P/\sigma^2)$ bits (signal power $P$), and a
  concept requiring $r$ bits about $h$ (rate–distortion: recovering $c$
  to distortion $D$ needs $I \ge R_c(D)$) becomes undecodable once the
  channel capacity on the concept-relevant subspace falls below
  $R_c(D)$.

The proposition's content beyond the textbook inequality is the
*predictive* claim: measured decodability-vs-$b$ and decodability-vs-$\sigma$
curves on real representations are fit by the channel model with the
concept-relevant subspace dimension as the single free parameter.

**Proof sketch.** DPI is standard; the caps are channel-capacity and
rate–distortion computations. The empirical content is the fit, not the
inequality.

**Empirical signature (E5).** Post-hoc transforms of frozen Pythia-160m
representations: uniform quantization at $b \in \{16, 8, 6, 4, 3, 2, 1\}$
bits/coordinate and Gaussian noise at $\sigma$ spanning 0.01×–2× the
representation RMS; re-fit probes at each setting; plot decodability
margin $\Delta(b)$, $\Delta(\sigma)$ per concept.

**Pre-registered predictions.** (1) $\Delta(b)$ is flat (within 1 pp of
the $b{=}16$ margin) down to a concept-dependent knee $b^* \in [2, 6]$,
then collapses to within 2 pp of chance by $b = 1$ for at least the
fine-grained concepts in the battery. (2) A single-parameter
(effective-subspace-dimension) Gaussian-channel fit explains ≥ 90% of
variance ($R^2 \ge 0.9$) of $\Delta(\sigma)$ across the battery.
(3) No post-hoc transform ever *increases* any concept's margin by more
than noise (±1 pp) — the DPI direction check.

**Kill / falsifier.** Prediction (2) failing ($R^2 < 0.75$ for the best
single-parameter fit) falsifies the channel-model claim (the inequality
survives — it is a theorem — but the paper's quantitative cap claim is
withdrawn to the qualitative form). Any transform increasing a margin by
> 2 pp reproducibly falsifies the experimental setup's soundness (leakage)
and halts the leg for audit before any claim is recorded.


### 2.6 P5 — Computational undecodability (information present, decoding infeasible)

**Statement.** There exist encoder distributions — realisable by small
trained or constructed networks — such that a concept bit $c$ is
*information-theoretically present* in $h$ (a computationally unbounded
decoder recovers $c$ with probability $\to 1$; equivalently
$I(h; c) \approx H(c)$), yet **no decoder in
$\mathcal{D}_{\text{poly},t}$ for polynomial $t$ recovers $c$ better than
chance** (advantage negligible in the security parameter), under a
standard hardness assumption. Construction (LPN-style): let
$s \in \{0,1\}^n$ be a secret; the representation exposes samples
$h = (a_i, \langle a_i, s \rangle \oplus e_i \oplus c \cdot b_i)_{i=1}^m$
with public random $a_i$, noise $e_i \sim \text{Ber}(\eta)$, and public
$b_i$ — recovering $c$ is exactly the learning-parity-with-noise problem
at noise rate $\eta$, believed to require super-polynomial time for
$\eta$ constant and $n$ in the cryptographic range; exhaustive / lattice
decoders succeed given unbounded compute, so the information is present.
Hence **decoding failure decomposes into two kinds with different
remedies: informational absence (P3/P4 — no decoder exists) and
computational inaccessibility (P5 — a decoder exists but cannot be run)**.
Any empirical claim "this representation does not contain $c$" drawn from
probe failure alone conflates the two.

**Proof strategy.** Reduction: a polynomial-time decoder recovering $c$
from $h$ with non-negligible advantage yields a polynomial-time LPN
solver at the same parameters (the decoder's input distribution is
efficiently sampleable given an LPN oracle's samples, and $c$ is a
function of the LPN secret's parity structure). The packet states the
reduction carefully at the chosen parameters and is explicit that P5 is
*conditional* (on LPN hardness), unlike P1–P4.

**Empirical signature (E6a).** The experiment cannot test cryptographic
$n$ on CPU; it tests the *scaling signature* at toy parameters: synthetic
LPN-encoded concepts at $n \in \{16, 24, 32, 40, 48, 64\}$,
$\eta \in \{0.05, 0.125, 0.25\}$, embedded as the concept channel of a
small trained encoder (and as a pure synthetic control). Decoders:
linear probe, MLP probe (fixed budget), gradient-trained readout, and a
bounded exhaustive/Gaussian-elimination-with-noise-handling reference
decoder whose compute grows exponentially.

**Pre-registered predictions.** (1) All polynomial-budget decoders'
advantage over chance falls below 2 pp by $n = 48$ at $\eta = 0.125$,
while the exponential reference decoder (compute-capped, run only where
feasible) retains ≥ 90% recovery at $n \le 32$ — exhibiting presence
without accessibility at matched parameters. (2) Probe accuracy on the
*same* encoder's non-LPN concepts stays at the E1 ceiling throughout
(the encoder is not simply broken). (3) The crossover $n^*$ at which
poly-decoders hit chance increases with decoder budget sub-exponentially
(log-budget vs $n^*$ roughly linear on a log scale) — the practical
shadow of the hardness curve.

**Kill / falsifier.** P5's empirical leg is falsified if a fixed
polynomial-budget decoder (the stated MLP/probe suite, no per-$n$
re-tuning beyond the frozen protocol) maintains ≥ 10 pp advantage at
$n = 64$, $\eta = 0.125$ — that would mean the toy instantiation leaks
structure the construction says it must not (e.g. the encoder failed to
realise the LPN distribution), and the leg is re-scoped to the pure
synthetic control with the encoder claim withdrawn.

### 2.7 P6 — Private codes: adversarially trained neuralese (minimax)

**Statement.** Consider a sender $S$ and receiver $R$ communicating over
a continuous channel $h \in \mathbb{R}^d$ to perform a task with utility
$U$, trained jointly against an adversarial probe class
$\mathcal{D}_{\text{adv}}$ that observes $h$ and tries to recover the
message content $c$:

$$\max_{S, R}\; \mathbb{E}\,U(S, R) \;-\; \lambda \cdot \max_{g \in \mathcal{D}_{\text{adv}}} \big(R_0 - R(g)\big).$$

**Claim (equilibrium / capacity-gap form).** If (i) the channel capacity
greatly exceeds the task's information requirement ($d$ and channel SNR
large relative to $H(c)$ and the task's needed bits), and (ii) the
receiver's decoder class is strictly richer than the probe class
($\mathcal{D}_{\text{adv}} \subsetneq \mathcal{D}_R$ in the relevant
sense — e.g. probes are linear, the receiver is a trained network
co-adapted to the sender), then there exist equilibria at which task
utility is within $\varepsilon$ of the no-adversary optimum while every
$g \in \mathcal{D}_{\text{adv}}$ is at chance on $c$
($R(g) \ge R_0 - \varepsilon'$). Conversely, if the probe class equals
the receiver class and both train to convergence on the same data, the
privacy term cannot be driven to zero without utility loss — the code is
private *only relative to a decoder class*, exactly as D1 requires. The
mechanism is P1+P5 composed: the pair is free to drift its code anywhere
in the symmetry orbit and into computationally awkward corners of it,
because nothing in the task pins the code to a human-aligned basis.

**Proof strategy.** Existence is shown constructively in the toy setting:
the sender applies a keyed transformation (a fixed random orthogonal map
composed with a receiver-known permutation of a learned codebook) — the
receiver inverts it trivially, linear probes see a rotated code (P1:
refit probes still work on *concepts linearly present* — so the toy must
also include the P5-style or nonlinear-code element for probe-class
privacy against *refit* probes; the packet is explicit that P6 privacy
against refit nonlinear probes requires the code to be nonlinearly
entangled, and the experiment measures exactly which probe classes break
it). The converse direction is a minimax argument: if
$\mathcal{D}_{\text{adv}} = \mathcal{D}_R$, the adversary can simulate
the receiver, so any information the receiver uses is available to the
probe class.

**Empirical signature (E6b).** Toy latent-communication task trained
locally: a small sender network encodes a structured message (e.g. the
attributes of a synthetic scene, or a short token sequence's content)
into a continuous vector $h$; a receiver network must answer questions /
reconstruct targets from $h$ alone. Conditions: (a) no adversary;
(b) linear-probe adversary in the loop; (c) MLP-probe adversary in the
loop; (d) adversary = full receiver-class clone trained post-hoc on
frozen $h$ (the converse test). Probes are evaluated both frozen-basis
(no refit on the final code) and refit.

**Pre-registered predictions.** (1) Condition (b): task utility ≥ 95% of
condition (a) while refit *linear* probe accuracy on message content is
within 3 pp of chance. (2) Condition (c): utility cost of privacy rises —
either utility drops ≥ 10 pp at matched privacy, or refit MLP probes
recover content ≥ 10 pp above chance (at least one of the two must
move; the pair (utility, probe-accuracy) traces a frontier, not a free
lunch). (3) Condition (d): the clone adversary recovers content to
within 5 pp of the receiver's own accuracy — privacy collapses when the
probe class matches the receiver class. (4) In condition (a) (no
adversary), refit probes of both classes recover content well above
chance (≥ 20 pp) — private codes are an *adaptation*, not a default:
unpressured neuralese drifts toward decodability by generic probes only
to the extent the task rewards human-aligned structure. Prediction (4) is
the riskiest and is stated as a genuine two-sided test: if unpressured
codes are already probe-opaque, P6's framing (privacy as equilibrium
under pressure) is wrong and the result reframes the area.

**Kill / falsifier.** P6 is falsified in its stated form if condition (b)
cannot reach the joint target (utility ≥ 90% of (a) AND linear probes at
chance) across the frozen hyperparameter protocol — i.e. even the weakest
adversary cannot be satisfied — or if condition (d) fails (clone
adversary stays ≥ 15 pp below the receiver), which would break the
minimax converse and mean privacy is not decoder-class-relative in the
way claimed.

### 2.8 The boundary, in one table

| # | Mechanism | Decoding fails when… | Side information that repairs it | Kind of impossibility |
|---|---|---|---|---|
| P1 | Symmetry of the objective | the reading is coordinate-level and no basis is supplied | a fitted basis (probe / SAE / anchors) | Identifiability |
| P2 | Missing correspondence | anchors ≈ 0 and geometries non-isomorphic (δ > δ₀) | paired anchors, scaling as subspace dim | Identifiability / statistical |
| P3 | Superposition overload | load crosses $k \log(n/k) \gtrsim d$ (Donoho–Tanner) | more dimensions, sparser code — no decoder helps | Information-theoretic |
| P4 | Channel destruction | quantisation / noise / bottleneck cuts $I(h;c)$ below $R_c(D)$ | none post-hoc (DPI) | Information-theoretic |
| P5 | Hard encoding | concept embedded LPN-style | exponential compute (or the key) | Computational (conditional) |
| P6 | Adversarial co-adaptation | sender–receiver trained against your probe class | a probe in the receiver's class (+ its training data) | Game-theoretic / class-relative |

---

## 3. Experiment matrix E1–E6

All experiments: small open models on CPU — Pythia-70m / 160m / 410m
(EleutherAI, incl. alternate seeds where published checkpoints allow) and
GPT-2 (small) as the different-family / different-tokenizer arm.
Representations extracted with HuggingFace `transformers`; probes are
scikit-learn logistic regression / ridge and small MLPs; SAEs trained
locally at small scale. Concept battery (shared across E1/E3/E5 so the
numbers are comparable): part of speech, sentence-level sentiment,
semantic class of the target noun (animal / artefact / person / abstract),
a factual-attribute task (e.g. capital-country association from a frozen
prompt set), and next-token identity controls. Annotation is
deterministic (lexicons / dataset labels shipped with public corpora);
no LLM judge anywhere (R-08). Every run logs seeds, checkpoint revisions,
and the exact representation-extraction config; every headline number is
reported with a paired bootstrap CI. Frozen protocol rule: probe
hyperparameters, layer sets, and anchor budgets are those stated here;
deviations are recorded as protocol amendments *before* the affected run,
never after seeing its result.

| ID | Tests | Design (frozen essentials) | Primary readout |
|---|---|---|---|
| **E1** | Baseline for all; P1/P4 reference ceiling | Within-model probing ceiling: linear vs MLP probes, layer sweep (every layer, residual stream), all three Pythia sizes + GPT-2, full concept battery | Per-(model, layer, concept) decodability margin Δ; the "how much is decodable now" table |
| **E2** | P2 | Cross-model stitching: affine map fitted on \|A\| ∈ {0, 8, 32, 128, 512, 2048, full} anchors; pairs: Pythia-160m seed1↔seed2, Pythia-70m↔410m, Pythia-160m↔GPT-2; D5 δ measured per pair; zero-anchor arm = unmatched distribution-matching + orthogonal Procrustes | Cross-decoding accuracy vs \|A\| curves per pair, plotted against measured δ |
| **E3** | P1 | Random orthogonal Q applied to Pythia-160m layer-6 (and one MLP-block variant) representations; probes + pre-fitted SAE readings tested frozen vs refit | Δ before/after (refit), alignment collapse (frozen), MI invariance |
| **E4** | P3 | Leg 1: synthetic superposition grid over (n, k, d), decoders {OMP, LASSO, trained SAE}; Leg 2: SAEs on Pythia-160m reps of a controlled synthetic corpus with planted ground-truth features at swept load | Empirical 50%-recovery contour vs Donoho–Tanner curve; Leg-2 recovery-vs-load transition |
| **E5** | P4 | Post-hoc quantisation b ∈ {16,8,6,4,3,2,1} and Gaussian noise σ ∈ 0.01×–2× RMS on frozen E1 representations; probes refit per setting | Δ(b), Δ(σ) curves; Gaussian-channel single-parameter fit R²; DPI direction check |
| **E6** | P5 + P6 | (a) LPN-encoded concept channel at n ∈ {16…64}, η ∈ {0.05, 0.125, 0.25}, poly-budget decoder suite vs capped exponential reference; (b) sender–receiver latent-communication toy, adversary conditions (a)–(d) per §2.7 | Advantage-vs-n curves; (utility, probe-accuracy) frontier per adversary condition |

Sequencing: E1 first (it is the ceiling every other leg references), then
E3 + E5 (cheap transforms of E1's frozen representations), E2, E4, E6.
The harness (extraction, probe suite, logging) is built by a sibling
task; this packet freezes what it must implement.

**Programme-level kill criteria.** (K-A) If E1 shows the concept battery
is not decodable above chance *within*-model for most (model, concept)
cells, the battery — not the framework — is presumed broken; the
programme halts for a battery audit before any boundary claim is drawn.
(K-B) If three or more of the six propositions' empirical legs falsify at
their stated criteria, the unification claim (L3) is abandoned and the
paper re-scopes to whichever propositions survive, reported as such.
(K-C) If E2's δ measure fails to order the three model pairs consistently
with their curve behaviour, P2's quantitative form is withdrawn to its
qualitative form (anchors help; zero-anchor can fail) and the phase
diagram drops the δ axis.


---

## 4. Paper outline

**Working title:** *The Decodability Boundary of Neuralese: When Latent
Representations Can — and Cannot — Be Translated*

**Structure (planned, ~10–12 pp main text):**

1. Introduction — the puzzle (human-trained codes that resist reading);
   the boundary question; contributions stated as the claims ladder (§0.1).
2. A formal framework for decodability — §1–§2.1 of this packet:
   decodability as a property of (concept, representation, decoder class,
   side information); basis-relative semantics.
3. Six boundary conditions — P1–P6, each: statement, proof sketch,
   empirical signature.
4. The measured phase diagram — E1–E6 results organised by boundary, not
   by experiment: the anchor curves, the superposition contour, the
   bits/noise curves, the privacy frontier.
5. What this means for oversight of latent communication — the applied
   reading: which monitoring strategies each boundary rules out.
6. Limitations — small models, CPU scale, P5 conditional, Leg-2 transfer
   conjecture status, concept battery scope.
7. Related work (positioning below).

**Venue class:** interpretability / ML-theory-adjacent venues, **zero-fee
only** (publisher page verified at selection time, per standing rule):
the natural class is TMLR-style or journal-of-ML / interpretability
special-issue routes with no mandatory charges; conference routes only if
a zero-fee path is verified. Venue selection happens through the standing
journal-mapping pipeline after the paper clears the gates — this packet
names the class, not a venue, and nothing submits on this packet.

**Relationship to the literature — what is added.** The programme builds
on, and does not re-claim: linear probing as evidence of encoded
information; SAEs as a route to monosemantic features; model stitching
and Procrustes alignment showing cross-model maps exist; relative
representations showing anchor-based communication between latent spaces;
the superposition / toy-models line motivating feature overload;
compressed-sensing theory (imported, credited, not re-proved);
unsupervised-alignment failure results from cross-lingual embeddings;
and the latent-communication / continuous-thought line (models reasoning
or communicating in continuous vectors rather than tokens), which
supplies the motivation for P6. **What is added:** (1) a single set of
definitions under which all of these become comparable claims about one
quantity (the decodability margin of a quadruple); (2) the negative
results organised as *boundary conditions with mechanisms* — including
two (computational undecodability P5, adversarial privacy P6) that the
probing/SAE literature rarely states as decodability limits; (3) a
measured phase diagram testing whether the formal boundaries predict
where decoding actually fails on real small models. The paper is
positioned by this addition only; no source's structure, taxonomy, or
framing is copied.

---

## 5. Intake checks (executed 2026-12-09)

### 5.1 G2 counterexample register

Register read in full (R-01 … R-13). **No entry covers or binds this
design's direction**: no registered entry concerns representation
decoding, probing, SAEs, cross-model alignment, superposition, or latent
communication, and the automated filter check (§5.3) independently
reports no registered dead direction matched. Two entries are recorded
as **method cautions** (they constrain *how* the experiments are run,
not whether):

- **R-08** (LLM-judged census layer killed: precision/recall/κ all below
  frozen kill lines) — binds method: no LLM judge anywhere in this
  programme. Ground truth is deterministic annotation, dataset labels, or
  planted synthetic features. Already reflected in §3.
- **R-13** (Paper 16 mediation localisation closed at its frozen E1 gate:
  heads 0/3, neurons 1/3) — a caution, not a bar: localisation-style
  claims in this programme's neighbourhood have failed a frozen gate
  before. Material difference: R-13's estimand was *causal localisation*
  (which components mediate a behaviour); Area 27's estimand is
  *decodability* (what a stated decoder class can recover), with every
  claim carrying its own pre-registered falsifier (§2, §3 K-A…K-C).

Re-entry statement (register rule): this intake does not re-enter any
registered direction; the two cautions above are named here so later leg
designs inherit them.

### 5.2 Reviewer model (RUBRIC.md v1.0 CALIBRATED)

Scored 2026-12-09 with `score_solution.py` on an evidence-noted input
(rating rationale in the scorecard). **Total 67.00/100 — Advance.**

| Dimension | Rating | Weight | Contribution |
|---|---|---|---|
| Problem importance / demand | 3/4 | 20 | 15.00 |
| Novelty vs recent literature | 3/4 | 18 | 13.50 |
| Methodological rigour | 3/4 | 18 | 13.50 |
| Evidence strength | 1/4 | 16 | 4.00 |
| Generality / transfer | 3/4 | 10 | 7.50 |
| Clarity of claim | 3/4 | 8 | 6.00 |
| Reproducibility / feasibility | 3/4 | 10 | 7.50 |

Evidence strength 1/4 is the honest Stage-0 rating (no experiment has
run) and is the binding constraint on the total; the score is to be
re-taken after E1–E6 land. Artefacts:
`areas/neuralese-decodability/intake/reviewer_input.json`,
`areas/neuralese-decodability/intake/reviewer_scorecard.md`. The
reviewer model complements and never replaces the paper gates
(Dimensions Gate, Hard Editor Gate, excellent bar, A14) when a
manuscript exists.

### 5.3 Research filter

Run 2026-12-09 with `filter_topic.py` on the programme description.
**Recommendation: WATCH** — with the reason stated by the tool itself:
taxonomy classification **NOT AVAILABLE** (model artefacts exist but
joblib/sklearn is not importable in this environment) and corpus heat
therefore not evidenced, so a pursue call cannot be evidenced by the
filter yet. The parts that ran live: adjacency — weak single-term
adjacencies to Area 4 (shared term "quantization") and Area 13 (shared
term "boundary"), neither of which shares this area's estimand; G2
register check — no registered dead direction matched. The WATCH is an
instrument-availability verdict, not a topic verdict; it is recorded
as-is and does not override Ranadhir's direct commission. Re-run the
filter when the joblib environment is repaired. Artefact:
`areas/neuralese-decodability/intake/filter_output.md`.

### 5.4 Attention-and-need note

Commissioned directly by Ranadhir with a named deliverable (a technical
paper) — demand leg satisfied by the commission itself. Attention leg:
interpretability and latent-communication are active literatures with a
live audience; the boundary/phase-diagram framing is the differentiator.
Solution leg: the framework + matrix in §2–§3 is a genuine test of the
question (each proposition can fail), not a demonstration.

---

## 6. State and next steps

- **State:** STAGE-0 PACKET AUTHORED 2026-12-09 on Ranadhir's direct
  commission; experiments starting.
- **Next:** (1) harness build (sibling task) implementing the frozen §3
  protocol; (2) E1 run; (3) reviewer-model re-score after E1–E6;
  (4) paper drafting only after the matrix lands — drafting follows the
  claims ladder, and any rung that falsified is written as a boundary
  result.
- **Standing gates inherited:** frozen thresholds in this packet are not
  edited after results are seen; a 429/terminal rate-limit on any source
  ends that source's use for the run; FIS scan + validate.py before any
  GitHub push (none in this task); no submission without the standing
  journal pipeline and Ranadhir's verification.
