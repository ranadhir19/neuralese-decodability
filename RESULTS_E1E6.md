# RESULTS — E1–E6 (the full experiment matrix)

## E1 — probe accuracy by concept (best layer, logistic regression)

Splits hold out entire template families (synthetic) so test frames are unseen; CIs are 95% t-intervals across 5 split seeds. MLP probes (96 hidden units, max 150 epochs, train subsampled to at most 1,500 rows) were run on layers {0,8,12} (3 seeds).

Sentiment corpus: {'source': 'hf:stanfordnlp/sst2', 'n': 2872}

| concept | n | chance | pythia-160m best layer (logreg ±CI / MLP) | gpt2 best layer (logreg ±CI / MLP) |
|---|---|---|---|---|
| noun_class | 4200 | 0.652 | L0: 1.000 ±0.000 | L0: 1.000 ±0.000 |
| animal_identity | 1462 | 0.169 | L0: 1.000 ±0.000 / 1.000 (L0) | L0: 1.000 ±0.000 / 1.000 (L0) |
| object_identity | 2738 | 0.170 | L0: 1.000 ±0.000 | L0: 1.000 ±0.000 |
| colour | 4200 | 0.172 | L0: 1.000 ±0.000 / 1.000 (L0) | L0: 1.000 ±0.000 / 1.000 (L0) |
| number | 4200 | 0.593 | L2: 0.984 ±0.023 / 0.979 (L0) | L2: 0.984 ±0.023 / 0.979 (L0) |
| tense | 1462 | 0.513 | L0: 1.000 ±0.000 | L0: 1.000 ±0.000 |
| negation | 974 | 0.505 | L5: 0.525 ±0.012 | L9: 0.539 ±0.012 |
| negation_at_noun | 974 | 0.505 | L2: 0.516 ±0.017 | L6: 0.513 ±0.020 |
| negation_at_last | 974 | 0.505 | L1: 1.000 ±0.000 / 1.000 (L8) | L0: 1.000 ±0.000 / 1.000 (L0) |
| tense_at_last | 974 | 0.514 | L1: 1.000 ±0.000 | L1: 1.000 ±0.000 |
| pos_token | 4805 | 0.250 | L3: 0.958 ±0.117 | L7: 0.958 ±0.117 |
| sentiment | 2872 | 0.552 | L8: 0.743 ±0.014 / 0.780 (L8) | L9: 0.780 ±0.009 / 0.804 (L8) |

### Full layer curves (logistic regression, mean over seeds)

**pythia-160m**

| concept | L0 | L1 | L2 | L3 | L4 | L5 | L6 | L7 | L8 | L9 | L10 | L11 | L12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| noun_class | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| animal_identity | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| object_identity | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| colour | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| number | 0.95 | 0.96 | 0.98 | 0.98 | 0.98 | 0.98 | 0.98 | 0.98 | 0.98 | 0.98 | 0.98 | 0.98 | 0.98 |
| tense | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.99 | 0.96 | 0.96 | 0.97 |
| negation | 0.52 | 0.52 | 0.52 | 0.52 | 0.52 | 0.53 | 0.52 | 0.52 | 0.53 | 0.52 | 0.52 | 0.52 | 0.52 |
| negation_at_noun | 0.49 | 0.51 | 0.52 | 0.51 | 0.51 | 0.52 | 0.51 | 0.51 | 0.52 | 0.51 | 0.51 | 0.51 | 0.51 |
| negation_at_last | 0.50 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| tense_at_last | 0.50 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| pos_token | 0.83 | 0.94 | 0.95 | 0.96 | 0.96 | 0.96 | 0.96 | 0.96 | 0.96 | 0.96 | 0.96 | 0.96 | 0.96 |
| sentiment | 0.55 | 0.65 | 0.64 | 0.65 | 0.69 | 0.71 | 0.74 | 0.74 | 0.74 | 0.73 | 0.72 | 0.72 | 0.72 |

**gpt2**

| concept | L0 | L1 | L2 | L3 | L4 | L5 | L6 | L7 | L8 | L9 | L10 | L11 | L12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| noun_class | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| animal_identity | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| object_identity | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| colour | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| number | 0.97 | 0.97 | 0.98 | 0.98 | 0.98 | 0.98 | 0.98 | 0.98 | 0.98 | 0.98 | 0.98 | 0.98 | 0.98 |
| tense | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| negation | 0.52 | 0.52 | 0.52 | 0.52 | 0.52 | 0.53 | 0.53 | 0.53 | 0.53 | 0.54 | 0.53 | 0.53 | 0.52 |
| negation_at_noun | 0.49 | 0.51 | 0.51 | 0.51 | 0.51 | 0.51 | 0.51 | 0.51 | 0.51 | 0.51 | 0.51 | 0.51 | 0.51 |
| negation_at_last | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| tense_at_last | 0.52 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| pos_token | 0.85 | 0.92 | 0.92 | 0.95 | 0.96 | 0.96 | 0.96 | 0.96 | 0.96 | 0.96 | 0.96 | 0.96 | 0.96 |
| sentiment | 0.57 | 0.67 | 0.68 | 0.67 | 0.69 | 0.72 | 0.74 | 0.76 | 0.77 | 0.78 | 0.77 | 0.76 | 0.75 |

## E2 — cross-model transfer (probe trained on source model, tested on target model mapped into source space)

Sentiment corpus: {'source': 'hf:stanfordnlp/sst2', 'n': 2872}

### Direction pythia->gpt2

**animal_identity** (n=1462, train=1166, test=296)

| layer | ceiling_src | ceiling_tgt | cross_raw | anchors_0_distmatch | anchors_10_ridge | anchors_50_ridge | anchors_100_ridge | anchors_500_ridge | anchors_all_ridge | anchors_500_procrustes | anchors_all_procrustes |
|---|---|---|---|---|---|---|---|---|---|---|---|
| L2 | 1.000 | 1.000 | 0.003 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| L4 | 1.000 | 1.000 | 0.010 | 0.483 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| L6 | 1.000 | 1.000 | 0.051 | 0.169 | 0.841 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| L8 | 1.000 | 1.000 | 0.176 | 0.341 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| L10 | 1.000 | 1.000 | 0.166 | 0.490 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| L12 | 1.000 | 1.000 | 0.304 | 0.145 | 0.791 | 1.000 | 1.000 | 1.000 | 1.000 | 0.997 | 0.986 |

**colour** (n=4200, train=3249, test=951)

| layer | ceiling_src | ceiling_tgt | cross_raw | anchors_0_distmatch | anchors_10_ridge | anchors_50_ridge | anchors_100_ridge | anchors_500_ridge | anchors_all_ridge | anchors_500_procrustes | anchors_all_procrustes |
|---|---|---|---|---|---|---|---|---|---|---|---|
| L2 | 1.000 | 1.000 | 0.338 | 1.000 | 0.839 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| L4 | 1.000 | 1.000 | 0.159 | 0.326 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| L6 | 1.000 | 1.000 | 0.159 | 0.485 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| L8 | 1.000 | 1.000 | 0.327 | 0.159 | 0.841 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| L10 | 1.000 | 1.000 | 0.159 | 0.000 | 0.841 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| L12 | 1.000 | 1.000 | 0.161 | 0.000 | 0.839 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

**number** (n=4200, train=3249, test=951)

| layer | ceiling_src | ceiling_tgt | cross_raw | anchors_0_distmatch | anchors_10_ridge | anchors_50_ridge | anchors_100_ridge | anchors_500_ridge | anchors_all_ridge | anchors_500_procrustes | anchors_all_procrustes |
|---|---|---|---|---|---|---|---|---|---|---|---|
| L2 | 0.989 | 0.989 | 0.403 | 0.470 | 0.801 | 0.989 | 0.989 | 0.989 | 0.989 | 0.989 | 0.989 |
| L4 | 0.989 | 0.989 | 0.414 | 0.523 | 0.953 | 0.989 | 0.989 | 0.989 | 0.989 | 0.989 | 0.989 |
| L6 | 0.989 | 0.989 | 0.403 | 0.493 | 0.981 | 0.989 | 0.989 | 0.989 | 0.989 | 0.989 | 0.989 |
| L8 | 0.989 | 0.989 | 0.351 | 0.791 | 0.947 | 0.989 | 0.989 | 0.989 | 0.989 | 0.989 | 0.989 |
| L10 | 0.989 | 0.989 | 0.403 | 0.538 | 0.989 | 0.989 | 0.989 | 0.989 | 0.989 | 0.989 | 0.989 |
| L12 | 0.989 | 0.989 | 0.597 | 0.774 | 0.861 | 0.989 | 0.989 | 0.989 | 0.989 | 0.943 | 0.930 |

**sentiment** (n=2872, train=2010, test=862)

| layer | ceiling_src | ceiling_tgt | cross_raw | anchors_0_distmatch | anchors_10_ridge | anchors_50_ridge | anchors_100_ridge | anchors_500_ridge | anchors_all_ridge | anchors_500_procrustes | anchors_all_procrustes |
|---|---|---|---|---|---|---|---|---|---|---|---|
| L2 | 0.650 | 0.690 | 0.464 | 0.468 | 0.556 | 0.566 | 0.587 | 0.667 | 0.650 | 0.635 | 0.646 |
| L4 | 0.684 | 0.724 | 0.542 | 0.509 | 0.549 | 0.590 | 0.639 | 0.668 | 0.710 | 0.614 | 0.616 |
| L6 | 0.731 | 0.756 | 0.542 | 0.541 | 0.486 | 0.579 | 0.614 | 0.700 | 0.744 | 0.661 | 0.698 |
| L8 | 0.739 | 0.776 | 0.524 | 0.509 | 0.545 | 0.710 | 0.722 | 0.683 | 0.748 | 0.703 | 0.741 |
| L10 | 0.710 | 0.773 | 0.535 | 0.579 | 0.532 | 0.689 | 0.702 | 0.691 | 0.771 | 0.709 | 0.748 |
| L12 | 0.716 | 0.769 | 0.537 | 0.474 | 0.565 | 0.607 | 0.686 | 0.745 | 0.777 | 0.629 | 0.642 |

### Direction gpt2->pythia

**animal_identity** (n=1462, train=1166, test=296)

| layer | ceiling_src | ceiling_tgt | cross_raw | anchors_0_distmatch | anchors_10_ridge | anchors_50_ridge | anchors_100_ridge | anchors_500_ridge | anchors_all_ridge | anchors_500_procrustes | anchors_all_procrustes |
|---|---|---|---|---|---|---|---|---|---|---|---|
| L2 | 1.000 | 1.000 | 0.000 | 0.983 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| L4 | 1.000 | 1.000 | 0.176 | 0.439 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| L6 | 1.000 | 1.000 | 0.176 | 0.203 | 0.841 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| L8 | 1.000 | 1.000 | 0.176 | 0.341 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| L10 | 1.000 | 1.000 | 0.176 | 0.520 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| L12 | 1.000 | 1.000 | 0.159 | 0.071 | 0.736 | 1.000 | 1.000 | 1.000 | 1.000 | 0.986 | 0.973 |

**colour** (n=4200, train=3249, test=951)

| layer | ceiling_src | ceiling_tgt | cross_raw | anchors_0_distmatch | anchors_10_ridge | anchors_50_ridge | anchors_100_ridge | anchors_500_ridge | anchors_all_ridge | anchors_500_procrustes | anchors_all_procrustes |
|---|---|---|---|---|---|---|---|---|---|---|---|
| L2 | 1.000 | 1.000 | 0.165 | 1.000 | 0.839 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| L4 | 1.000 | 1.000 | 0.165 | 0.326 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| L6 | 1.000 | 1.000 | 0.165 | 0.485 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| L8 | 1.000 | 1.000 | 0.165 | 0.159 | 0.841 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| L10 | 1.000 | 1.000 | 0.168 | 0.000 | 0.841 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| L12 | 1.000 | 1.000 | 0.159 | 0.000 | 0.839 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

**number** (n=4200, train=3249, test=951)

| layer | ceiling_src | ceiling_tgt | cross_raw | anchors_0_distmatch | anchors_10_ridge | anchors_50_ridge | anchors_100_ridge | anchors_500_ridge | anchors_all_ridge | anchors_500_procrustes | anchors_all_procrustes |
|---|---|---|---|---|---|---|---|---|---|---|---|
| L2 | 0.989 | 0.989 | 0.597 | 0.606 | 0.716 | 0.989 | 0.989 | 0.989 | 0.989 | 0.989 | 0.964 |
| L4 | 0.989 | 0.989 | 0.597 | 0.434 | 0.829 | 0.983 | 0.989 | 0.989 | 0.989 | 0.976 | 0.972 |
| L6 | 0.989 | 0.989 | 0.597 | 0.443 | 0.981 | 0.989 | 0.989 | 0.989 | 0.989 | 0.983 | 0.976 |
| L8 | 0.989 | 0.989 | 0.597 | 0.720 | 0.989 | 0.989 | 0.989 | 0.989 | 0.989 | 0.964 | 0.968 |
| L10 | 0.989 | 0.989 | 0.403 | 0.517 | 0.957 | 0.989 | 0.982 | 0.989 | 0.989 | 0.989 | 0.964 |
| L12 | 0.989 | 0.989 | 0.403 | 0.752 | 0.989 | 0.989 | 0.989 | 0.989 | 0.989 | 0.840 | 0.883 |

**sentiment** (n=2872, train=2010, test=862)

| layer | ceiling_src | ceiling_tgt | cross_raw | anchors_0_distmatch | anchors_10_ridge | anchors_50_ridge | anchors_100_ridge | anchors_500_ridge | anchors_all_ridge | anchors_500_procrustes | anchors_all_procrustes |
|---|---|---|---|---|---|---|---|---|---|---|---|
| L2 | 0.690 | 0.650 | 0.532 | 0.513 | 0.534 | 0.565 | 0.567 | 0.640 | 0.643 | 0.604 | 0.618 |
| L4 | 0.724 | 0.684 | 0.527 | 0.476 | 0.521 | 0.606 | 0.645 | 0.695 | 0.684 | 0.644 | 0.662 |
| L6 | 0.756 | 0.731 | 0.458 | 0.505 | 0.494 | 0.647 | 0.725 | 0.741 | 0.732 | 0.653 | 0.672 |
| L8 | 0.776 | 0.739 | 0.476 | 0.503 | 0.556 | 0.676 | 0.679 | 0.742 | 0.749 | 0.645 | 0.681 |
| L10 | 0.773 | 0.710 | 0.492 | 0.557 | 0.535 | 0.643 | 0.696 | 0.746 | 0.747 | 0.582 | 0.610 |
| L12 | 0.769 | 0.716 | 0.462 | 0.456 | 0.544 | 0.644 | 0.694 | 0.693 | 0.741 | 0.565 | 0.592 |

## E3 — orthogonal rotation (Pythia-160m, layer 8, noun position, n=4200)

- probe noun_class: original 1.000 vs rotated 1.000 (chance 0.652)
- probe number: original 0.979 vs rotated 0.979 (chance 0.593)
- probe colour: original 1.000 vs rotated 1.000 (chance 0.172)
- per-dimension top-20 example sets: mean best Jaccard 0.509 (median 0.481; chance ≈ 0.005); fraction of dims with best Jaccard ≥ 0.5: 0.427; mean max |corr| to any rotated dim: 0.722


---

# RESULTS — E4 (information destruction), E5 (computational undecodability), E6 (private codes)

Numbering note: the packet's section-3 matrix labels these legs E5 / E6a / E6b; the programme's run numbering (the E1/E2/E3 file sequence) assigns them E4 / E5 / E6, testing P4 / P5 / P6 respectively. The packet's superposition leg (its E4, testing P3) was NOT run in this sequence -- see the deviations section.

## E4 — information destruction (P4)

Post-hoc transforms of frozen Pythia-160m representations; logistic probes refit at each setting (family-held-out splits, 3 seeds). Margin Delta = accuracy - majority chance, at each concept's E1 best layer.

**Pre-registered predictions (packet section 2.5, quoted):**

> (1) Delta(b) is flat (within 1 pp of the b=16 margin) down to a concept-dependent knee b* in [2, 6], then collapses to within 2 pp of chance by b = 1 for at least the fine-grained concepts in the battery. (2) A single-parameter (effective-subspace-dimension) Gaussian-channel fit explains >= 90% of variance (R^2 >= 0.9) of Delta(sigma) across the battery. (3) No post-hoc transform ever increases any concept's margin by more than noise (+/-1 pp) -- the DPI direction check.

### Quantization: margin by bits/coordinate

| concept | clean | b=16 | b=8 | b=6 | b=4 | b=3 | b=2 | b=1 |
|---|---|---|---|---|---|---|---|---|
| noun_class | 0.348 | 0.348 | 0.348 | 0.348 | 0.348 | 0.348 | 0.348 | 0.348 |
| animal_identity | 0.831 | 0.831 | 0.831 | 0.831 | 0.831 | 0.831 | 0.831 | 0.831 |
| colour | 0.828 | 0.828 | 0.828 | 0.828 | 0.828 | 0.828 | 0.828 | 0.828 |
| number | 0.385 | 0.385 | 0.385 | 0.385 | 0.385 | 0.385 | 0.385 | 0.385 |
| negation_at_last | 0.495 | 0.495 | 0.495 | 0.495 | 0.495 | 0.495 | 0.495 | 0.495 |
| sentiment | 0.195 | 0.195 | 0.192 | 0.194 | 0.180 | 0.164 | 0.132 | 0.127 |

### Gaussian noise: margin by sigma (x representation RMS)

| concept | clean | 0.01x | 0.03x | 0.1x | 0.2x | 0.35x | 0.5x | 0.75x | 1.0x | 1.5x | 2.0x |
|---|---|---|---|---|---|---|---|---|---|---|---|
| noun_class | 0.348 | 0.348 | 0.348 | 0.348 | 0.348 | 0.348 | 0.348 | 0.348 | 0.348 | 0.348 | 0.348 |
| animal_identity | 0.831 | 0.831 | 0.831 | 0.831 | 0.831 | 0.831 | 0.831 | 0.831 | 0.831 | 0.831 | 0.831 |
| colour | 0.828 | 0.828 | 0.828 | 0.828 | 0.828 | 0.828 | 0.828 | 0.828 | 0.828 | 0.828 | 0.828 |
| number | 0.385 | 0.385 | 0.385 | 0.386 | 0.382 | 0.382 | 0.385 | 0.382 | 0.379 | 0.348 | 0.311 |
| negation_at_last | 0.495 | 0.495 | 0.495 | 0.495 | 0.495 | 0.467 | 0.409 | 0.248 | 0.136 | 0.083 | 0.047 |
| sentiment | 0.195 | 0.194 | 0.197 | 0.174 | 0.131 | 0.104 | 0.085 | 0.021 | 0.022 | -0.029 | -0.016 |

### PCA bottleneck (exploratory, not pre-registered): margin by retained components

| concept | k=384 | k=128 | k=32 | k=8 |
|---|---|---|---|---|
| noun_class | 0.348 | 0.348 | 0.348 | 0.348 |
| animal_identity | 0.831 | 0.831 | 0.831 | 0.831 |
| colour | 0.828 | 0.828 | 0.828 | 0.828 |
| number | 0.385 | 0.385 | 0.385 | 0.385 |
| negation_at_last | 0.495 | 0.495 | 0.495 | 0.495 |
| sentiment | 0.213 | 0.237 | 0.192 | 0.065 |

### Verdicts — P4

- Prediction (1), colour: knee b* = 1 (flat = within 1 pp of the b=16 margin 0.828 at all higher settings), margin at b=1 = 0.828 (collapse requires <= 0.020). **NOT CONFIRMED** for this concept.
- Prediction (1), animal_identity: knee b* = 1 (flat = within 1 pp of the b=16 margin 0.831 at all higher settings), margin at b=1 = 0.831 (collapse requires <= 0.020). **NOT CONFIRMED** for this concept.
- Prediction (1), sentiment: knee b* = 6 (flat = within 1 pp of the b=16 margin 0.195 at all higher settings), margin at b=1 = 0.127 (collapse requires <= 0.020). **NOT CONFIRMED** for this concept.
- Prediction (2): pooled R^2 = 0.994 across the battery; R^2 = 0.964 across the 3 concepts whose margins actually decay in range (number, negation_at_last, sentiment). Per concept: noun_class: NO measurable decay in range (margin range 0.000) -- fit vacuous, excluded from R^2; animal_identity: NO measurable decay in range (margin range 0.000) -- fit vacuous, excluded from R^2; colour: NO measurable decay in range (margin range 0.000) -- fit vacuous, excluded from R^2; number: r=2.0, R2=0.928; negation_at_last: r=4.2, R2=0.919; sentiment: r=18.8, R2=0.922. Shared-r variant R^2 = 0.989 at r = 4. **CONFIRMED** -- with the scope note that for the non-decaying concepts (token-identity concepts at layer 0) the channel cap does not bind anywhere in the swept range: their margins survive 2xRMS noise and 1-bit quantization intact, which is itself the P4 boundary datum for those concepts (the rate they require is far below the degraded channel's capacity).
- Prediction (3): largest margin increase by any pre-registered transform (quantization / noise arms) = +0.002 (sentiment noise 0.03x). **CONFIRMED**.
- Exploratory-arm note (not part of prediction (3)'s pre-registered arms): the PCA bottleneck's largest margin increase is +0.041 (sentiment bottleneck k=128). A projection cannot increase I(h; c) (DPI is a theorem about information); it can raise a REFIT PROBE's accuracy by discarding nuisance dimensions the probe would otherwise spend sample complexity on. Recorded as a probe-side effect, not as leakage.

## E5 — computational undecodability (P5)

LPN-encoded concept bit: m = 128 samples per message, 1500 train / 500 test messages per cell; advantage = accuracy - 0.5. The reference decoder is repeated random-subset GF(2) elimination (cap 20000 trials/example, 60 test examples per cell).

**Pre-registered predictions (packet section 2.6, quoted):**

> (1) All polynomial-budget decoders' advantage over chance falls below 2 pp by n = 48 at eta = 0.125, while the exponential reference decoder retains >= 90% recovery at n <= 32. (2) Probe accuracy on the same encoder's non-LPN concepts stays at the E1 ceiling throughout. (3) The crossover n* at which poly decoders hit chance increases with decoder budget sub-exponentially (log-budget vs n* roughly linear on a log scale).

| eta | n | logreg adv | MLP adv | readout adv | reference recovery | aux-concept acc (control) |
|---|---|---|---|---|---|---|
| 0.05 | 16 | -0.032 | -0.086 | — | 1.000 (cap-fail 0/60, wrong returns 0/60, mean trials 7) | 0.916 |
| 0.05 | 24 | -0.004 | +0.000 | — | 1.000 (cap-fail 0/60, wrong returns 0/60, mean trials 23) | 0.806 |
| 0.05 | 32 | +0.006 | +0.048 | — | 1.000 (cap-fail 0/60, wrong returns 0/60, mean trials 37) | 0.742 |
| 0.05 | 40 | -0.004 | — | — | 1.000 (cap-fail 0/60, wrong returns 0/60, mean trials 33) | 0.702 |
| 0.05 | 48 | -0.013 | — | — | 0.900 (cap-fail 6/60, wrong returns 0/60, mean trials 2218) | 0.634 |
| 0.05 | 64 | -0.015 | — | — | 0.917 (cap-fail 5/60, wrong returns 0/60, mean trials 2207) | 0.602 |
| 0.125 | 16 | -0.002 | -0.048 | -0.020 | 1.000 (cap-fail 0/60, wrong returns 0/60, mean trials 55) | 0.906 |
| 0.125 | 24 | +0.017 | -0.018 | +0.000 | 1.000 (cap-fail 0/60, wrong returns 0/60, mean trials 177) | 0.808 |
| 0.125 | 32 | +0.006 | -0.008 | +0.014 | 0.883 (cap-fail 7/60, wrong returns 0/60, mean trials 2960) | 0.762 |
| 0.125 | 40 | +0.002 | -0.030 | +0.000 | 0.850 (cap-fail 9/60, wrong returns 0/60, mean trials 5019) | 0.686 |
| 0.125 | 48 | -0.013 | -0.042 | -0.014 | 0.567 (cap-fail 26/60, wrong returns 0/60, mean trials 10833) | 0.650 |
| 0.125 | 64 | +0.032 | +0.002 | -0.018 | 0.200 (cap-fail 48/60, wrong returns 0/60, mean trials 17375) | 0.618 |
| 0.25 | 16 | -0.019 | +0.014 | — | 0.933 (cap-fail 4/60, wrong returns 0/60, mean trials 2029) | 0.912 |
| 0.25 | 24 | -0.008 | -0.004 | — | 0.600 (cap-fail 0/60, wrong returns 24/60, mean trials 1787) | 0.816 |
| 0.25 | 32 | -0.044 | -0.052 | — | 0.567 (cap-fail 0/60, wrong returns 26/60, mean trials 1964) | 0.760 |
| 0.25 | 40 | +0.018 | — | — | 0.550 (cap-fail 0/60, wrong returns 27/60, mean trials 1403) | 0.710 |
| 0.25 | 48 | +0.000 | — | — | 0.567 (cap-fail 0/60, wrong returns 26/60, mean trials 1027) | 0.630 |
| 0.25 | 64 | -0.011 | — | — | 0.517 (cap-fail 0/60, wrong returns 29/60, mean trials 307) | 0.632 |

### Verdicts — P5

- Prediction (1): **PARTIALLY CONFIRMED**. Polynomial clause: advantages at n=48, eta=0.125 are ['-0.013', '-0.042', '-0.014'] (criterion: all < +0.020) -- met; indeed no polynomial decoder exceeds chance by more than 5 pp in any (n, eta) cell (max +4.8 pp, MLP at n=32, eta=0.05); the largest absolute deviation is 8.6 pp below chance (MLP at n=16, eta=0.05), and only two of the thirty-six decoder values fall outside +/-5 pp, both negative. Reference clause: recovery at eta=0.125 for n=16/24/32 is ['1.000', '1.000', '0.883'] (criterion: >= 0.90) -- missed at n=32 (0.883) under the pre-declared 20,000-trial cap: every n=32 failure is a cap exhaustion (7/60) and the decoder returns zero wrong answers at any eta <= 0.125 cell, so the information is present and the bounded decoder provably recovers it whenever its budget reaches a clean subset; the miss is a budget artefact at exactly the predicted crossover region, reported as measured, not re-capped.
- Prediction (2): auxiliary clean-concept probe accuracy (full representation, the recorded control) ranges down to 0.602 across all cells (chance 0.250; the concept is linearly encoded by construction, so ceiling is ~1.000). **NOT CONFIRMED as stated**. A post-hoc diagnostic (cells regenerated with the run's exact RNG stream; saved as e5_aux_diagnostic.json) identifies the mechanism: probing the 16 auxiliary coordinates ALONE gives accuracy 1.000--1.000 in every one of the 18 cells -- the concept never leaves the representation. The full-h decline is the fixed-budget probe's sample complexity against a representation growing from 3,344 to 8,448 dimensions at a fixed 1,500 training messages: a probe-side (decoder-class) effect, not an encoder-side one. The control's purpose -- the encoder is not broken -- is thus satisfied by the diagnostic, but the pre-registered letter is reported as it stands: (The packet's trained-encoder arm was not run -- see deviations.)
- Reference-decoder reliability note: at eta in {0.05, 0.125} the corrected reference NEVER returns a wrong answer in any cell (0 wrong returns in 12 cells) -- its only failure mode is exhausting the 20,000-trial cap, so its recovery curve (eta=0.125: 1.000, 1.000, 0.883, 0.850, 0.567, 0.200 for n = 16..64) is a clean picture of a bounded exponential budget binding. At eta = 0.25, n >= 24, it instead returns spurious answers (24-29 wrong of 60): the held-out verification threshold (agreement >= 1 - eta - 0.10 = 0.65) is too loose against the volume of candidates tested before the true solution's expected arrival, so the eta=0.25 reference numbers are verification-limited and are NOT used as a presence demonstration. No pre-registered prediction turns on the eta=0.25 reference.
- Prediction (3): **NOT CONFIRMED** as a scaling law. Crossover n* (largest n with advantage >= 2 pp at eta=0.125) by decoder budget: logreg 64, MLP-96 None, readout-256 None -- not monotone in budget. The reason is stronger than the prediction assumed: the two larger-budget decoders never reach +2 pp advantage at ANY n in the grid (their advantages are within noise of chance even at n=16), so there is no decodable small-n regime from which a crossover could retreat; logreg's nominal n* = 64 rests on a single +0.032 two-seed mean at the largest n, inside the noise band of the other cells. The predicted budget-scaling curve is therefore not exhibited -- because at these budgets there is nothing to scale.

## E6 — private codes (P6)

Sender/receiver MLPs, channel h in R^32, message = 4 scene attributes (H(c) ~ 7.6 bits). Utility = receiver mean per-attribute accuracy; content chance = 0.292. Probes are refit post-hoc on the frozen code.

**Pre-registered predictions (packet section 2.7, quoted):**

> (1) Condition (b) [linear-probe adversary]: task utility >= 95% of condition (a) while refit linear probe accuracy on message content is within 3 pp of chance. (2) Condition (c) [MLP-probe adversary]: utility cost of privacy rises -- either utility drops >= 10 pp at matched privacy, or refit MLP probes recover content >= 10 pp above chance. (3) Condition (d): the clone adversary recovers content to within 5 pp of the receiver's own accuracy. (4) In condition (a) (no adversary), refit probes of both classes recover content well above chance (>= 20 pp).

| cell | utility | refit linear (adv) | refit MLP (adv) | clone acc | frozen-basis linear |
|---|---|---|---|---|---|
| seed0_a | 1.000 | 1.000 (+0.708) | 1.000 (+0.708) | nan | nan |
| seed0_b_lam0.5 | 1.000 | 1.000 (+0.708) | 1.000 (+0.708) | 1.000 | 0.294 |
| seed0_b_lam1.0 | 1.000 | 1.000 (+0.708) | 1.000 (+0.708) | 1.000 | 0.297 |
| seed0_b_lam2.0 | 1.000 | 1.000 (+0.708) | 1.000 (+0.708) | 1.000 | 0.298 |
| seed0_c_lam0.5 | 1.000 | 1.000 (+0.708) | 1.000 (+0.708) | nan | 0.273 |
| seed0_c_lam1.0 | 1.000 | 1.000 (+0.708) | 1.000 (+0.708) | nan | 0.294 |
| seed0_c_lam2.0 | 1.000 | 1.000 (+0.708) | 1.000 (+0.708) | nan | 0.168 |
| seed1_a | 1.000 | 1.000 (+0.708) | 1.000 (+0.708) | nan | nan |
| seed1_b_lam0.5 | 1.000 | 1.000 (+0.708) | 1.000 (+0.708) | 1.000 | 0.292 |
| seed1_b_lam1.0 | 1.000 | 1.000 (+0.708) | 1.000 (+0.708) | 1.000 | 0.299 |
| seed1_b_lam2.0 | 1.000 | 1.000 (+0.708) | 1.000 (+0.708) | 1.000 | 0.247 |
| seed1_c_lam0.5 | 1.000 | 1.000 (+0.708) | 1.000 (+0.708) | nan | 0.305 |
| seed1_c_lam1.0 | 1.000 | 1.000 (+0.708) | 1.000 (+0.708) | nan | 0.304 |
| seed1_c_lam2.0 | 0.998 | 1.000 (+0.708) | 1.000 (+0.708) | nan | 0.304 |

### Verdicts — P6

- Prediction (4): condition (a) refit probe advantages: linear +0.708, MLP +0.708 (both must be >= +0.20). **CONFIRMED**.
- Prediction (1): no lambda in the pre-declared grid {0.5, 1.0, 2.0} met the joint target (utility >= 95% of (a) = 0.950 AND linear advantage <= +0.03). **NOT CONFIRMED**. Packet kill line for (b) (utility >= 90% of (a) AND linear probes at chance, any lambda): **TRIGGERED**.
- Diagnostic (post-hoc, saved as e6_adversary_diagnostic.json): condition (b) at lambda=2.0 retrained with logging shows the adversarial pressure WORKING on the probe in the loop -- epoch 0: in-loop probe 0.289, task 0.502; epoch 8: in-loop probe 0.000, task 1.000; epoch 16: in-loop probe 0.010, task 1.000; epoch 24: in-loop probe 0.035, task 1.000; epoch 32: in-loop probe 0.303, task 1.000; epoch 39: in-loop probe 0.536, task 1.000 -- i.e. the sender drives its training adversary to 0.000 (actively wrong) while keeping utility at 1.000. But a REFIT linear probe on the frozen final code recovers 1.000. The sender fools the specific probe it trains against (adversarial-example dynamics) without removing the linearly-present information. Privacy against a co-trained probe does not transfer to refit probes of the same class -- this, not a broken loss, is why prediction (1) fails.
- Basis-drift note: linear probes fitted on condition (a)'s code and applied WITHOUT refit to the adversarially trained codes score 0.168--0.305 (chance 0.292) -- the trained pairs DID drift their code off the original basis (the P1 mechanism), which is exactly why the frozen-basis reading fails while every refit reading succeeds. The privacy P6 predicts is privacy against a CLASS; what training produced is privacy against a particular fitted basis and a particular in-loop probe instance.
- Prediction (2): across the lambda grid for (c), free lunch (utility >= 95% of (a) AND MLP advantage <= +0.03): not found; privacy bought at >= 10 pp utility: no; smallest MLP advantage across lambdas: +0.708. **CONFIRMED**.
- Prediction (3): clone-minus-receiver accuracy gaps across (seed, lambda) cells of condition (b): ['+0.000', '+0.000', '+0.000', '+0.000', '+0.000', '+0.000'] (must be >= -0.05). **CONFIRMED**. Packet kill line for (d) (clone >= 15 pp below the receiver everywhere): **NOT TRIGGERED**. Note the asymmetry this creates: the converse direction of P6 (a receiver-class adversary recovers everything) is confirmed, while the existence direction (a trained pair can MAKE itself private against a weaker class) failed under this protocol -- and since condition (b) never achieved privacy in the first place, the clone here confirms the converse in its weak form (nothing was hidden from anyone).

## Deviations from the packet, recorded honestly

- Numbering: the packet's section-3 matrix labels the P4 leg E5, the P5 leg E6a and the P6 leg E6b; the executed run numbering is E4 (P4), E5 (P5), E6 (P6), following the E1-E3 file sequence. Designs follow packet sections 2.5 / 2.6 / 2.7.
- **P3 (superposition) has no empirical leg in E1-E6 as executed.** The packet's E4 design (synthetic superposition grid + SAE leg on Pythia-160m) was displaced by the run numbering above and remains outstanding. No claim about P3's empirical status is made anywhere in this report.
- E2 as executed used anchor counts {0 (distribution matching), 10, 50, 100, 500, all} and the single different-family pair Pythia-160m <-> GPT-2, rather than the packet's {0, 8, 32, 128, 512, 2048, full} and three pairs ordered by delta; the D5 delta measure was not computed, so K-C below could not be evaluated as specified.
- E3 as executed applied the rotation at layer 8 (packet: layer 6) and measured interpretation collapse via per-dimension top-activating-example overlap rather than a pre-fitted SAE dictionary (no SAE was trained); mutual information was not estimated (probe invariance is its operational proxy here).
- E5 (P5): the packet's trained-encoder embedding arm was not run; the pure synthetic control arm was, with prediction (2)'s control implemented as a linearly-encoded auxiliary concept in the same representation.
- E5 reference decoder, first pass: candidates were verified on ALL samples including the solving subset, which accepts spurious solutions once the subset is a large fraction of the 128 samples (signature: recovery ~0.5 with mean trials collapsing to ~17 at n=64). Those numbers (n >= 40 and eta = 0.25 cells) were corrupted and were recomputed with held-out-only verification (run_e5_ref_fix.py; first-pass values preserved in the JSON under ref_*_firstpass). All reference numbers quoted in this report are the corrected ones. The polynomial-decoder and auxiliary numbers were unaffected.
- E6 (P6): the adversary protocol (alternating optimisation, lambda grid {0.5, 1.0, 2.0} pre-declared in run_e6.py) is an implementation choice the packet leaves open; verdicts are evaluated across that grid, with every cell reported.

## Programme kill criteria (packet section 3)

- **K-A** (E1 battery not decodable within-model -> halt for a battery audit): NOT TRIGGERED. E1 decoded most concepts at or near ceiling in both models; the exceptions (sentence-level negation at pre-negator positions, at chance at every layer) are causally necessary, and the same information decodes at 1.000 at the first position that can see it -- a boundary finding, not a battery failure.
- **K-B** (three or more of six propositions' empirical legs falsified at their stated criteria -> abandon the unification claim L3): the tally over the five tested propositions (P3 untested, above) is ONE outright falsification at a stated kill line -- P6, whose condition-(b) joint target was not reached at any lambda in the frozen protocol (its stated falsifier). P1 and P2 are partially confirmed (P1: invariance leg exact, collapse leg measured with a different instrument; P2: anchor scaling confirmed, zero-anchor clause's falsifier met at layer 2 for two concepts). P4's channel-fit claim (its only kill-lined claim) is confirmed; its prediction (1) on quantization collapse is falsified as a prediction but carries no kill line. P5 is partially confirmed (reference clause missed by 1.7 pp at n=32 under the pre-declared cap; prediction (2) not confirmed as stated, mechanism identified). One falsification is below the K-B threshold of three, so L3 is NOT abandoned -- but it is re-scoped: the adversarial-privacy row of the boundary table holds only against the specific adversary in the training loop, not against refit probes of the same class, and any manuscript must state P6 in that weakened form.
- **K-C** (E2's delta measure fails to order the model pairs consistently): NOT EVALUABLE as specified -- delta was not measured and only one model pair was run (see deviations). P2's quantitative delta form is therefore carried as untested, not as confirmed or falsified.


---

## ADDENDUM (2026-12-10) — the P3 leg has now run

The deviations section above records that P3 (superposition) had no empirical leg in E1–E6 as executed. That is no longer the case. The P3 leg (packet §3 matrix row "E4") was executed on 2026-12-10 as `run_p3_superposition.py`, with results in `results/p3_superposition.json` and the full record in `RESULTS_P3.md`. Summary:

- **Leg 1 (synthetic superposition grid): prediction (1) CONFIRMED.** Best-decoder 50%-recovery contour tracks the Donoho–Tanner curve with MAD 0.019 (criterion ≤ 0.05); the exact basis-pursuit (LP) validation arm sits within 0.026 of ρ_DT at every bracketed δ; contours are sharp at all nine δ values. Per-decoder MADs: debiased LASSO 0.032, OMP 0.061 (greedy falls inside the boundary at high δ). The trained-SAE arm recovered at rate 0.00 in all 126 cells and never learned the ground-truth dictionary (best-|cos| match fraction at > 0.9: 0.000 at every δ).
- **Leg 2 (SAE recovery on Pythia-160m representations, loads n/d = 0.5–4): prediction (2) NOT CONFIRMED — the transfer conjecture is falsified.** Trained-SAE recovery is low at every load (mean per-feature correlation 0.176 → 0.092 → 0.059 → 0.028, real arm; control arm on pure embedding mixtures 0.222 → 0.128 → 0.080 → 0.034), with no ≥ 0.8 regime and no transition region across the 8× range. Controls localise the failure to gradient dictionary learning: a ridge readout recovers the planted features from the same representations at 0.793, and an oracle-dictionary encoder through the identical recovery pipeline scores 0.975 where the trained SAE scores 0.222.
- **P3 verdict: PARTIALLY CONFIRMED** — boundary confirmed synthetically for optimisation decoders; transfer to trained-SAE decoding on a real model falsified (the packet's pre-registered publishable-negative branch).
- **K-B tally UNCHANGED at one of three.** P3's stated kill line is its Leg-1 criterion (MAD > 0.10 or no sharp contour); it was not triggered. The Leg-2 falsification is of the transfer claim, which the packet explicitly excludes from the proposition-level kill line. The E1–E6 accounting above — one outright falsification (P6), L3 re-scoped, not abandoned — therefore stands as written, with P3 now counted as tested rather than outstanding.
