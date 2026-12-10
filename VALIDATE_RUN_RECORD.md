# Validate run record — The Decodability Boundary of Neuralese

- **Date:** 2026-12-10 (America/New_York)
- **Command:** `python3 validate.py` (run from this deposit tree root;
  Python 3.12.3, standard library only)
- **Checks:** 121 total — **119 PASS, 2 FAIL**
- **Exit status:** **1 (RED)** — not green. Per the deposit protocol the
  failing checks were NOT adjusted to fit, and the manuscript was NOT
  edited. The two failures are a single manuscript-wording discrepancy,
  documented precisely below. Everything else — E1, E2, E3, E4, E6 and the
  E5 registered test point and reference-decoder curve — verifies exactly
  against the deposited JSONs.

## The discrepancy (manuscript number wrong, JSONs are the record)

- **Stated** (manuscript §5.5, and repeated in the RESULTS_E1E6.md P5
  verdict): "Every polynomial-budget decoder is within ±5 points of chance
  in all eighteen cells" of the E5 (LPN) grid.
- **Measured** in `results/e5_lpn.json` (advantage = accuracy − 0.5):
  - Cell `n16_eta0.05`: MLP accuracy 0.414 → advantage **−0.086**
    (−8.6 points, outside the stated ±0.05 band). Logreg −0.032 is inside.
  - Cell `n32_eta0.25`: MLP accuracy 0.448 → advantage **−0.052**
    (−5.2 points, marginally outside the stated ±0.05 band). Logreg −0.044
    is inside.
  - The other 16 of 18 cells satisfy the stated band for every
    polynomial-budget decoder present in the cell, and the registered test
    point (n=48, η=0.125: −0.013 / −0.042 / −0.014) passes exactly.
- **Direction of the error:** both violations are *below* chance, so the
  paper's substantive P5 claim (no polynomial decoder recovers the bit) is
  not weakened — an MLP scoring below chance is still not decoding. What is
  wrong is only the ±5-point band as a description of all 18 cells. The
  correction is the author's: either widen the band in §5.5 (e.g. "within
  ±9 points") or qualify the sentence for the two MLP cells. Until then,
  this run stays RED by design.

## FIS scan record

- **Command:** `python3 ~/workspace/github-fis-watch/fis_scan.py .`
  over the exact deposit tree contents, 2026-12-10.
- **Result:** **0 real hits.** The scan run before this record was filed
  returned 3 candidate hits; a final re-scan over the complete tree
  (this record included) returned 8 candidates, the 5 additional ones
  being this record's own self-referential mentions of the scan
  (its heading, command line, and the itemised list below). Every
  candidate was judged in context:
  1. `PACKET.md` line 743, pattern FIS-word — the text is "FIS scan +
     validate.py before any …": a reference to the scan procedure itself
     in the design packet. Benign.
  2. `PUSH_CHECKLIST.md` line 30, pattern FIS-word — "FIS scan (see the
     standing gate …)": the scan procedure again. Benign.
  3. `PUSH_CHECKLIST.md` line 31, pattern fis-path-segment — the scanner's
     own path `~/workspace/github-fis-watch/fis_scan.py`. Benign (tool
     path, not an employer or internal-repo reference).
  This record's own mentions of the scan are likewise self-referential
  procedure references, judged benign on the same basis.
- No other candidate hits anywhere in the tree (code, JSONs, corpus,
  README, licence, manifests all clean).

## Deposit notes

- P3: `results/p3_superposition.json` is provisional (pilot-1 calibration
  entry only; the leg was still running at deposit time). `validate.py`
  checks no P3 number — only that the file is well-formed — matching the
  manuscript, which makes no empirical claim for P3.
- Excluded from the deposit: the ~1.7 GB activation/Hugging Face cache
  (regenerable intermediate) and the run logs. Included in full: the
  synthetic corpus (`data/synthetic.jsonl`, 4,200 records, ~1.3 MB) and
  its generator (`harness/corpus.py`).


---

## Re-run after the fold-in — 2026-12-10 (later the same day)

- **Command:** `python3 validate.py` (this deposit tree; Python 3.12.3,
  standard library only)
- **Checks:** 143 total — **143 PASS, 0 FAIL**
- **Exit status:** **0 (GREEN)**

What changed since the RED run above, and why:

1. **The manuscript was corrected; the data never was.** §5.5 now states
   the measured band exactly: "No polynomial-budget decoder exceeds chance
   by more than 5 points in any of the eighteen cells (maximum +4.8
   points, the MLP at n = 32, η = 0.05); the largest absolute deviation is
   8.6 points *below* chance (the MLP at n = 16, η = 0.05), and only two
   of the thirty-six decoder values fall outside ±5 points, both of them
   below chance." The same correction was applied to the RESULTS_E1E6.md
   P5 verdict and, in summary form, to the §6.1 boundary table. The
   bibliography fold-in (43 verified references; §8 rewritten; §1
   positioning against the five named closest works) landed in the same
   pass.
2. **The validate.py band check was re-derived from the corrected
   sentence's actual claims** (derivation recorded in a comment block at
   the E5 checks in `validate.py`): a one-sided positive bound per cell
   (no decoder exceeds chance by more than +0.05), plus three global
   checks — max positive advantage = +0.048; min advantage = −0.086;
   exactly 2 of 36 values outside ±0.05, both negative. The old two-sided
   per-cell check was not weakened to fit the text; it was replaced
   because the claim it encoded no longer exists in the manuscript.
3. **The P3 stub became real checks.** The leg landed; the provisional
   well-formedness stub was replaced by 20 numerical checks of the §5.7
   headline numbers against the final `results/p3_superposition.json` and
   `results/p3_oracle_diag.json` (contour MADs 0.019/0.032/0.061; LP arm
   within 0.026 at every bracketed δ, 0.242 vs 0.243 at δ = 0.2 and
   0.500 vs 0.499 at δ = 0.7; SAE exact recovery 0 in all 126 cells;
   dictionary-alignment fraction 0.000 at every δ; Leg-2 recovery by load
   in both arms; oracle 0.975/0.983 vs trained 0.166; ridge ceiling
   0.793).
4. **Deposit refreshed to the final artefacts:** final
   `p3_superposition.json`, new `p3_oracle_diag.json`, final
   `run_p3_superposition.py`, new `run_p3_rematch.py`, corrected
   `RESULTS_E1E6.md`, new `RESULTS_P3.md`, corrected
   `paper/manuscript.md`, current `paper/gen_tables.py`.

Check-count arithmetic: 121 (deposit-time) − 18 (old per-cell band checks)
+ 18 (re-derived per-cell bound) + 3 (global band checks) − 1 (P3
well-formedness stub) + 20 (P3 numerical checks) = 143.
