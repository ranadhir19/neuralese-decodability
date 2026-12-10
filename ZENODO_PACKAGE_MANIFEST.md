# Zenodo deposit package — manifest

Status: **PACKAGE PREPARED, UPLOAD NOT DONE.** Uploading to Zenodo needs the
owner's Zenodo account/token in hand (a human step for Ranadhir Ghosh). This
is flagged, not blocking: the GitHub deposit (see `PUSH_CHECKLIST.md`) can
proceed independently, and this manifest makes the Zenodo upload a one-step
operation once the token/hand is available.

## What would be uploaded

A single zip of this deposit tree, with the tree root as the zip root:

```
neuralese-decodability-deposit.zip
├── README.md
├── LICENSE
├── validate.py
├── VALIDATE_RUN_RECORD.md
├── ZENODO_PACKAGE_MANIFEST.md
├── PUSH_CHECKLIST.md
├── PACKET.md
├── RESULTS_E1E6.md
├── RESULTS_P3.md
├── run_e1.py
├── run_e2.py
├── run_e3_rotate.py
├── run_e4.py
├── run_e5.py
├── run_e5_ref_fix.py
├── run_e6.py
├── run_p3_superposition.py
├── run_p3_rematch.py
├── harness/
│   ├── __init__.py
│   ├── align.py
│   ├── corpus.py
│   ├── extract.py
│   ├── probes.py
│   └── rotate.py
├── data/
│   └── synthetic.jsonl
├── paper/
│   ├── gen_tables.py
│   └── manuscript.md
└── results/
    ├── e1_gpt2.json
    ├── e1_pythia-160m.json
    ├── e2_alignment.json
    ├── e3_rotate.json
    ├── e4_information_destruction.json
    ├── e5_aux_diagnostic.json
    ├── e5_lpn.json
    ├── e6_adversary_diagnostic.json
    ├── e6_private_codes.json
    ├── p3_oracle_diag.json
    └── p3_superposition.json        (FINAL — P3 leg landed 2026-12-10)
```

Excluded, by design (see README): the ~1.7 GB activation/Hugging Face cache
(regenerable run-time intermediate) and the run logs.

## Metadata for the Zenodo record

- **Upload type:** Software (dataset components included as supporting files)
- **Title:** The Decodability Boundary of Neuralese — code, corpus and results
- **Author:** Ranadhir Ghosh (sole author)
- **Description:** Code, synthetic corpus, and result JSONs for the paper
  "The Decodability Boundary of Neuralese". Six pre-registered boundary
  conditions (P1–P6) on when latent representations ("neuralese") can and
  cannot be decoded, tested on Pythia-160m and GPT-2 at CPU scale.
  `validate.py` recomputes the paper's headline numbers from the deposited
  result JSONs; the filed run record is in `VALIDATE_RUN_RECORD.md`.
- **Keywords:** neuralese; latent representations; interpretability; probing;
  decodability; cross-model alignment; learning parity with noise;
  superposition; mechanistic interpretability
- **Licence:** MIT (code). Select "MIT License" in the Zenodo licence field.
- **Related identifier:** the GitHub repository for this deposit (to be added
  once the repo in `PUSH_CHECKLIST.md` exists).

## Before uploading — status of the two former open items

1. **P3: RESOLVED 2026-12-10.** The leg landed; `results/p3_superposition.json`
   is the final file, `results/p3_oracle_diag.json` is deposited alongside,
   and `validate.py` (now 143 checks) verifies the §5.7 headline numbers.
2. **E5 wording discrepancy: RESOLVED 2026-12-10.** The manuscript's §5.5
   sentence was corrected to state the measured band exactly (no polynomial
   decoder exceeds chance by more than 5 points in any cell, max +4.8; the
   largest absolute deviation is 8.6 points below chance; only two of 36
   values fall outside ±5 points, both negative), and `validate.py`'s band
   check was re-derived from the corrected sentence — see
   `VALIDATE_RUN_RECORD.md`. The JSONs were never changed.
