# Push checklist — remaining steps for the parent agent

This deposit tree was assembled and validated locally. **No GitHub repo was
created and nothing was pushed** — repo creation is a browser step owned by
the parent agent. The steps below make the push a one-step operation.

## Proposed repo

- **Name:** `neuralese-decodability`, under owner `ranadhir19`.
- **Collision check (done 2026-12-10, web search):** searches for
  `github.com/ranadhir19 neuralese-decodability` and for the exact string
  `"neuralese-decodability"` returned no repository of that name under
  `ranadhir19` and no GitHub repository of that exact name under any owner.
  (An unrelated `0thernes/neuralese` repo and a Hugging Face
  `psidharth567/neuralese_temp` exist; neither collides.) Web search is not
  a live availability proof — the creating agent should confirm the name is
  free at the creation screen and stop if GitHub reports it taken.

## Steps

1. **Create the repo (browser step, parent agent):** create a public repo
   named `neuralese-decodability` under `ranadhir19`, with no template
   README (this tree already contains `README.md` and `LICENSE`).
2. **Re-run the gates on the exact content immediately before pushing:**
   - `python3 validate.py` in this tree — the run is **GREEN**
     (143/143, exit 0; re-run 2026-12-10 after the manuscript §5.5 wording
     correction and the validate.py band-check re-derivation recorded in
     `VALIDATE_RUN_RECORD.md`).
   - FIS scan (see the standing gate in the workspace `AGENTS.md`): run
     `~/workspace/github-fis-watch/fis_scan.py` over the exact deposit tree
     contents; 0 real hits required (the deposit-time scan and its judged
     candidates are recorded in `VALIDATE_RUN_RECORD.md`).
3. **Push via the GitHub connector snapshot procedure:** push every file in
   this tree exactly as it stands (code/text via the connector; there are no
   binary files in this tree — the largest file is
   `data/synthetic.jsonl`, ~1.3 MB of text). Preserve paths: `validate.py`,
   `README.md` and `LICENSE` at the repo root; `harness/`, `results/`,
   `data/`, `paper/` as subdirectories.
4. **Read-back hash verification:** after the push, read back every pushed
   file from the repo and hash-compare against the local deposit tree
   (e.g. SHA-256 per file); report any mismatch before declaring the push
   done. A push is claimed only from the read-back, not from the push call.
5. **Manuscript identifier update:** the P3 revision has landed and the
   deposit has been refreshed and re-validated (2026-12-10). After the push,
   update the manuscript's Appendix A / artefact-identifier line with the
   repo URL (and the Zenodo DOI, once minted) in a separate pass.
6. **Zenodo (separate, owner-hand step):** upload per
   `ZENODO_PACKAGE_MANIFEST.md` using the owner's Zenodo token; then add the
   DOI to the repo README and to the manuscript identifier line (same
   post-P3 pass as step 5).
