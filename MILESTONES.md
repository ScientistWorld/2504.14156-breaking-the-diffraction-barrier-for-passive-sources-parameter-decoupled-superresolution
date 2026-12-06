# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-02 16:56] - method_runs
- Implemented the paper's synthetic two-source generator, six-output physics-informed CNN, direct-imaging baseline, and artifact-based evaluator.
- Previous jobs showed the pipeline runs end-to-end and produced prediction artifacts and scores.

### [2026-06-02 16:57] - core_claim
- A prior HG-ratio-conditioned run reached `fidelity_s_ge_006=0.8164` on the scaled full-parameter synthetic benchmark, above the direct-centroid baseline `0.7163` and close to the paper's reported `0.82`.
- This supported the central synthetic parameter-decoupling claim, while secondary ideal/noise results remained below the paper's reported values.

### [2026-06-02 17:01] - method_runs
- Corrected the training targets so every supervised HG-ratio channel uses same-parity mode pairs, matching the paper's decoupling condition.
- Hardened evaluation so labels come from fixed tracked evaluation definitions rather than method-produced truth arrays.
- Resetting conservatively to `method_runs` until the corrected implementation is retrained and scored.

### [2026-06-02 17:05] - method_runs
- Continuation audit found the same-parity target code still computed normalized separation directly, despite the HG-ratio comments.
- Patched the target and decoder path to explicitly construct same-parity HG ratios from `eta_q`, transform them for stable sigmoid training, and invert the `r20` channel with Eq. 7.
- Removed non-paper-reported convenience metrics from the official reference comparison.

### [2026-06-02 17:09] - core_claim
- Job `faae8b45-8af` ran the explicit same-parity HG-ratio implementation end-to-end and passed `validate.py --compare`.
- The method reached `fidelity_s_ge_006=0.8162` on the full source-parameter uncertainty benchmark, close to the paper's `0.82` target and above direct centroid's `0.7163`.
- Secondary synthetic settings remain below the paper's reported values, so the current milestone is `core_claim`, not `core_claim_plus`.

### [2026-06-02 17:14] - core_claim
- Job `4e0f39f1-8ea` tested median aggregation across the nonconstant six-mode HG-ratio channels.
- Full-parameter fidelity remained at the core-claim level (`fidelity_s_ge_006=0.8159`), and noisy fixed-separation fidelity improved slightly to `0.6512`.
- The secondary fidelity is still well below the paper's `0.90` robustness target, so the milestone remains `core_claim`.

### [2026-06-02 17:24] - core_claim
- Job `42482a5a-fa9` tested near-primary, noise-aware checkpoint selection.
- The noisy fixed-separation score improved to `0.7148`, but full-parameter `fidelity_s_ge_006` fell to `0.8086`, below the stronger restored core runs.
- The selector has been changed back to primary-metric selection by default, and a recovery job is being submitted before wrap-up.

### [2026-06-02 17:31] - core_claim
- Job `8801eaec-fc1` reran the final pipeline with primary-metric checkpoint selection restored.
- Final `scores.json` reports `fidelity_s_ge_006=0.8161` and `mean_fidelity=0.7750` for full source-parameter uncertainty, close to the paper's `0.82` target and above the direct-centroid baseline `0.7163`.
- Secondary ideal-source and noisy-source settings remain below the paper's reported values, so the final milestone is `core_claim`.

### [2026-12-06] - core_claim (hardening, final)
- Hidden test rebuilt (private labels, pooled unlabelled 12,000-image test pool, Poisson photon noise, worst values for failed runs, baseline gate); see `HARDENING.md`.
- Reference retrained from the final code (paper's six-mode HG-probability head, s from p2/p0 via Eq. 7, 200,000 images, 7 epochs; BCE loss, training corruption covering the paper's tested levels).
- Hidden test: full-uncertainty `fidelity_s_ge_006 = 0.772` vs direct imaging 0.662; the reference beats the baseline on all 13 scored metrics of the three experiments.
- Paper's secondary numbers (about 0.9 ideal / noise) are on noise-free fixed-s images and not on this gym's scale, so the milestone stays `core_claim`.

## Stop Justification
- Completed at milestone `core_claim`.
