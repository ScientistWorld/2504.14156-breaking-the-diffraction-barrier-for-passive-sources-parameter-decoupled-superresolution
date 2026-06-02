# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-02 16:42] - method_runs
- Existing pipeline had run end-to-end, but the target encoding was normalized separation rather than an explicit HG-mode probability ratio.
- Corrected the method to train on normalized HG ratios eta_q/eta_0 and invert the scaled r20 channel with Eq. 7; submitting a new job before reclaiming core_claim.

### [2026-06-02 16:43] - method_runs
- Audit found the corrected raw-ratio target may be numerically ill-conditioned because r20 scales as s^4 in the sub-diffraction range.
- Replaced it with a q-th-root normalized HG-ratio target and kept Eq. 7 inversion for predictions; submitting a container job to produce fresh scores.

### [2026-06-02 16:47] - core_claim
- Corrected HG-ratio CNN job `454432a5-fed` completed successfully.
- Main full-parameter uncertainty fidelity reached `0.8155` for `s >= 0.06 sigma`, close to the paper's `0.82` target and above the direct-imaging baseline `0.7163`.
- Added a checkpoint-selection improvement that also monitors the fixed noisy `s=0.1 sigma` validation setting before the next submission.

### [2026-06-02 16:50] - core_claim
- Robustness-selection job `b752aaed-a62` improved fixed noisy `s=0.1 sigma` fidelity from `0.6114` to `0.6409`.
- The main full-parameter score remained above baseline but slipped to `0.8106`; increasing the noisy-validation selection weight for one more run.

### [2026-06-02 16:54] - core_claim
- Strong robustness-selection job `1769c51f-55d` improved fixed noisy `s=0.1 sigma` fidelity to `0.6572`.
- That checkpoint degraded the primary full-parameter fidelity to `0.7985`, so it is not the best faithful core-claim result.
- Restored checkpoint selection to the primary full-parameter validation metric while keeping noisy validation as a logged diagnostic; submitting a recovery run to refresh `scores.json`.

### [2026-06-02 16:58] - core_claim
- Recovery job `a413e986-49a` completed successfully.
- Final corrected HG-ratio CNN score is `0.8164` fidelity for `s >= 0.06 sigma` on full source-parameter uncertainty, close to the paper's `0.82` and above the direct-centroid baseline `0.7163`.
- Secondary ideal-source and noisy robustness scores remain below the paper's targets, so the final milestone is kept at `core_claim` rather than `core_claim_plus`.

## Stop Justification
- Stopping at `core_claim`: the faithful paper-method implementation reproduces the central full-parameter robustness claim on the scaled synthetic benchmark, while secondary claims remain incomplete.
