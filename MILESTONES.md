# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-06-02 16:42] - method_runs
- Existing pipeline had run end-to-end, but the target encoding was normalized separation rather than an explicit HG-mode probability ratio.
- Corrected the method to train on normalized HG ratios eta_q/eta_0 and invert the scaled r20 channel with Eq. 7; submitting a new job before reclaiming core_claim.

### [2026-06-02 16:43] - method_runs
- Audit found the corrected raw-ratio target may be numerically ill-conditioned because r20 scales as s^4 in the sub-diffraction range.
- Replaced it with a q-th-root normalized HG-ratio target and kept Eq. 7 inversion for predictions; submitting a container job to produce fresh scores.

## Stop Justification
- Not stopped; corrected HG-ratio reproduction is being retrained and evaluated.
