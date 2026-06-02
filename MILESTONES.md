# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-06-02 16:42] - method_runs
- Existing pipeline had run end-to-end, but the target encoding was normalized separation rather than an explicit HG-mode probability ratio.
- Corrected the method to train on normalized HG ratios eta_q/eta_0 and invert the scaled r20 channel with Eq. 7; submitting a new job before reclaiming core_claim.

## Stop Justification
- Not stopped; corrected HG-ratio reproduction is being retrained and evaluated.
