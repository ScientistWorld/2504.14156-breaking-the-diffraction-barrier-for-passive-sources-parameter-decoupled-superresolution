# Reproduction Milestones

**Current: none**

<!-- Milestone levels (update "Current" above as you progress):
  none             — just started, no meaningful progress yet
  method_runs      — the paper's method executes end-to-end without errors
  core_claim       — minimum experiment supports the paper's central claim
  core_claim_plus  — core claim reproduced on additional settings
  secondary_claims — secondary results or contributions reproduced
  majority         — more than half of reported results reproduced
  near_complete    — most results reproduced, only minor gaps remain
  full             — all reported results reproduced
-->

## Progress Log

### [2026-06-02 00:00] - none
- Read the paper and extracted the passive two-source density model, HG mode probabilities, ratio inversion, CNN training description, and reported targets.
- Implemented the initial procedural data generator, proposed CNN, direct-imaging baseline, evaluator, scripts, and benchmark documentation.

### [2026-06-02 00:00] - none
- Job `5be49588-d1a` completed end-to-end, but the CNN collapsed to zero separation predictions.
- Diagnosed this as target/loss imbalance in the six-neuron HG-ratio head and revised the target scaling before resubmission.

### [2026-06-02 00:00] - none
- Job `81923d00-a53` completed end-to-end at 200,000 training images, but sigmoid outputs still saturated near zero and the CNN did not reproduce the claim.
- Revised the target encoding again to use the normalized Eq. 7 HG-ratio inversion over the known training separation range.

## Stop Justification
- Not stopped; first compute job is being prepared.
