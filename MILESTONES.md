# Reproduction Milestones

**Current: core_claim_plus**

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

### [2026-06-02 00:00] - core_claim
- Job `70291afa-64a` completed end-to-end and validated the paper's actual parameter-decoupled HG-ratio-assisted CNN pipeline on the scaled synthetic benchmark.
- On the full nuisance-parameter setting, the method reached `fidelity_s_ge_006=0.816` versus `0.716` for direct imaging, close to the paper's reported full-parameter target of about `0.82`.
- The method also improved the noisy fixed-separation setting (`0.625` versus `0.417` mean fidelity), while the ideal-source setting remains a gap for future improvement.
- Updated training to select the best validation checkpoint and emphasize small separations before submitting another improvement run.

### [2026-06-02 00:00] - core_claim_plus
- Job `c36c80c9-fb4` completed end-to-end with best-validation checkpoint selection and sub-diffraction-weighted ratio loss.
- The full nuisance-parameter setting still supports the core claim (`fidelity_s_ge_006=0.807` for the CNN versus `0.716` for direct imaging).
- The additional noisy fixed-separation setting improved substantially (`mean_fidelity=0.706` for the CNN versus `0.417` for direct imaging), giving an additional reproduced setting beyond the minimum.
- The ideal-source secondary setting remains below direct imaging, so the reproduction is stopped at `core_claim_plus` rather than claiming secondary or majority coverage.

## Stop Justification
- Stopped after reaching `core_claim_plus`. Further gains would likely require architecture and hyperparameter search beyond the minimum reusable reproduction, while the packaged environment already supports future optimization against the same scores.
