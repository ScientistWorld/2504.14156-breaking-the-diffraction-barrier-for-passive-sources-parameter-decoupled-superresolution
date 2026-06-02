# Reproduction Milestones

**Current: method_runs**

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

## Stop Justification
- Not stopped. A corrected validation job is being submitted.
