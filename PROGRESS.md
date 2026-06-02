# Progress

## What Works

- Implemented the paper's computational pipeline at a scaled synthetic level: passive two-source image rendering, log-compressed same-parity HG-ratio targets from Eq. 5-7, a six-output CNN with average pooling, a direct-imaging baseline, and artifact-only evaluation.
- The runnable environment is complete: `scripts/download.sh`, `scripts/baseline.sh`, `scripts/method.sh`, `scripts/evaluate.sh`, and `scripts/reproduce.sh` all exist and the full job pipeline passes `validate.py --compare`.
- Evaluation is method-independent. `eval/` reads prediction artifacts, regenerates labels from tracked evaluation definitions, and does not import from `method/`.

## Results Achieved

- Previous recovery job `8801eaec-fc1` selected epoch 7 by primary full-uncertainty validation fidelity and passed the validator.
- Previous `scoring/scores.json` from the normalized-ratio target encoding:
  - `synthetic_full_parameter_uncertainty`: `fidelity_s_ge_006=0.8161`, `mean_fidelity=0.7750`.
  - `synthetic_ideal_source`: `fidelity_s_ge_006=0.8095`, `mean_fidelity=0.7713`.
  - `synthetic_noise_robustness`: `fidelity_s_ge_006=0.6463`, `mean_fidelity=0.6463`.
- Direct-centroid baseline diagnostics in `scoring/baseline_scores.json`:
  - `synthetic_full_parameter_uncertainty`: `fidelity_s_ge_006=0.7163`, `mean_fidelity=0.6739`.
  - `synthetic_ideal_source`: `fidelity_s_ge_006=0.9699`, `mean_fidelity=0.9699`.
  - `synthetic_noise_robustness`: `fidelity_s_ge_006=0.4166`, `mean_fidelity=0.4166`.
- A stricter target encoding has now replaced the normalized-ratio version because the old transform collapsed too closely to direct separation regression. A fresh job is pending before restoring any `core_claim` milestone for the stricter implementation.

## What Remains

- Secondary synthetic settings are not reproduced to the paper's reported `0.90` level. The ideal-source setting remains weaker than direct centroid in this scaled benchmark, and the fixed-noise setting improves over direct centroid but remains below the paper.
- Reproducing the laboratory MZ/SLM experiments remains out of scope because the paper's experimental image data are not released.
- Retrain and score the stricter log-compressed HG-ratio implementation.
- If the stricter run recovers the main result, tune the CNN architecture, target weighting, or training schedule to improve ideal-source and noisy-setting fidelity without compromising the full-uncertainty result.

## Issues Encountered

- Early target encodings collapsed because raw `r20` scales as `s^4` and is too small for stable sigmoid supervision in the sub-diffraction range.
- A continuation audit found invalid odd/even HG ratios in a prior target encoding. The current code uses only same-parity mode ratios whose nuisance terms cancel under Eq. 6.
- A later audit found the normalized same-parity target transform was mathematically close to direct separation regression. The current code instead supervises log-compressed HG ratios and decodes them through the paper's ratio formula.
- A near-primary, noise-aware checkpoint selector improved fixed-noise fidelity to `0.7148` but reduced the main full-uncertainty score to `0.8086`. The default selector was restored to maximize the primary full-uncertainty validation metric.

## Deviations from Paper

- The benchmark uses the paper's computer-generated source model rather than laboratory MZ/SLM images, which are unavailable.
- Training uses the paper's synthetic scale of 200,000 generated images and 7 epochs, but the exact CNN layer counts, optimizer details, and six-neuron target normalization are not fully specified in the paper.
- The trained target is an invertible, log-compressed transform of same-parity HG ratios rather than raw ratios. This preserves the parameter-decoupled HG-ratio computation while avoiding near-zero sigmoid targets in the sub-diffraction regime.
