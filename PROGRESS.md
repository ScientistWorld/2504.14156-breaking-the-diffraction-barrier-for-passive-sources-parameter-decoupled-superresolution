# Progress

## What Works

- Implemented the paper's computational pipeline at a scaled synthetic level: passive two-source image rendering from the density-matrix intensity, HG-ratio-derived targets from Eq. 5-7, a CNN with average pooling and six sigmoid outputs, direct-imaging baseline, and artifact-only evaluator.
- The workspace now has runnable scripts for baseline, method, evaluation, download, and end-to-end reproduction.

## Results

- Current continuation audit: the latest job artifacts still come from the older q-th-root HG-ratio implementation, so `scores.json` is stale relative to the post-reset code. A method-integrity audit also found that the current target function computed normalized separation directly while describing HG ratios. The code now explicitly constructs same-parity HG ratios from `eta_q/eta_n`, transforms them for stable sigmoid supervision, and decodes channel 2 by undoing the `r20` transform and applying Eq. 7. A fresh compute job is required before restoring `core_claim`.
- Packaging audit update: the official `reference.json` has been reduced to the paper-backed fidelity metrics only. Earlier MAE and superresolution-factor entries were useful diagnostics but were not clearly reported numeric paper targets, so they are no longer part of the automated comparison.
- Job `faae8b45-8af` completed the explicit same-parity HG-ratio run and passed the full validator. The method reached `fidelity_s_ge_006=0.8162` and `mean_fidelity=0.7748` on full source-parameter uncertainty, close to the paper's `0.82` fidelity target and above the direct-centroid baseline (`0.7163`, `0.6739`).
- The same job scored `mean_fidelity=0.7694` on the ideal-source setting and `0.6411` on the noisy fixed-`s=0.1 sigma` setting. These are honest secondary diagnostics and are below the paper's `0.90` targets, so the restored milestone is `core_claim`.
- The current code now attempts one bounded improvement: inference aggregates the nonconstant six-mode ratio channels with a median before applying the `r20` inversion, preserving the HG-ratio computation while using more of the paper's six-neuron head.
- Job `4e0f39f1-8ea` completed the median six-mode aggregation run. It kept the main full-parameter result at `fidelity_s_ge_006=0.8159` and improved noisy fixed-separation fidelity from `0.6411` to `0.6512`, but ideal-source fidelity decreased to `0.7622`; this is still `core_claim`, not `core_claim_plus`.
- Job `42482a5a-fa9` completed the near-primary, noise-aware checkpoint-selection run. It improved fixed noisy `s=0.1 sigma` fidelity to `0.7148`, but reduced the primary full-parameter result to `fidelity_s_ge_006=0.8086`, so it is not a better final reproduction than the restored primary runs.
- The current submitted run restores primary-metric checkpoint selection by default. Robustness-aware selection remains available through `--primary-margin`, but production runs now save the checkpoint that maximizes the full source-parameter validation fidelity.
- Current turn update: an audit found that the prior target encoding included odd/even HG ratios, but the paper's parameter decoupling only holds for same-parity mode ratios. The code now supervises the six-output CNN with valid same-parity HG-ratio inversions and the evaluator no longer trusts method-produced ground-truth arrays. A new job is required before claiming this corrected implementation above `method_runs`.
- Job `5be49588-d1a` ran end-to-end, validating the environment and writing scores.
- Direct-imaging baseline scores showed the evaluator and synthetic data are functional: ideal-source mean fidelity was `0.970`, full-parameter fidelity for `s>=0.06` was `0.716`, and noise-robustness mean fidelity was `0.417`.
- The first CNN run failed scientifically: predicted separations collapsed to zero, giving `0.000` fidelity for all CNN experiments. This was traced to a loss/target imbalance where a constant output channel dominated the six-neuron ratio head.
- Job `81923d00-a53` confirmed the constant-channel fix was insufficient: sigmoid outputs still saturated near zero (`pred_s_mean` around `1.7e-10`) and fidelity remained `0.000`.
- Job `70291afa-64a` reproduced the core claim on the scaled synthetic full-parameter benchmark. The physics-informed CNN reached `fidelity_s_ge_006=0.816`, `mean_fidelity=0.774`, and `mae=0.101`, beating the direct-centroid baseline (`0.716`, `0.674`, and `0.211`) while staying close to the paper's reported full-parameter fidelity target of about `0.82`.
- The same run also showed a robustness benefit at fixed noisy separation: the CNN reached `mean_fidelity=0.625` versus `0.417` for the direct baseline.
- The ideal-source secondary setting remains weaker than direct imaging (`0.813` versus `0.970` fidelity), so the latest code now saves the best validation epoch and weights small-separation examples more heavily before another run.
- Job `c36c80c9-fb4` completed the best-checkpoint, small-separation-weighted run. Full nuisance-parameter fidelity remained above direct imaging (`0.807` versus `0.716` for `s>=0.06`), and noisy fixed-separation fidelity improved to `0.706` versus `0.417` for direct imaging.
- The final validated `scores.json` supports `core_claim_plus`: the core claim holds on the main full-uncertainty setting and on an additional noisy setting. It does not reproduce the ideal-source secondary result, where direct imaging remains stronger in this scaled benchmark.
- The direct-centroid baseline is retained as a local diagnostic in `scoring/baseline_scores.json`. It is not included in `scoring/reference.json` because the paper does not report direct-centroid baseline numbers for these experiments.
- Integrity correction for the next run: the prior CNN target was normalized separation, which was too close to generic regression. The current code trains the six sigmoid outputs on normalized HG ratios `eta_q/eta_0` from Eq. 6 and recovers separation from the scaled `r20` channel using Eq. 7. The milestone has been conservatively reset to `method_runs` until the corrected job completes.
- Audit update: raw normalized `r20` is a poor sigmoid target because it scales as `s^4` and becomes extremely small in the sub-diffraction range. The current submitted code uses the q-th root of each normalized HG ratio, then raises the predicted channel back to the q power before applying the Eq. 7 `r20` inversion.
- Job `454432a5-fed` completed the q-th-root HG-ratio run. The corrected method reached `fidelity_s_ge_006=0.8155` on full source-parameter uncertainty, close to the paper target `0.82` and above the direct-centroid baseline `0.7163`; this restores `core_claim`.
- The same corrected run scored `0.6114` mean fidelity on fixed noisy `s=0.1 sigma`, still above direct centroid (`0.4166`) but below the paper target (`0.90`) and below the earlier less-faithful target run. The next run selects checkpoints using both full-parameter and noisy validation metrics.
- Job `b752aaed-a62` completed the combined-selection run. It improved fixed noisy `s=0.1 sigma` fidelity to `0.6409`, but reduced full-parameter `fidelity_s_ge_006` to `0.8106`; this still supports `core_claim` but is not a clean `core_claim_plus`.
- Job `1769c51f-55d` completed the stronger noisy-selection run. It improved fixed noisy `s=0.1 sigma` fidelity to `0.6572`, but reduced the primary full-parameter `fidelity_s_ge_006` to `0.7985`. This is worse than the faithful `454432a5-fed` core result, so the training code now selects checkpoints by the main full-parameter validation fidelity again while continuing to log noisy validation metrics.
- Job `a413e986-49a` completed the recovery run with primary-metric checkpoint selection restored. Final `scores.json` reports `fidelity_s_ge_006=0.8164`, `mean_fidelity=0.7742`, and `mae=0.1016` for the full-parameter uncertainty benchmark, which supports the central paper claim on the scaled synthetic benchmark.
- Final secondary scores are lower than the paper's reported values: ideal-source mean fidelity is `0.7711`, and fixed noisy `s=0.1 sigma` mean fidelity is `0.6179`. These are included as honest diagnostics, not claimed as reproduced secondary results.

## Remaining

- Future work can tune architecture, target weighting, or training schedules to improve the ideal-source secondary setting and the very-low-separation superresolution factor.
- Reproducing the laboratory MZ/SLM experiments remains out of scope because the paper's experimental image data are not released.

## Issues

- Resolved: job `faae8b45-8af` regenerated `scoring/scores.json` for the explicit same-parity HG-ratio implementation.
- The paper does not specify exact CNN layer counts, filter sizes, optimizer, batch size, or exact six-neuron target encoding. The implementation follows the described architecture family and preserves the HG-ratio computation used to recover separation.
- First CNN target encoding made the separation-bearing outputs too easy to ignore; the target has been revised so all six outputs carry the stable transformed HG-ratio value.
- The transformed HG-ratio value was still too close to zero for sigmoid training, so it is now normalized by the maximum training separation and inverted back during prediction.
- The latest target fix removes invalid odd/even mode ratios and uses only ratios whose nuisance terms cancel under Eq. 6.
- Best validation checkpoint selection and sub-diffraction-weighted loss were added after `core_claim` to address the remaining low-separation and secondary-setting gaps.
- The final weighted run improved noise robustness but slightly reduced the full-parameter fidelity relative to the previous run. The resulting score is still above baseline and still supports the central claim.
- Resolved: the explicit same-parity target-conditioning fix has been scored and restores `core_claim`.
- After `454432a5-fed`, `scores.json` is current for the q-th-root HG-ratio target. Further work is focused on improving robustness enough to justify `core_claim_plus`.
- After `b752aaed-a62`, `scores.json` is current for the combined-selection checkpoint. Robustness improved but remains the limiting result.
- After `1769c51f-55d`, `scores.json` reflects a robustness-heavy checkpoint that is not the best primary result. A recovery run is being submitted with primary-metric checkpoint selection restored.
- After `a413e986-49a`, `scores.json` is current for the restored primary-metric checkpoint and is the final reported reproduction result.
- Continuation audit after milestone reset found that `scores.json` predated the same-parity target correction and that the previous target computation was too close to direct separation regression. The target/decoder path now explicitly uses the paper's HG ratio computation, and job `faae8b45-8af` generated valid scores for that code.
- Median aggregation improved the noise setting only slightly. The current checkpoint selector now uses noisy validation as a secondary criterion while preserving near-best primary validation fidelity.
- Job `42482a5a-fa9` showed that the near-primary noise selector improves the secondary noise diagnostic at the cost of the main result. The default selector has therefore been reset to choose the best primary full-uncertainty checkpoint.

## Deviations from Paper

<!-- Do not edit this section unless you deviated from the paper's original setup.
     For each deviation, document: what the paper used, what you substituted, and why.

     ACCEPTABLE deviations (data/resource/scale substitutions — milestones still valid):
       - Replaced a proprietary dataset with a public one
       - Used a smaller model of the same architecture
       - Scaled down training (fewer epochs, smaller batch)
       - Used a different library for the same algorithm

     UNACCEPTABLE deviations (algorithm substitutions — milestones above 'none' are void):
       - Replaced the paper's algorithm with a fundamentally different one
       - Wrote a generic model trained to approximate the method's outputs
         instead of implementing the method's computational steps

     The test: could someone reading your code identify which algorithm from
     the paper you implemented? If not, you replaced the method. -->

- The first smoke run used 50,000 images for 7 epochs to validate the pipeline. After the failed target scaling was diagnosed, defaults were raised to the paper's 200,000 generated images for 7 epochs.
- Lab-generated MZ/SLM images are not available; the initial benchmark uses the paper's computer-generated evaluation settings.
- The trained target is an invertible, normalized transform of same-parity HG ratios rather than the raw ratios. This keeps the paper's parameter-decoupled ratio computation but avoids sigmoid targets near zero in the sub-diffraction range, where raw `r20` scales as `s^4`.
