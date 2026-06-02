# Progress

## What Works

- Implemented the paper's computational pipeline at a scaled synthetic level: passive two-source image rendering from the density-matrix intensity, HG-ratio-derived targets from Eq. 5-7, a CNN with average pooling and six sigmoid outputs, direct-imaging baseline, and artifact-only evaluator.
- The workspace now has runnable scripts for baseline, method, evaluation, download, and end-to-end reproduction.

## Results

- Job `5be49588-d1a` ran end-to-end, validating the environment and writing scores.
- Direct-imaging baseline scores showed the evaluator and synthetic data are functional: ideal-source mean fidelity was `0.970`, full-parameter fidelity for `s>=0.06` was `0.716`, and noise-robustness mean fidelity was `0.417`.
- The first CNN run failed scientifically: predicted separations collapsed to zero, giving `0.000` fidelity for all CNN experiments. This was traced to a loss/target imbalance where a constant output channel dominated the six-neuron ratio head.
- Job `81923d00-a53` confirmed the constant-channel fix was insufficient: sigmoid outputs still saturated near zero (`pred_s_mean` around `1.7e-10`) and fidelity remained `0.000`.

## Remaining

- Re-run after normalizing the HG-ratio inversion target to the full `[0,1]` sigmoid range and verify the CNN beats the direct baseline on the full-parameter and noise robustness settings.
- If the fixed run succeeds, consider additional robustness settings or a larger validation suite.

## Issues

- The paper does not specify exact CNN layer counts, filter sizes, optimizer, batch size, or exact six-neuron target encoding. The implementation follows the described architecture family and preserves the HG-ratio computation used to recover separation.
- First CNN target encoding made the separation-bearing outputs too easy to ignore; the target has been revised so all six outputs carry the stable transformed HG-ratio value.
- The transformed HG-ratio value was still too close to zero for sigmoid training, so it is now normalized by the maximum training separation and inverted back during prediction.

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
