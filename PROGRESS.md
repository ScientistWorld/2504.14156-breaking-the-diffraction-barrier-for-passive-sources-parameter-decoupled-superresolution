# Progress

## What Works

- Implemented the paper's computational pipeline at a scaled synthetic level: passive two-source image rendering from the density-matrix intensity, HG-ratio-derived targets from Eq. 5-7, a CNN with average pooling and six sigmoid outputs, direct-imaging baseline, and artifact-only evaluator.
- The workspace now has runnable scripts for baseline, method, evaluation, download, and end-to-end reproduction.

## Results

- No reproduced scores yet. The first submitted job will train and evaluate the method.

## Remaining

- Run the submitted job, inspect `scoring/scores.json`, and iterate if the method does not clearly beat the direct-imaging baseline and support the full-parameter uncertainty claim.
- If the first scaled run succeeds, expand toward larger training sample counts or additional robustness settings.

## Issues

- The paper does not specify exact CNN layer counts, filter sizes, optimizer, batch size, or exact six-neuron target encoding. The implementation follows the described architecture family and preserves the HG-ratio computation used to recover separation.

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

- The paper trained on 200,000 images for 7 epochs. The default first run uses 50,000 images for 7 epochs to validate the pipeline within budget, while keeping the same generation procedure, target equations, and training regime.
- Lab-generated MZ/SLM images are not available; the initial benchmark uses the paper's computer-generated evaluation settings.
