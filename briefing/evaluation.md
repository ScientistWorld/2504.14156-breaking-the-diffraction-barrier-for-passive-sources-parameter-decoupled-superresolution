# Evaluation

## Metric

Every scored number is built from the normalized separation fidelity of each image,

`F = 1 - |s_est - s_true| / (s_est + s_true)`,

where separations are in units of the point-spread-function width sigma. `F` is in [0, 1], 1 is perfect, and it is a symmetric relative error, so a factor-of-two miss costs the same at 0.03 sigma as at 0.6 sigma.

## Inputs and the prediction artifact

Two fixed pools of 38 x 38 8-bit images ship with the gym, without labels:

- `data/dev_inputs.npz` (6,000 images), scored by `scripts/evaluate_train.sh` (labels in `eval/train/`);
- `data/test_inputs.npz` (12,000 images), scored by the hidden test (labels are not in the workspace).

Each pool mixes three experiments (see `scoring/EXPERIMENTS.md`) in a shuffled order; which image belongs to which experiment is not revealed. All images come from the camera and source model described in `data/two_source.py` (Poisson photon noise, random pixel brightening and dimming, 8-bit quantization, unknown orientation, centroid shift and photon budget). The dev and test pools are drawn from the same distribution with different random seeds.

A method writes one artifact `checkpoints/<method_name>_predictions.npz` holding

- `dev_pred_s`: shape (6000,), one separation estimate per dev image;
- `test_pred_s`: shape (12000,), one estimate per test image;

in the order of the images in the input files (`data/inputs.py` has a loader and a writer).

## Scoring rules

- Every artifact in `checkpoints/` is scored. No method writes scores; the evaluators recompute everything from the per-image estimates.
- Estimates above 2 sigma are clipped to 2 sigma.
- A run **fails** if its artifact is missing or unreadable, lacks the array, has the wrong length, or holds a NaN, an infinity or a negative separation.
- A run also **fails** if its headline fidelity on the full-uncertainty experiment does not exceed the direct-imaging baseline's on the same images by at least 0.001.
- A failed run gets the worst value of every metric in every experiment (fidelity 0, 90th-percentile error 2 sigma).

`bash scripts/evaluate_train.sh` scores every artifact on the dev pool and writes `scoring/scores_train.json`; `bash scripts/evaluate.sh <name>` scores one artifact on the dev pool into `scoring/scores.json`. The hidden test applies the same rules to `test_pred_s` and writes `scoring/scores_test.json`.

## Metrics per experiment

Per experiment the evaluator reports the mean fidelity, the mean fidelity over images with `s_true >= 0.06 sigma` (the paper's headline threshold), the 90th-percentile absolute error, and one or two slice metrics: fidelity below 0.1 sigma, the worst of four coherence x balance quadrants (full uncertainty), or fidelity with 1,000 or more corrupted pixels (noise robustness). `scoring/reference.json` lists every metric with its direction, coefficient and experiment weight.

## Baseline

The direct-imaging baseline (`direct_centroid`, always reported by the evaluators) estimates the separation from the second moments of the image intensity. It needs no training and is biased whenever the sources are not incoherent and equally bright.

## Reference values

`scoring/reference.json` keeps the paper's reported numbers (fidelity above 0.82 for `s >= 0.06 sigma` under full source-parameter uncertainty; about 0.9 in simpler and noise-only settings). They were measured on noise-free images with fixed separations or per-separation bins, so they are context, not targets on this gym's scale.
