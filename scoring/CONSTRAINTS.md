# Scientist Constraints

## Data
Train only on images you generate with the provided source and camera model (`data/two_source.py`, any seeds and settings) and on the labelled dev pool (`data/dev_inputs.npz` with `eval/train/dev_labels.npz`). External image datasets would change the benchmark distribution rather than improve the method. The hidden-test images (`data/test_inputs.npz`) are for prediction only.

## Evaluation
Do not modify `eval/`, the `scripts/evaluate*.sh` entry points, the input pools, or the fidelity metric when reporting comparable scores. Predictions must be per-image separation estimates written to `checkpoints/<method>_predictions.npz` (`dev_pred_s`, `test_pred_s`) by the method itself; the evaluators compute every score. The name `direct_centroid` is reserved for the evaluators' baseline row.

## Resource Scale
For comparable submissions keep the image resolution at 38 x 38 and train each method on at most 200,000 generated images (the paper's training-set size; the dev pool may be used in addition). The benchmark is meant to measure better inference under nuisance variation, not gains from unlimited synthetic data.

## Test-time information
Estimate each separation from its image alone. Do not use generator parameters, experiment membership, or any per-image side information at prediction time.

## Compliance Checklist
- [ ] Training data come from `data/two_source.py` and the dev pool only.
- [ ] `eval/` and `scripts/evaluate*.sh` are unchanged for final scoring.
- [ ] The prediction artifact holds the method's own per-image estimates.
- [ ] Image resolution is 38 x 38.
- [ ] At most 200,000 generated training images per method.
