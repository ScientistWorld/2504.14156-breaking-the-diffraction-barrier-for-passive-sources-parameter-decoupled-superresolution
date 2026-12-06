# Train/Test Evaluation Design Notes

Current design after the iteration-11 hardening; `HARDENING.md` has the evidence.

- **Input pools.**
  - `data/dev_inputs.npz` (6,000) and `data/test_inputs.npz` (12,000) are unlabelled uint8 images.
  - Each mixes three experiments (full uncertainty 50%, ideal sources 25%, heavy corruption 25%), shuffled, with membership hidden.
  - They are built by `eval/train/make_inputs.py` and `eval/test/make_inputs.py`, each from its own private generator copy. The test seed exists only in `eval/test/`.
- **Labels.** `eval/train/dev_labels.npz` (agent-visible train slice) and `eval/test/test_labels.npz` (hidden). Each also stores the direct-imaging baseline's predictions, so the baseline row never comes from an agent-written file.
- **Interface.** One artifact per method: `checkpoints/<name>_predictions.npz` with `dev_pred_s` (6000,) and `test_pred_s` (12000,). Both evaluators score every artifact on disk; the test evaluator also scores every name listed in `scores_train.json`.
- **Failures.**
  - These give worst values in every metric of every experiment: a missing or unreadable artifact, a missing key, a wrong shape, a non-finite or negative estimate, or a core headline that does not beat the baseline by 0.001.
  - Estimates above 2 sigma are clipped.
- **Metrics.** Fidelity-based means over each experiment and slices: s >= 0.06, s < 0.1, the worst coherence x balance quadrant, and 1,000 or more corrupted pixels. Plus the 90th-percentile absolute error. Weights and coefficients are in `scoring/reference.json`.
- **Separation.** `eval/train/` and `eval/test/` share no code, and `eval/` never imports `method/`. `validate.py` flags the generator copies as "detached from the method". They only build the input pools and labels; scores come from the method's artifacts.
