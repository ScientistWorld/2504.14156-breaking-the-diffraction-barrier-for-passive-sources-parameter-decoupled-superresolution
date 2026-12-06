# Progress

## What Works

- The paper's computational pipeline on synthetic data:
  - a passive two-source image model (Eq. 3) with a camera model (Poisson photon noise, background brightening and photon-loss pixel corruption, 8-bit quantization, unknown orientation, centroid shift and photon budget);
  - a six-output CNN with average pooling, trained on the Eq. 5 HG mode probabilities p0..p5, with s read from the decoupled ratio p2/p0 via Eq. 7;
  - a direct-imaging (second-moment) baseline.
- Evaluation scores prediction artifacts only:
  - `scripts/evaluate_train.sh` scores the 6,000-image dev pool against labels in `eval/train/`;
  - the hidden test scores the 12,000-image test pool against labels that exist only in `eval/test/`.
  - Both pools are unlabelled, shuffled mixes of three experiments.
  - Failed runs get worst values. A run must beat the baseline's headline on the full-uncertainty experiment.
- `scripts/run.sh` reproduces the reference end to end (`HARDENING_CHECKS=1` also runs the hardening checks in `redteam/hardened/`).

## Results (hidden test, `scoring/scores_test.json`)

| experiment | metric | reference | direct imaging |
|---|---|---|---|
| full source-parameter uncertainty | F(s >= 0.06 sigma) | 0.772 | 0.662 |
| full source-parameter uncertainty | worst coherence x balance quadrant F | 0.655 | 0.522 |
| ideal sources | mean F | 0.644 | 0.535 |
| heavy corruption | mean F | 0.674 | 0.576 |

The reference beats the baseline on every scored metric of every experiment. Dev-pool scores agree within 0.01. Wider and longer training (inside the 200k-image budget) scores higher; less training and the paper's key-idea ablation score lower. See `HARDENING.md`.

## Deviations from Paper

- The paper's MZ/SLM laboratory images are not available, so evaluation is on the paper's synthetic source model, plus photon noise and 8-bit quantization.
- The paper does not specify these details, so they were filled in:
  - layer sizes, optimizer, loss (binary cross-entropy on the sigmoid outputs) and sub-diffraction loss weighting;
  - the per-mode target transform that keeps sub-diffraction probabilities resolvable;
  - the training corruption mix (30% heavy corruption to cover the paper's tested levels);
  - checkpoint selection.
- The paper reports about 0.9 for ideal sources and fixed-s noise tests on noise-free images. This gym's numbers for those settings are not on that scale.
