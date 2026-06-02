# Evaluation

How success is measured. Describe only the metrics, targets, and evaluation procedure — do NOT describe the paper's method or how they achieved these results. Think of this as a general evaluation protocal for other scientists trying to solve the same problem, where they should not see this paper's solution.

## Metrics

The primary metric is normalized separation fidelity:

`F = 1 - |s_est - s_true| / (s_est + s_true)`.

Higher is better and 1.0 is perfect. The evaluator also reports mean absolute separation error in units of `sigma` (lower is better) and the smallest-separation superresolution factor at which fidelity reaches the target threshold, expressed as `1 / s_true` (higher is better).

## Baselines and Targets

The direct-imaging baseline estimates separation from the second moment of the image intensity distribution. The target system should substantially outperform this baseline under nuisance parameter variation.

Paper targets used in `scoring/reference.json` include fidelity above 0.82 for `s >= 0.06 sigma` with randomized source parameters, about 0.90 fidelity in simpler synthetic settings, and about 0.90 fidelity at `s=0.1 sigma` under substantial pixel brightness corruption or loss.

## Evaluation Protocol

Methods write prediction artifacts containing `true_s` and `pred_s` arrays for each experiment. `scripts/evaluate.sh` reads these artifacts through `eval/` and writes `scoring/scores.json`; it does not import or rerun the proposed method. Synthetic test sets use fixed seeds and the same image generator for every method.
