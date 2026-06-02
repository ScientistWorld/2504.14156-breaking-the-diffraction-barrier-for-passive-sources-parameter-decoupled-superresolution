# Evaluation

How success is measured. Describe only the metrics, targets, and evaluation procedure — do NOT describe the paper's method or how they achieved these results. Think of this as a general evaluation protocal for other scientists trying to solve the same problem, where they should not see this paper's solution.

## Metrics

The primary metric is normalized separation fidelity:

`F = 1 - |s_est - s_true| / (s_est + s_true)`.

Higher is better and 1.0 is perfect. Official scored metrics are the mean fidelity over each fixed test set and, where relevant, the mean fidelity restricted to examples with `s_true >= 0.06 sigma`.

## Baselines and Targets

The direct-imaging baseline estimates separation from the second moment of the image intensity distribution. The target system should substantially outperform this baseline under nuisance parameter variation.

Paper targets used in `scoring/reference.json` include fidelity above 0.82 for `s >= 0.06 sigma` with randomized source parameters, about 0.90 fidelity in simpler synthetic settings, and about 0.90 fidelity at `s=0.1 sigma` under substantial pixel brightness corruption or loss.

## Evaluation Protocol

Methods write prediction artifacts containing `<experiment>_pred_s` arrays for each experiment key in `data/eval_sets.py`. Ground-truth labels are owned by the evaluator and generated from the fixed evaluation seeds, so methods must not provide or override `true_s`. `scripts/evaluate.sh` reads prediction artifacts through `eval/` and writes `scoring/scores.json`; it does not import or rerun the proposed method.
