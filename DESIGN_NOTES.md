# Train/Test Evaluation Design Notes

Checked the first-pass split for copy-paste mistakes, hardcoded method defaults, cross-import leakage, paper-agreement metrics, missing train/test score stubs, and static script validity.

Changes made:

- Added metric triangulation in both `eval/train/evaluate.py` and `eval/test/evaluate.py` while preserving the same prediction-artifact interface.
- Added `low_s_fidelity` for variable-separation experiments to catch methods that only optimize the headline `s >= 0.06 sigma` region.
- Added `p90_abs_error` to all experiments to penalize tail separation failures that can be hidden by mean fidelity.
- Added `worst_nuisance_quadrant_fidelity` for the full-parameter experiment to stress the parameter-decoupling claim across coherence and brightness-balance subgroups.
- Updated `scoring/reference.json` so every weighted metric has `higher_is_better`, `coefficient`, and `description`; removed paper-agreement-shaped wording and kept metrics on scientific quantities.

Static checks performed:

- `bash -n scripts/evaluate_train.sh`
- `bash -n scripts/evaluate_test.sh`
- `python -m json.tool scoring/reference.json`
- Grepped for train/test cross-imports and forbidden paper-agreement metric wording.
- Confirmed `scoring/scores_train.json` and `scoring/scores_test.json` do not exist.

Runtime concerns for the next iteration:

- The fixed-0.1-sigma noise robustness experiment remains intrinsically easier to game than the variable-separation experiments because all true separations are identical; `p90_abs_error` helps catch tail failures but cannot distinguish a real robust predictor from a constant 0.1 predictor on that slice alone.
- Train and test still split the same fixed prediction arrays by index. This is lightweight and compatible with future methods, but it cannot protect against a method that deliberately reads the public deterministic labels from `data/eval_sets.py`.
- The runner should verify that the new metrics produce non-saturated values for the current reproduction and that score files include the new metric keys for each declared experiment.
