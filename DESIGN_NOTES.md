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

Runtime outcome:

- CPU evaluation jobs populated `scoring/scores_train.json` and `scoring/scores_test.json` for `physics_informed_cnn` and `direct_centroid`.
- Post-design validation passes after mapping the proposed artifact name to `physics_informed_cnn` and declaring `direct_centroid` as a baseline in `scoring/reference.json`.
- Train/test primary-metric gaps are small but nonzero: proposed full-parameter fidelity is 0.8131 train vs 0.8192 test, proposed ideal-source mean fidelity is 0.7682 train vs 0.7744 test, and proposed noise-robustness mean fidelity is 0.6462 train vs 0.6465 test.
- The direct-centroid baseline is much stronger on the ideal-source slice, but the proposed method remains stronger on the hard nuisance-parameter slice and the noise robustness constraint, so the gym is usable with that caveat.
