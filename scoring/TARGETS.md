# Evaluation Targets

Scored on the hidden test (`scoring/scores_test.json`); the same metrics on the dev pool are in `scoring/scores_train.json`. Directions, coefficients and weights are in `scoring/reference.json`.

## Primary: synthetic_full_parameter_uncertainty (weight 0.5)
Sub-diffraction separation estimation with every source nuisance parameter unknown.
- **Metric**: `fidelity_s_ge_006` (higher is better), the paper's headline statistic.
- Also scored: `mean_fidelity`, `low_s_fidelity` (s < 0.1 sigma), `p90_abs_error` (lower is better).
- **Gate**: `fidelity_s_ge_006` must exceed the direct-imaging baseline's by at least 0.001, or every metric of every experiment gets its worst value.

## Constraint: synthetic_full_parameter_uncertainty / worst_nuisance_quadrant_fidelity
The paper's claim is that the estimate does not depend on the unknown coherence and brightness balance. Scored as the lowest mean fidelity over the four coherence x balance quadrants (higher is better).

## Secondary: synthetic_ideal_source (weight 0.2)
The best-case setting with only the separation varying, mixed into the same pool.
- **Metric**: `mean_fidelity` (higher is better); also `fidelity_s_ge_006`, `low_s_fidelity`, `p90_abs_error`.

## Constraint: synthetic_noise_robustness (weight 0.3)
The estimate must stay accurate under heavy background brightening or photon loss (200 to 1,400 corrupted pixels per image).
- **Metric**: `mean_fidelity` (higher is better); also `fidelity_s_ge_006`, `high_corruption_fidelity` (1,000 or more corrupted pixels), `p90_abs_error`.
