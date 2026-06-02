# Evaluation Targets

## Primary: synthetic_full_parameter_uncertainty
Tests whether a method estimates sub-diffraction two-source separation when source nuisance parameters are unknown.
- **Metric**: `fidelity_s_ge_006` (higher is better)

## Primary: synthetic_ideal_source
Tests the best-case separation-estimation task when only the separation varies.
- **Metric**: `mean_fidelity` (higher is better)

## Constraint: synthetic_noise_robustness
Tests whether separation estimation remains accurate under source-independent pixel brightness corruption and photon loss.
- **Metric**: `mean_fidelity` (higher is better)
