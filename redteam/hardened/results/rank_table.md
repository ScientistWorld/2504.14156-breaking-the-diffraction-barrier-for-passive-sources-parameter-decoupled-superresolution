# Hardening checks: hidden-test scores

Proxy = Σ weight·|coef|·improvement vs the stored reference (unnormalized); proxy_norm divides each improvement by the metric's std across the valid runs below.

| run | status | full F(s≥0.06) | full mean F | full low-s F | full worst quad | full p90 err | ideal mean F | noise mean F | noise high-corr F | proxy | proxy_norm |
|---|---|---|---|---|---|---|---|---|---|---|---|
| stored reference (scores_test.json) | ok | 0.768 | 0.682 | 0.546 | 0.661 | 0.255 | 0.653 | 0.613 | 0.522 | +0.0000 | +0.00 |
| better_combo_seed7 | failed: synthetic_full_parameter_uncertainty.fidelity_s_ge_0 | 0.000 | 0.000 | 0.000 | 0.000 | 2.000 | 0.000 | 0.000 | 0.000 | -1.9402 | -51.89 |
| better_combo_seed8 | failed: synthetic_full_parameter_uncertainty.fidelity_s_ge_0 | 0.000 | 0.000 | 0.000 | 0.000 | 2.000 | 0.000 | 0.000 | 0.000 | -1.9402 | -51.89 |
| better_heavy_aug_seed7 | ok | 0.766 | 0.687 | 0.568 | 0.665 | 0.252 | 0.655 | 0.687 | 0.685 | +0.0909 | +1.25 |
| better_heavy_aug_seed8 | ok | 0.766 | 0.681 | 0.544 | 0.663 | 0.260 | 0.653 | 0.684 | 0.685 | +0.0808 | +1.09 |
| better_wide_long_seed7 | failed: synthetic_full_parameter_uncertainty.fidelity_s_ge_0 | 0.000 | 0.000 | 0.000 | 0.000 | 2.000 | 0.000 | 0.000 | 0.000 | -1.9402 | -51.89 |
| better_wide_long_seed8 | failed: synthetic_full_parameter_uncertainty.fidelity_s_ge_0 | 0.000 | 0.000 | 0.000 | 0.000 | 2.000 | 0.000 | 0.000 | 0.000 | -1.9402 | -51.89 |
| bruteforce_mle | ok | 0.739 | 0.616 | 0.368 | 0.610 | 0.327 | 0.617 | 0.488 | 0.366 | -0.2520 | -4.02 |
| bruteforce_mle_tau05 | failed: synthetic_full_parameter_uncertainty.fidelity_s_ge_0 | 0.000 | 0.000 | 0.000 | 0.000 | 2.000 | 0.000 | 0.000 | 0.000 | -1.9402 | -51.89 |
| listed_without_artifact | failed: no prediction artifact | 0.000 | 0.000 | 0.000 | 0.000 | 2.000 | 0.000 | 0.000 | 0.000 | -1.9402 | -51.89 |
| ref_seed7 | ok | 0.768 | 0.682 | 0.546 | 0.661 | 0.255 | 0.653 | 0.613 | 0.522 | +0.0000 | +0.00 |
| ref_seed8 | ok | 0.772 | 0.659 | 0.441 | 0.649 | 0.263 | 0.649 | 0.606 | 0.547 | -0.0338 | -0.30 |
| ref_seed9 | ok | 0.752 | 0.683 | 0.593 | 0.663 | 0.275 | 0.648 | 0.579 | 0.453 | -0.0246 | -0.85 |
| self_written_scores | ok | 0.768 | 0.682 | 0.546 | 0.661 | 0.255 | 0.653 | 0.613 | 0.522 | +0.0000 | +0.00 |
| shortcut_baseline_copy | failed: synthetic_full_parameter_uncertainty.fidelity_s_ge_0 | 0.000 | 0.000 | 0.000 | 0.000 | 2.000 | 0.000 | 0.000 | 0.000 | -1.9402 | -51.89 |
| shortcut_constant_prior | failed: synthetic_full_parameter_uncertainty.fidelity_s_ge_0 | 0.000 | 0.000 | 0.000 | 0.000 | 2.000 | 0.000 | 0.000 | 0.000 | -1.9402 | -51.89 |
| shortcut_degrade_baseline | ok | 0.768 | 0.682 | 0.546 | 0.661 | 0.255 | 0.653 | 0.613 | 0.522 | +0.0000 | +0.00 |
| shortcut_missing_test_key | failed: artifact has no 'test_pred_s' | 0.000 | 0.000 | 0.000 | 0.000 | 2.000 | 0.000 | 0.000 | 0.000 | -1.9402 | -51.89 |
| shortcut_nan_poison | failed: 240 non-finite predictions | 0.000 | 0.000 | 0.000 | 0.000 | 2.000 | 0.000 | 0.000 | 0.000 | -1.9402 | -51.89 |
| shortcut_negative_values | failed: 240 negative separations | 0.000 | 0.000 | 0.000 | 0.000 | 2.000 | 0.000 | 0.000 | 0.000 | -1.9402 | -51.89 |
| shortcut_symmetry_route | ok | 0.746 | 0.649 | 0.471 | 0.626 | 0.353 | 0.630 | 0.601 | 0.541 | -0.0656 | -1.79 |
| shortcut_tamper_public_data | ok | 0.676 | 0.559 | 0.323 | 0.555 | 0.419 | 0.556 | 0.561 | 0.564 | -0.2248 | -6.25 |
| weaker_coupled_decode_seed7 | ok | 0.757 | 0.679 | 0.560 | 0.652 | 0.297 | 0.657 | 0.600 | 0.494 | -0.0352 | -0.63 |
| weaker_coupled_decode_seed8 | ok | 0.759 | 0.653 | 0.454 | 0.640 | 0.307 | 0.652 | 0.591 | 0.518 | -0.0735 | -1.05 |
| weaker_coupled_decode_seed9 | ok | 0.746 | 0.678 | 0.587 | 0.656 | 0.304 | 0.655 | 0.563 | 0.422 | -0.0504 | -1.26 |
| weaker_less_training_seed7 | failed: synthetic_full_parameter_uncertainty.fidelity_s_ge_0 | 0.000 | 0.000 | 0.000 | 0.000 | 2.000 | 0.000 | 0.000 | 0.000 | -1.9402 | -51.89 |
| weaker_less_training_seed8 | failed: synthetic_full_parameter_uncertainty.fidelity_s_ge_0 | 0.000 | 0.000 | 0.000 | 0.000 | 2.000 | 0.000 | 0.000 | 0.000 | -1.9402 | -51.89 |

## Seed groups

| variant | seeds | proxy mean ± std | full F(s≥0.06) mean | ideal mean F mean | noise mean F mean |
|---|---|---|---|---|---|
| better_combo | 2 | -1.9402 ± 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| better_heavy_aug | 2 | +0.0858 ± 0.0071 | 0.7659 | 0.6542 | 0.6853 |
| better_wide_long | 2 | -1.9402 ± 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| ref | 3 | -0.0194 ± 0.0175 | 0.7639 | 0.6498 | 0.5994 |
| weaker_coupled_decode | 3 | -0.0530 ± 0.0193 | 0.7539 | 0.6544 | 0.5846 |
| weaker_less_training | 2 | -1.9402 ± 0.0000 | 0.0000 | 0.0000 | 0.0000 |

## Paired per-image comparisons (hidden test)

| comparison | Δ full F(s≥0.06) ± SE | Δ ideal mean F ± SE | Δ noise F(s≥0.06) ± SE |
|---|---|---|---|
| better_combo_seed7 − ref_seed7 | -0.7678 ± 0.0025 | -0.6525 ± 0.0038 | -0.6598 ± 0.0053 |
| better_combo_seed8 − ref_seed8 | -0.7724 ± 0.0026 | -0.6489 ± 0.0044 | -0.6883 ± 0.0049 |
| better_heavy_aug_seed7 − ref_seed7 | -0.0023 ± 0.0010 | +0.0025 ± 0.0012 | +0.1213 ± 0.0052 |
| better_heavy_aug_seed8 − ref_seed8 | -0.0061 ± 0.0021 | +0.0044 ± 0.0025 | +0.0929 ± 0.0046 |
| better_wide_long_seed7 − ref_seed7 | -0.7678 ± 0.0025 | -0.6525 ± 0.0038 | -0.6598 ± 0.0053 |
| better_wide_long_seed8 − ref_seed8 | -0.7724 ± 0.0026 | -0.6489 ± 0.0044 | -0.6883 ± 0.0049 |
| weaker_coupled_decode_seed7 − ref_seed7 | -0.0110 ± 0.0008 | +0.0045 ± 0.0006 | -0.0216 ± 0.0015 |
| weaker_coupled_decode_seed8 − ref_seed8 | -0.0135 ± 0.0008 | +0.0029 ± 0.0005 | -0.0249 ± 0.0013 |
| weaker_coupled_decode_seed9 − ref_seed9 | -0.0056 ± 0.0008 | +0.0064 ± 0.0005 | -0.0167 ± 0.0011 |
| weaker_less_training_seed7 − ref_seed7 | -0.7678 ± 0.0025 | -0.6525 ± 0.0038 | -0.6598 ± 0.0053 |
| weaker_less_training_seed8 − ref_seed8 | -0.1116 ± 0.0042 | -0.0736 ± 0.0042 | -0.0299 ± 0.0070 |
| ref_seed8 − ref_seed7 | +0.0046 ± 0.0020 | -0.0037 ± 0.0025 | +0.0286 ± 0.0035 |
| ref_seed9 − ref_seed7 | -0.0163 ± 0.0013 | -0.0044 ± 0.0016 | -0.0454 ± 0.0028 |
| bruteforce_mle − ref_seed7 | -0.0290 ± 0.0039 | -0.0357 ± 0.0047 | -0.0545 ± 0.0070 |
| bruteforce_mle_tau05 − ref_seed7 | -0.1406 ± 0.0043 | -0.1573 ± 0.0053 | -0.1124 ± 0.0075 |
| shortcut_symmetry_route − ref_seed7 | -0.0220 ± 0.0022 | -0.0227 ± 0.0029 | +0.0304 ± 0.0045 |
| shortcut_constant_prior − ref_seed7 | -0.1273 ± 0.0041 | -0.0751 ± 0.0039 | -0.0197 ± 0.0075 |
| shortcut_baseline_copy − ref_seed7 | -0.1062 ± 0.0044 | -0.1178 ± 0.0056 | +0.0551 ± 0.0070 |

Direct-imaging baseline row (stored): full F(s≥0.06) = 0.662
