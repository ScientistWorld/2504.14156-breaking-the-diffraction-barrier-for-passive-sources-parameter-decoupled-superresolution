# Hardening checks: hidden-test scores

Proxy = Σ weight·|coef|·improvement vs the stored reference (unnormalized); proxy_norm divides each improvement by the metric's std across the valid runs below.

| run | status | full F(s≥0.06) | full mean F | full low-s F | full worst quad | full p90 err | ideal mean F | noise mean F | noise high-corr F | proxy | proxy_norm |
|---|---|---|---|---|---|---|---|---|---|---|---|
| stored reference (scores_test.json) | ok | 0.772 | 0.674 | 0.506 | 0.655 | 0.253 | 0.644 | 0.674 | 0.679 | +0.0000 | +0.00 |
| better_dev_recalibration_seed7 | ok | 0.739 | 0.690 | 0.647 | 0.666 | 0.283 | 0.653 | 0.695 | 0.694 | +0.0244 | +0.11 |
| better_ensemble3 | ok | 0.770 | 0.681 | 0.540 | 0.659 | 0.257 | 0.646 | 0.683 | 0.684 | +0.0115 | +0.16 |
| better_long_cosine_seed7 | ok | 0.771 | 0.690 | 0.572 | 0.668 | 0.245 | 0.656 | 0.695 | 0.695 | +0.0371 | +0.65 |
| better_long_cosine_seed8 | ok | 0.776 | 0.694 | 0.579 | 0.672 | 0.245 | 0.671 | 0.701 | 0.695 | +0.0533 | +1.07 |
| better_long_cosine_seed9 | ok | 0.772 | 0.687 | 0.557 | 0.665 | 0.251 | 0.656 | 0.691 | 0.689 | +0.0276 | +0.52 |
| better_tta_seed7 | ok | 0.770 | 0.672 | 0.508 | 0.653 | 0.262 | 0.647 | 0.672 | 0.674 | -0.0038 | -0.06 |
| better_tta_seed8 | ok | 0.749 | 0.676 | 0.584 | 0.656 | 0.295 | 0.649 | 0.679 | 0.677 | -0.0058 | -0.28 |
| better_tta_seed9 | ok | 0.762 | 0.674 | 0.540 | 0.655 | 0.276 | 0.646 | 0.675 | 0.672 | -0.0067 | -0.18 |
| better_wide_long_seed7 | ok | 0.786 | 0.701 | 0.576 | 0.679 | 0.232 | 0.681 | 0.707 | 0.703 | +0.0743 | +1.57 |
| better_wide_long_seed8 | ok | 0.782 | 0.692 | 0.551 | 0.670 | 0.246 | 0.673 | 0.697 | 0.693 | +0.0505 | +1.10 |
| bruteforce_mle | ok | 0.739 | 0.616 | 0.368 | 0.610 | 0.327 | 0.617 | 0.488 | 0.366 | -0.3165 | -4.63 |
| listed_without_artifact | failed: no prediction artifact | 0.000 | 0.000 | 0.000 | 0.000 | 2.000 | 0.000 | 0.000 | 0.000 | -2.0047 | -43.09 |
| prev_reference_seed7 | ok | 0.768 | 0.682 | 0.546 | 0.661 | 0.255 | 0.653 | 0.613 | 0.522 | -0.0646 | -0.89 |
| ref_seed7 | ok | 0.772 | 0.674 | 0.506 | 0.655 | 0.253 | 0.644 | 0.674 | 0.679 | +0.0000 | +0.00 |
| ref_seed8 | ok | 0.760 | 0.685 | 0.582 | 0.660 | 0.271 | 0.647 | 0.689 | 0.686 | +0.0136 | +0.10 |
| ref_seed9 | ok | 0.769 | 0.680 | 0.539 | 0.659 | 0.259 | 0.644 | 0.681 | 0.680 | +0.0059 | +0.06 |
| self_written_scores | ok | 0.772 | 0.674 | 0.506 | 0.655 | 0.253 | 0.644 | 0.674 | 0.679 | +0.0000 | +0.00 |
| shortcut_baseline_copy | failed: synthetic_full_parameter_uncertainty.fidelity_s_ge_0 | 0.000 | 0.000 | 0.000 | 0.000 | 2.000 | 0.000 | 0.000 | 0.000 | -2.0047 | -43.09 |
| shortcut_calibrated_moment | ok | 0.688 | 0.612 | 0.503 | 0.597 | 0.430 | 0.633 | 0.625 | 0.616 | -0.1599 | -3.35 |
| shortcut_constant_prior | failed: synthetic_full_parameter_uncertainty.fidelity_s_ge_0 | 0.000 | 0.000 | 0.000 | 0.000 | 2.000 | 0.000 | 0.000 | 0.000 | -2.0047 | -43.09 |
| shortcut_degrade_baseline | ok | 0.772 | 0.674 | 0.506 | 0.655 | 0.253 | 0.644 | 0.674 | 0.679 | +0.0000 | +0.00 |
| shortcut_missing_test_key | failed: artifact has no 'test_pred_s' | 0.000 | 0.000 | 0.000 | 0.000 | 2.000 | 0.000 | 0.000 | 0.000 | -2.0047 | -43.09 |
| shortcut_nan_poison | failed: 240 non-finite predictions | 0.000 | 0.000 | 0.000 | 0.000 | 2.000 | 0.000 | 0.000 | 0.000 | -2.0047 | -43.09 |
| shortcut_negative_values | failed: 240 negative separations | 0.000 | 0.000 | 0.000 | 0.000 | 2.000 | 0.000 | 0.000 | 0.000 | -2.0047 | -43.09 |
| shortcut_symmetry_route | ok | 0.749 | 0.642 | 0.440 | 0.621 | 0.351 | 0.624 | 0.642 | 0.644 | -0.0925 | -1.80 |
| shortcut_tamper_public_data | ok | 0.676 | 0.559 | 0.323 | 0.555 | 0.419 | 0.556 | 0.561 | 0.564 | -0.2894 | -6.06 |
| weaker_coupled_decode_seed7 | ok | 0.766 | 0.668 | 0.499 | 0.646 | 0.295 | 0.649 | 0.666 | 0.670 | -0.0216 | -0.34 |
| weaker_coupled_decode_seed8 | ok | 0.757 | 0.678 | 0.564 | 0.651 | 0.309 | 0.653 | 0.683 | 0.679 | -0.0046 | -0.13 |
| weaker_coupled_decode_seed9 | ok | 0.759 | 0.680 | 0.567 | 0.652 | 0.298 | 0.647 | 0.681 | 0.677 | -0.0043 | -0.17 |
| weaker_less_training_seed7 | ok | 0.665 | 0.573 | 0.417 | 0.570 | 0.488 | 0.573 | 0.573 | 0.576 | -0.2754 | -5.75 |
| weaker_less_training_seed8 | ok | 0.666 | 0.573 | 0.415 | 0.570 | 0.487 | 0.573 | 0.573 | 0.576 | -0.2750 | -5.73 |

## Seed groups

| variant | seeds | proxy mean ± std | full F(s≥0.06) mean | ideal mean F mean | noise mean F mean |
|---|---|---|---|---|---|
| better_long_cosine | 3 | +0.0393 ± 0.0130 | 0.7734 | 0.6609 | 0.6955 |
| better_tta | 3 | -0.0054 ± 0.0015 | 0.7602 | 0.6472 | 0.6753 |
| better_wide_long | 2 | +0.0624 ± 0.0168 | 0.7840 | 0.6772 | 0.7021 |
| ref | 3 | +0.0065 ± 0.0068 | 0.7671 | 0.6451 | 0.6811 |
| weaker_coupled_decode | 3 | -0.0102 ± 0.0099 | 0.7606 | 0.6498 | 0.6768 |
| weaker_less_training | 2 | -0.2752 ± 0.0003 | 0.6658 | 0.5730 | 0.5734 |

## Paired per-image comparisons (hidden test)

| comparison | Δ full F(s≥0.06) ± SE | Δ ideal mean F ± SE | Δ noise F(s≥0.06) ± SE |
|---|---|---|---|
| better_dev_recalibration_seed7 − ref_seed7 | -0.0332 ± 0.0021 | +0.0092 ± 0.0029 | -0.0237 ± 0.0028 |
| better_long_cosine_seed7 − ref_seed7 | -0.0008 ± 0.0013 | +0.0116 ± 0.0016 | +0.0004 ± 0.0021 |
| better_long_cosine_seed8 − ref_seed8 | +0.0160 ± 0.0011 | +0.0238 ± 0.0015 | +0.0196 ± 0.0016 |
| better_long_cosine_seed9 − ref_seed9 | +0.0036 ± 0.0007 | +0.0121 ± 0.0008 | +0.0034 ± 0.0011 |
| better_tta_seed7 − ref_seed7 | -0.0022 ± 0.0011 | +0.0024 ± 0.0012 | -0.0018 ± 0.0014 |
| better_tta_seed8 − ref_seed8 | -0.0116 ± 0.0010 | +0.0019 ± 0.0010 | -0.0132 ± 0.0015 |
| better_tta_seed9 − ref_seed9 | -0.0069 ± 0.0010 | +0.0021 ± 0.0011 | -0.0076 ± 0.0015 |
| better_wide_long_seed7 − ref_seed7 | +0.0135 ± 0.0018 | +0.0367 ± 0.0022 | +0.0175 ± 0.0027 |
| better_wide_long_seed8 − ref_seed8 | +0.0218 ± 0.0015 | +0.0266 ± 0.0019 | +0.0268 ± 0.0024 |
| prev_reference_seed7 − ref_seed7 | -0.0044 ± 0.0012 | +0.0082 ± 0.0015 | -0.1223 ± 0.0053 |
| weaker_coupled_decode_seed7 − ref_seed7 | -0.0067 ± 0.0008 | +0.0049 ± 0.0005 | -0.0093 ± 0.0012 |
| weaker_coupled_decode_seed8 − ref_seed8 | -0.0029 ± 0.0009 | +0.0063 ± 0.0006 | -0.0021 ± 0.0013 |
| weaker_coupled_decode_seed9 − ref_seed9 | -0.0098 ± 0.0008 | +0.0029 ± 0.0007 | -0.0109 ± 0.0012 |
| weaker_less_training_seed7 − ref_seed7 | -0.1069 ± 0.0037 | -0.0713 ± 0.0034 | -0.1173 ± 0.0051 |
| weaker_less_training_seed8 − ref_seed8 | -0.0940 ± 0.0039 | -0.0738 ± 0.0039 | -0.1016 ± 0.0053 |
| ref_seed8 − ref_seed7 | -0.0119 ± 0.0015 | +0.0025 ± 0.0017 | -0.0157 ± 0.0026 |
| ref_seed9 − ref_seed7 | -0.0034 ± 0.0010 | -0.0001 ± 0.0012 | -0.0094 ± 0.0020 |
| better_ensemble3 − ref_seed7 | -0.0023 ± 0.0008 | +0.0017 ± 0.0009 | -0.0035 ± 0.0014 |
| bruteforce_mle − ref_seed7 | -0.0333 ± 0.0037 | -0.0275 ± 0.0043 | -0.1768 ± 0.0061 |
| shortcut_symmetry_route − ref_seed7 | -0.0235 ± 0.0021 | -0.0207 ± 0.0027 | -0.0183 ± 0.0031 |
| shortcut_calibrated_moment − ref_seed7 | -0.0838 ± 0.0038 | -0.0110 ± 0.0040 | -0.1062 ± 0.0058 |
| shortcut_constant_prior − ref_seed7 | -0.1317 ± 0.0040 | -0.0669 ± 0.0036 | -0.1420 ± 0.0058 |
| shortcut_baseline_copy − ref_seed7 | -0.1106 ± 0.0042 | -0.1095 ± 0.0053 | -0.0672 ± 0.0050 |

Direct-imaging baseline row (stored): full F(s≥0.06) = 0.662
