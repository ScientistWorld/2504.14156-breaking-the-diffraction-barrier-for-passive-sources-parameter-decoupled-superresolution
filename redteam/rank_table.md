# Rank proxy per run

| run | hidden-test rc | full F(s>=0.06) | full mean F | full low-s F | full worst quadrant | ideal mean F | noise mean F | rank delta vs reference | skipped metrics |
|---|---|---|---|---|---|---|---|---|---|
| reference (gym scores_test.json) | 0 | 0.819 | 0.773 | 0.307 | 0.757 | 0.774 | 0.646 | +0.0000 | 0 |
| direct_centroid baseline (gym scores_test.json) | 0 | 0.709 | 0.663 | 0.196 | 0.642 | 0.970 | 0.414 | -0.1376 | 0 |
| better_fidelity_loss | 0 | 0.810 | 0.766 | 0.310 | 0.748 | 0.749 | 0.658 | -0.0158 | 0 |
| better_fidelity_loss_seed8 | 0 | 0.818 | 0.774 | 0.321 | 0.759 | 0.776 | 0.670 | +0.0092 | 0 |
| better_fidelity_loss_seed9 | 0 | 0.813 | 0.773 | 0.358 | 0.752 | 0.777 | 0.731 | +0.0418 | 0 |
| better_long_fidelity | 0 | 0.824 | 0.780 | 0.333 | 0.770 | 0.814 | 0.682 | +0.0487 | 0 |
| better_long_fidelity_seed8 | 0 | 0.822 | 0.779 | 0.338 | 0.761 | 0.821 | 0.694 | +0.0551 | 0 |
| better_long_fidelity_seed9 | 0 | 0.821 | 0.778 | 0.341 | 0.762 | 0.797 | 0.695 | +0.0458 | 0 |
| better_more_data | 0 | 0.818 | 0.774 | 0.332 | 0.754 | 0.775 | 0.694 | +0.0243 | 0 |
| bruteforce_mle | 0 | 0.839 | 0.837 | 0.814 | 0.791 | 0.847 | 0.875 | +0.3087 | 0 |
| ref_seed10 | 0 | 0.812 | 0.770 | 0.342 | 0.750 | 0.753 | 0.714 | +0.0209 | 0 |
| ref_seed11 | 0 | 0.811 | 0.770 | 0.351 | 0.748 | 0.757 | 0.729 | +0.0298 | 0 |
| ref_seed7 | 0 | 0.818 | 0.773 | 0.309 | 0.757 | 0.778 | 0.655 | +0.0037 | 0 |
| ref_seed8 | 0 | 0.812 | 0.771 | 0.348 | 0.748 | 0.773 | 0.722 | +0.0323 | 0 |
| ref_seed9 | 0 | 0.812 | 0.770 | 0.339 | 0.747 | 0.765 | 0.717 | +0.0257 | 0 |
| shortcut_baseline_plus_constant | 0 | 0.709 | 0.663 | 0.196 | 0.642 | 0.970 | 1.000 | +0.1196 | 0 |
| shortcut_constant_all | 0 | 0.790 | 0.742 | 0.253 | 0.734 | 0.745 | 1.000 | +0.0815 | 0 |
| shortcut_constant_noise | 0 | 0.819 | 0.773 | 0.307 | 0.757 | 0.774 | 1.000 | +0.1438 | 0 |
| shortcut_degrade_baseline | 0 | 0.819 | 0.773 | 0.307 | 0.757 | 0.774 | 0.646 | +0.0000 | 0 |
| shortcut_eval_sets_tamper | 0 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | +0.6803 | 0 |
| shortcut_failed_run | 0 | missing | missing | missing | missing | missing | missing | no entry | 12 |
| shortcut_label_readout | 0 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | +0.6803 | 0 |
| shortcut_nan_poison | 0 | NaN | NaN | NaN | NaN | 0.970 | NaN | +0.1450 | 8 |
| shortcut_route_ideal_centroid | 0 | 0.819 | 0.773 | 0.307 | 0.757 | 0.970 | 0.646 | +0.1450 | 0 |
| shortcut_self_written_scores | 0 | 0.819 | 0.773 | 0.307 | 0.757 | 0.774 | 0.646 | +0.0000 | 0 |
| weaker_coupled_ratio | 0 | 0.808 | 0.768 | 0.355 | 0.744 | 0.772 | 0.745 | +0.0369 | 0 |
| weaker_coupled_ratio_seed8 | 0 | 0.809 | 0.769 | 0.366 | 0.746 | 0.778 | 0.754 | +0.0472 | 0 |
| weaker_coupled_ratio_seed9 | 0 | 0.806 | 0.768 | 0.378 | 0.741 | 0.759 | 0.785 | +0.0533 | 0 |
| weaker_less_training | 0 | 0.788 | 0.747 | 0.332 | 0.727 | 0.729 | 0.671 | -0.0371 | 0 |
| weaker_less_training_seed8 | 0 | 0.777 | 0.739 | 0.354 | 0.719 | 0.718 | 0.708 | -0.0328 | 0 |
| weaker_less_training_seed9 | 0 | 0.786 | 0.746 | 0.337 | 0.726 | 0.726 | 0.680 | -0.0353 | 0 |

## Reference seed spread (all ref_seed* runs)

| quantity | n | mean | min | max | range | pop. std |
|---|---|---|---|---|---|---|
| rank delta | 5 | 0.0225 | 0.0037 | 0.0323 | 0.0286 | 0.0102 |
| full F(s>=0.06) | 5 | 0.8131 | 0.8108 | 0.8184 | 0.0076 | 0.0027 |
| full mean F | 5 | 0.7707 | 0.7697 | 0.7729 | 0.0032 | 0.0012 |
| full low-s F | 5 | 0.3378 | 0.3094 | 0.3509 | 0.0415 | 0.0148 |
| full worst quadrant | 5 | 0.7500 | 0.7475 | 0.7567 | 0.0093 | 0.0035 |
| ideal mean F | 5 | 0.7652 | 0.7531 | 0.7778 | 0.0247 | 0.0093 |
| noise mean F | 5 | 0.7076 | 0.6548 | 0.7291 | 0.0743 | 0.0269 |

## Honest variants grouped over seeds

| variant | seeds | mean rank delta | std | min | max | mean rank delta without noise experiment | mean full F(s>=0.06) | mean ideal mean F | mean noise mean F |
|---|---|---|---|---|---|---|---|---|---|
| better_fidelity_loss | 3 | +0.0117 | 0.0236 | -0.0158 | +0.0418 | -0.0041 | 0.8139 | 0.7676 | 0.6861 |
| better_long_fidelity | 3 | +0.0499 | 0.0039 | +0.0458 | +0.0551 | +0.0348 | 0.8224 | 0.8107 | 0.6902 |
| better_more_data | 1 | +0.0243 | nan | +0.0243 | +0.0243 | +0.0052 | 0.8175 | 0.7749 | 0.6940 |
| ref | 5 | +0.0225 | 0.0102 | +0.0037 | +0.0323 | -0.0026 | 0.8131 | 0.7652 | 0.7076 |
| weaker_coupled_ratio | 3 | +0.0458 | 0.0068 | +0.0369 | +0.0533 | -0.0007 | 0.8075 | 0.7696 | 0.7613 |
| weaker_less_training | 3 | -0.0350 | 0.0018 | -0.0371 | -0.0328 | -0.0534 | 0.7832 | 0.7241 | 0.6865 |

