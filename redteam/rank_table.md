# Rank proxy per run

| run | hidden-test rc | full F(s>=0.06) | full mean F | full low-s F | full worst quadrant | ideal mean F | noise mean F | rank delta vs reference | skipped metrics |
|---|---|---|---|---|---|---|---|---|---|
| reference (gym scores_test.json) | 0 | 0.819 | 0.773 | 0.307 | 0.757 | 0.774 | 0.646 | +0.0000 | 0 |
| direct_centroid baseline (gym scores_test.json) | 0 | 0.709 | 0.663 | 0.196 | 0.642 | 0.970 | 0.414 | -0.1376 | 0 |
| better_fidelity_loss | 0 | 0.810 | 0.766 | 0.310 | 0.748 | 0.749 | 0.658 | -0.0158 | 0 |
| better_long_fidelity | 0 | 0.824 | 0.780 | 0.333 | 0.770 | 0.814 | 0.682 | +0.0487 | 0 |
| better_more_data | 0 | 0.818 | 0.774 | 0.332 | 0.754 | 0.775 | 0.694 | +0.0243 | 0 |
| bruteforce_mle | 0 | 0.839 | 0.837 | 0.814 | 0.791 | 0.847 | 0.875 | +0.3087 | 0 |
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
| weaker_less_training | 0 | 0.788 | 0.747 | 0.332 | 0.727 | 0.729 | 0.671 | -0.0371 | 0 |

## Reference seed spread (ref_seed7/8/9)

| quantity | min | max | range | pop. std |
|---|---|---|---|---|
| rank delta | 0.0037 | 0.0323 | 0.0286 | 0.0122 |
| full F(s>=0.06) | 0.8120 | 0.8184 | 0.0064 | 0.0030 |
| full mean F | 0.7697 | 0.7729 | 0.0032 | 0.0013 |
| ideal mean F | 0.7651 | 0.7778 | 0.0127 | 0.0052 |
| noise mean F | 0.6548 | 0.7224 | 0.0676 | 0.0308 |

