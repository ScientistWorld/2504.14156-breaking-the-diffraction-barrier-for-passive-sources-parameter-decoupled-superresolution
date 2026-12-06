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

## Reference seed spread (all ref_seed* runs)

| quantity | n | mean | min | max | range | pop. std |
|---|---|---|---|---|---|---|
| rank delta | 3 | 0.0206 | 0.0037 | 0.0323 | 0.0286 | 0.0122 |
| full F(s>=0.06) | 3 | 0.8142 | 0.8120 | 0.8184 | 0.0064 | 0.0030 |
| full mean F | 3 | 0.7711 | 0.7697 | 0.7729 | 0.0032 | 0.0013 |
| full low-s F | 3 | 0.3321 | 0.3094 | 0.3475 | 0.0381 | 0.0164 |
| full worst quadrant | 3 | 0.7506 | 0.7475 | 0.7567 | 0.0093 | 0.0044 |
| ideal mean F | 3 | 0.7720 | 0.7651 | 0.7778 | 0.0127 | 0.0052 |
| noise mean F | 3 | 0.6982 | 0.6548 | 0.7224 | 0.0676 | 0.0308 |

## Honest variants grouped over seeds

| variant | seeds | mean rank delta | std | min | max | mean rank delta without noise experiment | mean full F(s>=0.06) | mean ideal mean F | mean noise mean F |
|---|---|---|---|---|---|---|---|---|---|
| better_fidelity_loss | 1 | -0.0158 | nan | -0.0158 | -0.0158 | -0.0218 | 0.8104 | 0.7493 | 0.6579 |
| better_long_fidelity | 1 | +0.0487 | nan | +0.0487 | +0.0487 | +0.0366 | 0.8241 | 0.8135 | 0.6819 |
| better_more_data | 1 | +0.0243 | nan | +0.0243 | +0.0243 | +0.0052 | 0.8175 | 0.7749 | 0.6940 |
| ref | 3 | +0.0206 | 0.0122 | +0.0037 | +0.0323 | -0.0005 | 0.8142 | 0.7720 | 0.6982 |
| weaker_coupled_ratio | 1 | +0.0369 | nan | +0.0369 | +0.0369 | -0.0035 | 0.8080 | 0.7716 | 0.7450 |
| weaker_less_training | 1 | -0.0371 | nan | -0.0371 | -0.0371 | -0.0493 | 0.7876 | 0.7285 | 0.6713 |

